"""Run readback: the result-leg budget after a later step, the head and outputs-only shrinks,
and each side's payload.

The `args` overrides and the readback cut are ``lineinfo_split/launch/args.py``; their names
stay importable from here. A run is never refused for its readback size: past the budget, or
past the per-buffer cap, the readback is cut to fit (:func:`cut_to_budget`), and the run says
what it kept (:func:`cut_of`)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple, Optional

# Some of these names are read only by the launch package now; the run package and the tests
# still take them from here.
from ...abi import (ELEM_BYTES as _RUN_ELEM_BYTES, HEAD_ELEMS as _HEAD_ELEMS,  # noqa: F401
                    READBACK_ELEMS, READBACK_PICK_DOC as _READBACK_PICK_DOC, per_gpu_copy_elems,
                    readback_charge as _readback_charge, readback_pick as _readback_pick,
                    readback_total_bytes as _rb_budget)
from ...sasspatch import (_MAX_BUF_ELEMS as _RUN_MAX_BUF_ELEMS,  # noqa: F401
                          _MAX_GEN_BUF_BYTES as _RUN_MAX_GEN_BUF_BYTES,
                          _MAX_READBACK as _RUN_MAX_READBACK)
from ..validate import refuse
from .base import size_text
# The args overrides and the readback cut are the launch package's (plan_file resolves the
# same args), re-exported here.
from ...launch.args import (  # noqa: F401
    CUT_ORDER, cap_to_buffer, cut_readback, largest_fit, resolve_args, side_of)
from ...h5x import WHOLE_BUFFER_TOLERANCE


def _abi_readback_elems() -> int:
    from ...abi import READBACK_ELEMS
    return int(READBACK_ELEMS)


def readback_why(m: dict, kept: int, stored=None) -> str:
    """Why a buffer's capture stops at `kept` elements."""
    if m.get("read_back_cut") == "buffer":
        why = f"the most one buffer brings back, {kept:,} values"
    elif m.get("read_back_cut") == "staged":
        # the stored clause below says the worker's store holds the rest
        why = f"a glimpse to fit the {size_text(_rb_budget())} a run brings back"
    elif m.get("read_back_cut"):
        why = f"cut to fit the {size_text(_rb_budget())} a run brings back"
    elif m.get("read_back_default"):
        why = (f"the default: the first {_abi_readback_elems():,} values of each buffer the plan "
               "gives no readback (KSCOPE_READBACK_ELEMS)")
    elif m.get("read_back_explicit"):
        why = ("asked: " + (f"readback_elements {m['read_back_selection']}"
                            if m.get("read_back_selection")
                            else "the request's or the plan's read_back"))
    elif m.get("read_back_clamped"):
        why = ("every buffer's capture shrank to fit the "
               f"{size_text(_rb_budget())} result budget")
    elif kept >= _abi_readback_elems():
        why = (f"the {_abi_readback_elems():,}-element default capture a buffer "
               "(KSCOPE_READBACK_ELEMS)")
    else:
        why = "the derived capture"
    if isinstance(stored, int) and stored > kept:
        why += ("; the worker's store holds more, up to its cap (KSCOPE_HEAD_FULL_MAX_BYTES)")
    return why


def readback_note(rows) -> str:
    """What a run's `readback_truncated` rows mean, said once beside them.

    Growth is promised only where the worker kept more than the .h5 holds."""
    grows = any(isinstance(r, dict)
                and isinstance(r.get("stored_elements"), int)
                and isinstance(r.get("h5_elements"), int)
                and r["stored_elements"] > r["h5_elements"]
                for r in rows or ())
    words = ("readback_truncated: count = the kernel buffer; h5_elements = what the run's .h5 "
             "holds now; stored_elements = what the worker kept. ")
    if grows:
        words += ("Where stored_elements is larger, the .h5 grows to it "
                  "when h5_meta/h5_slice/h5_stats/h5_diff first read it, "
                  "while the worker keeps the bytes (a few minutes). ")
    else:
        words += "Nothing more is stored than the .h5 holds. "
    from ... import mcp_exec
    return (words
            + "To store more, run again with readback_elements {outputs: \"<n>\"} "
              f"({size_text(_rb_budget())} per result; past it the readback is "
              "cut to fit); h5_diff of two short stores of one buffer size compares their common prefix. "
              "Whole buffers: the run's digests and run {same_as}, which need readback_storage "
              f"\"full\" once a run's buffers total {size_text(mcp_exec.AUTO_WHOLE_BYTES)} "
              "(\"auto\", the default, then reads back only the selection, unhashed, on a KernelBox "
              "that slices returns on the GPU; the reply's readback_storage says which it used). "
            + WHOLE_BUFFER_TOLERANCE)


def cut_to_budget(args_spec: list, meta: list, sides: int = 1, per_gpu=None,
                  stage=None) -> None:
    """Cut the readback to the result leg's budget, in place, re-run after a later step grows
    one: every GPU's copies first (``per_gpu``, the plan's h5_every_gpu), so GPU zero's datasets
    and its check stay as asked, then the inputs, then the outputs (launch/args.py
    cut_readback). A capped copy count is ``per_gpu["cut"]``.

    A pack group returns once, sized to its farthest captured member end (:func:`_inline_bytes`).
    A buffer still waiting on the dispatch to settle its default window is neither counted nor
    cut yet, and one the host judges against an expected gives way last, because its judge
    reads it whole (its verdict judges what came back).

    ``stage`` (the dispatch's expected map and the head wire cap, where the worker keeps whole
    buffers behind a glimpse) first brings buffers back as a glimpse with the rest staged
    (:func:`_stage_to_budget`), so the .h5 still holds them whole once opened."""
    skip = _unsettled(meta)
    sides = max(1, int(sides))
    budget = _rb_budget()

    def over() -> bool:
        # charged: a 1-byte value counts as abi.READBACK_MIN_CHARGE_BYTES, because memory follows
        # the count of values
        n = _inline_bytes(args_spec, skip=skip, charged=True) * sides
        if per_gpu:
            n += _inline_bytes(args_spec, per_gpu["elems"], skip=skip,
                               charged=True) * int(per_gpu["gpus"])
        return n > budget
    if stage is not None:
        _stage_to_budget(args_spec, meta, over, skip, *stage)
    if not over():
        return
    if per_gpu and per_gpu["elems"]:
        asked = dict(per_gpu["elems"])

        def copies(n: int) -> bool:
            per_gpu["elems"] = {pi: min(e, n) for pi, e in asked.items()}
            return not over()
        n = largest_fit(max(asked.values()), copies)
        copies(n)
        if per_gpu["elems"] != asked:
            per_gpu["cut"] = n
    bufs = [pi for pi, a in enumerate(args_spec) if a.get("kind") == "buffer" and pi not in skip]
    cut_readback(args_spec, meta, over,
                 movable=[pi for pi in bufs if not meta[pi].get("read_back_host_judged")])
    cut_readback(args_spec, meta, over,
                 movable=[pi for pi in bufs if meta[pi].get("read_back_host_judged")])


def _stage_to_budget(args_spec: list, meta: list, over, skip, expected_map,
                     wire_max_bytes: int) -> None:
    """Bring buffers back as a glimpse with the rest staged, in place, where the worker keeps the
    whole buffer behind one (mcp_exec return_block's head form): every buffer the per-buffer cap
    cut (one buffer never brings back more than the budget, so its glimpse and staged whole beat
    a prefix), then others while ``over()`` holds, in CUT_ORDER and the largest first on each
    tier, so the fewest buffers wait on an open. A pack group's one return is its readback and a
    buffer with an expected is judged over its capture, so neither is staged. Each is marked
    ``read_back_cut`` "staged", and ``read_back_asked`` keeps what it asked."""
    exp = expected_map or {}
    can = []
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if (a.get("kind") != "buffer" or pi in skip or pi in exp or isinstance(a.get("pack"), dict)
                or isinstance(a.get("expected"), dict) or a.get("glimpse_only")
                or m.get("read_back_host_judged")):
            continue
        isz = _RUN_ELEM_BYTES[a["elem"]]
        glimpse = min(_HEAD_ELEMS, max(1, wire_max_bytes // isz), int(a["count"]))
        if int(a.get("read_back") or 0) > glimpse:
            can.append((pi, glimpse))

    def stage(pi: int, glimpse: int) -> None:
        a, m = args_spec[pi], meta[pi]
        m.setdefault("read_back_asked", int(a["read_back"]))
        a["read_back"] = m["read_back"] = glimpse
        m["read_back_cut"] = "staged"
    for pi, glimpse in can:
        if meta[pi].get("read_back_cut") == "buffer":
            stage(pi, glimpse)
    for side, explicit in CUT_ORDER:
        tier = [(pi, g) for pi, g in can if side_of(meta[pi]) == side
                and bool(meta[pi].get("read_back_explicit")) == explicit
                and meta[pi].get("read_back_cut") != "staged"]
        tier.sort(key=lambda t: -int(args_spec[t[0]]["read_back"])
                  * _RUN_ELEM_BYTES[args_spec[t[0]]["elem"]])
        for pi, glimpse in tier:
            if not over():
                return
            stage(pi, glimpse)


# How the dispatch settled each buffer's readback (launch/args.py resolve_args,
# :func:`settle_default_window`): plumbing for the steps that follow, not facts of the run, so a
# run's reply leaves them out (:func:`reply_params`). What was cut and asked stays.
_SETTLE_MARKS = ("read_back_default", "read_back_explicit", "read_back_selection")


def reply_params(meta: list) -> list:
    """A run reply's ``params``: each buffer's meta without the settle marks."""
    return [{k: v for k, v in m.items() if k not in _SETTLE_MARKS} if isinstance(m, dict) else m
            for m in meta or ()]


def _unsettled(meta: list) -> set:
    """The buffers whose default window the dispatch has not settled yet (launch/args.py)."""
    return {pi for pi, m in enumerate(meta)
            if m.get("read_back_default") and not m.get("read_back_explicit")}


def settle_default_window(args_spec: list, meta: list, expected_map, *, glimpse: bool,
                          capture_outputs: bool) -> set:
    """Settle each buffer the request left to the default window (``read_back_default``), in
    place -> the buffers kept as asked.

    Where the run keeps whole buffers behind a glimpse (``glimpse``: a plain head-mode run whose
    storage keeps whole buffers), or `capture: outputs` gives an input its glimpse, the buffer
    goes back to an ordinary derived capture, so the shrinks below give it its glimpse and the
    .h5 holds more than the window. A pack group never stages a whole copy (its one return is
    the readback), so a packed buffer never takes that glimpse. Every other one is kept as
    asked, at the window of the buffer as finally sized, and cut with the rest past the budget
    (:func:`cut_to_budget`). A buffer with an expected is never shrunk to a glimpse,
    so it is always kept as asked, and one the host judges keeps its whole readback."""
    exp = expected_map or {}
    kept = set()
    for pi in sorted(_unsettled(meta)):
        a, m = args_spec[pi], meta[pi]
        judged = pi in exp or isinstance(a.get("expected"), dict)
        staged = glimpse and not isinstance(a.get("pack"), dict)
        if not judged and (staged or (capture_outputs and m.get("role") == "input")):
            del m["read_back_default"]
            continue
        if not m.get("read_back_host_judged"):
            # a page_side table's length is derived after resolve_args sized the window
            a["read_back"] = m["read_back"] = min(int(a["count"]), _abi_readback_elems())
        m["read_back_explicit"] = True
        m["read_back_selection"] = "plan"
        kept.add(pi)
    return kept


def _inline_bytes(args_spec: list, rb_of: Optional[dict] = None, skip=(),
                  charged: bool = False) -> int:
    """One side's result-leg bytes: each buffer's read_back (``rb_of`` {param: elements}
    instead, for h5_every_gpu's copies), a pack group once at its farthest member end and
    nothing when that end rides a volume return. ``skip`` names buffers not counted. A group the
    dispatch could not stage (no volume return here, or past the staging cap) counts inline,
    so the cut brings it under the budget. ``charged``: what the cut charges instead, each
    value at abi.readback_charge, and a pack group's bytes at its narrowest member's charge."""
    inline = 0
    group_end: dict = {}
    group_charge: dict = {}     # a group's charge for each of its bytes
    for pi, a in enumerate(args_spec):
        if a.get("kind") != "buffer" or pi in skip:
            continue
        rb = int(a.get("read_back", 0)) if rb_of is None else int(rb_of.get(pi, 0))
        if rb <= 0:
            continue
        nb = rb * _RUN_ELEM_BYTES[a["elem"]]
        pk = a.get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            g = pk["group"]
            group_end[g] = max(group_end.get(g, 0), int(pk.get("offset") or 0) + nb)
            group_charge[g] = max(group_charge.get(g, 1),
                                  _readback_charge(a["elem"]) // _RUN_ELEM_BYTES[a["elem"]])
        else:
            inline += rb * _readback_charge(a["elem"]) if charged else nb
    from ... import mcp_exec as _mx
    from ... import kbox_client
    # A group past the inline threshold rides a volume return only when this KernelBox can stage
    # one (run_cubin_return_volume), as the run's builder decides (mcp_exec return_block); an
    # older worker, ephemeral mode or a storeless KernelBox brings it back inline. Only such a
    # group asks, and never under a KernelBox that returns everything inline, so a dry run
    # without one never waits on a capabilities probe. A group past the
    # staging cap would be refused by the dispatch (mcp_exec _group_return), so it counts here.
    volume_ok = None
    for g, _end in group_end.items():
        if _end > min(_mx._RETURN_INLINE_MAX, _rb_budget()):
            if volume_ok is None:
                volume_ok = (not _mx._inline_only()
                             and bool(_mx._seed_caps().get("return_volume")))
            if volume_ok and _end <= _mx._HEAD_FULL_MAX_BYTES:
                continue  # rides a volume return: zero inline bytes
        inline += _end * group_charge[g] if charged else _end
    return inline


def _apply_head_readback(args_spec: list, meta: list, expected_map,
                         wire_max_bytes: int = 4096) -> list:
    """Shrink derived captures to a _HEAD_ELEMS glimpse, in place -> the shrunk indices.

    An explicit read_back and a buffer with a plan expected keep their captures.
    Callers gate on the worker keeping the full bytes fetchable and on not a
    compare, whose verdict is computed here over the captured values."""
    shrunk = []
    exp = expected_map or {}
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if a.get("kind") != "buffer" or pi in exp:
            continue
        if m.get("read_back_explicit") or isinstance(a.get("expected"), dict):
            continue
        # The glimpse must fit the head wire form, or the worker never stages the full bytes.
        isz = _RUN_ELEM_BYTES[a["elem"]]
        cap = min(_HEAD_ELEMS, max(1, wire_max_bytes // isz), int(a["count"]))
        if int(a.get("read_back", 0)) <= cap:
            continue
        a["read_back"] = cap
        m["read_back"] = cap
        m["read_back_head"] = True
        shrunk.append(pi)
    return shrunk


def _apply_outputs_only(args_spec: list, meta: list, expected_map,
                        wire_max_bytes: int = 4096) -> list:
    """capture "outputs": inputs keep a glimpse (glimpse_only, not staged) -> the shrunk indices."""
    marked = []
    exp = expected_map or {}
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if a.get("kind") != "buffer" or m.get("role") != "input":
            continue
        if pi in exp or m.get("read_back_explicit") or isinstance(a.get("expected"), dict):
            continue
        if int(a.get("read_back", 0)) <= 0:
            continue
        isz = _RUN_ELEM_BYTES[a["elem"]]
        cap = min(_HEAD_ELEMS, max(1, wire_max_bytes // isz), int(a["count"]))
        if int(a["read_back"]) > cap:
            a["read_back"] = cap
            m["read_back"] = cap
        a["glimpse_only"] = True
        m["glimpse_only"] = True
        marked.append(pi)
    return marked


@dataclass(frozen=True)
class ReadbackRun:
    """What decides a run's readback beside its args: the request's readback keys, whether it
    compares, every GPU's copies (the plan's h5_every_gpu) and whether the worker keeps a whole
    buffer behind a glimpse. The dispatch settles one run's readback with it, and the readback
    preview replays the same steps for other picks (:func:`replay`)."""
    expected: object
    readback_mode: str
    capture_mode: str
    compare: bool
    storage: str
    sides: int
    readback_elements: Optional[dict]
    gpus: Optional[int] = None
    # each GPU's copy counts as prepare fixed them, before a host-judged expected raised GPU
    # zero's read_back (prepare.py per_gpu_copy_plan), so a replay copies the same counts
    copy_reads: Optional[dict] = None
    probes: tuple = ()
    pinned: bool = False
    return_head: bool = False
    # priced on a KernelBox mcp_exec.assuming describes (one way an undecided storage may go,
    # _shapes), not the one prepare's cut read, so the preview's run as asked starts that cut
    # again from what each buffer asked (readback_answer)
    assumed: bool = False
    # {param: the most values the .h5 keeps of that output} ("Saved outputs", run_h5.saved_caps):
    # it changes only what the file holds, never what the run reads back
    saved: Optional[dict] = None
    # False under an asked readback_storage "selected" (the page's Off): the run
    # reads exactly as "auto" does, but its dispatch takes no head return (mcp_exec.build_run_item's
    # stage_rest), so KernelBox stages no rest and the .h5 keeps only what comes back
    # (:func:`saves_of`)
    stage_rest: bool = True


@dataclass
class Outcome:
    """A run's readback once settled: a refusal that is not its size's (a compare with an output's
    capture off, a pick the grammar refuses) or None, and the args as it would dispatch them (None
    when its pick was refused before any could be said)."""
    refusal: object
    args: Optional[list]
    meta: Optional[list]
    per_gpu: Optional[dict] = None


def _copied(args_spec: list, meta: list):
    """Copies the readback steps may change in place (they set only top-level keys)."""
    return [dict(a) for a in args_spec], [dict(m) for m in meta]


def _uncut_budget(args_spec: list, meta: list) -> None:
    """Undo the budget's earlier cut, in place, so it starts again from what each buffer asked;
    the per-buffer cap holds still."""
    for a, m in zip(args_spec, meta):
        if m.get("read_back_cut") == "budget" and isinstance(m.get("read_back_asked"), int):
            a["read_back"] = m["read_back"] = m.pop("read_back_asked")
            del m["read_back_cut"]
            cap_to_buffer(a, m)


def _settle(run: ReadbackRun, args_spec: list, meta: list, per_gpu_plan) -> None:
    """The dispatch's readback steps, in place: the default window, the head and outputs-only
    shrinks, then the cut to the budget."""
    from ... import mcp_exec
    head = run.readback_mode == "head" and not run.compare and run.return_head
    whole = not mcp_exec._selects(run.storage, mcp_exec._buffer_bytes(args_spec))
    if head and whole:
        # The earlier cuts (resolve_args, prepare's) cannot know the worker keeps whole buffers
        # behind a glimpse here, so the cut starts again from what each buffer asked, and a
        # buffer is staged before any is cut.
        _uncut_budget(args_spec, meta)
    kept = settle_default_window(args_spec, meta, run.expected, glimpse=head and whole,
                                 capture_outputs=run.capture_mode == "outputs")
    if head:
        _apply_head_readback(args_spec, meta, run.expected,
                             wire_max_bytes=mcp_exec._HEAD_WIRE_MAX_BYTES)
    # needs no capability: the inputs' full bytes are dropped by request (reproducible seeds)
    if run.capture_mode == "outputs":
        _apply_outputs_only(args_spec, meta, run.expected,
                            wire_max_bytes=mcp_exec._HEAD_WIRE_MAX_BYTES)
    del kept  # kept as asked, so only the budget's cut below may lower them
    # where the worker keeps whole buffers behind a glimpse, a buffer past the budget is staged
    # before any is cut, so the .h5 still holds it whole once opened
    cut_to_budget(args_spec, meta, run.sides, per_gpu_plan,
                  stage=(run.expected, mcp_exec._HEAD_WIRE_MAX_BYTES) if head and whole else None)


def _apply_run_readback_shrinks(args_spec: list, meta: list, expected_map, *,
                                readback_mode: str, capture_mode: str,
                                compare: bool, storage: str = "full", sides: int = 1,
                                readback_elements=None, per_gpu_plan=None, probes=(),
                                pinned: bool = False) -> None:
    """Settle the readback a run dispatches, in place; dry_run "submit" does the same, and the
    readback preview runs it on a copy (:func:`readback_answer`).

    The default window settles first: a glimpse where the worker stages the whole buffer, else
    kept as asked. Then the head and outputs-only shrinks, then the result leg's budget with
    every GPU's copies (``per_gpu_plan``): past it the readback is cut (:func:`cut_to_budget`),
    never refused, and :func:`cut_of` says what was kept."""
    from ... import mcp_exec
    run = ReadbackRun(expected=expected_map, readback_mode=readback_mode,
                      capture_mode=capture_mode, compare=compare, storage=storage,
                      sides=max(1, int(sides)), readback_elements=readback_elements,
                      gpus=int(per_gpu_plan["gpus"]) if per_gpu_plan else None,
                      copy_reads=dict(per_gpu_plan["elems"]) if per_gpu_plan else None,
                      probes=tuple(probes or ()), pinned=bool(pinned),
                      return_head=bool(mcp_exec._seed_caps().get("return_head")))
    _settle(run, args_spec, meta, per_gpu_plan)


def replay(run: ReadbackRun, args_spec: list, meta: list, picks=None,
           storage: Optional[str] = None) -> Outcome:
    """The run under other picks (``picks`` {side: pick}) or storage, from its prepared args
    (prepare_launch's, before the dispatch settles them) -> its Outcome. These are the run's own
    steps from resolve_args on: the pick and its cut, a compare's capture gate, every GPU's copy
    plan, a host-judged expected's whole readback, prepare's cut, then the dispatch's. A
    page_side table's derived length is the one deviation: the run picks from the stated count,
    the replay from the derived one. A run that names no picks (``run.readback_elements`` None)
    replayed with none keeps its derived captures, as it runs (serve/run/prepare.py)."""
    sel = (None if run.readback_elements is None and not picks else
           {"inputs": "plan", "outputs": "plan", **(run.readback_elements or {}), **(picks or {})})
    r = replace(run, readback_elements=sel, storage=storage or run.storage)
    args_spec, meta = _copied(args_spec, meta)
    if r.assumed:
        _uncut_budget(args_spec, meta)    # as readback_answer's run as asked (ReadbackRun.assumed)
    # prepare fixed the copies before a host judge promoted GPU zero's expected output, so the
    # replay starts at that same point; another pick may then change the copied count
    for pi, m in enumerate(meta):
        if m.get("read_back_host_judged") and r.copy_reads is not None and pi in r.copy_reads:
            args_spec[pi]["read_back"] = m["read_back"] = r.copy_reads[pi]
    spec, met, err = resolve_args(args_spec, meta, None, sides=r.sides, readback_elements=sel)
    if err is not None:
        return Outcome(err, None, None)
    if r.compare:
        err = _compare_capture_refusal(spec, met, probes=r.probes, pinned=r.pinned)
        if err is not None:
            return Outcome(err, spec, met)
    pg = per_gpu_copy_plan(spec, met, r.gpus) if r.gpus else None
    for pi, m in enumerate(met):
        if m.get("read_back_host_judged"):
            spec[pi]["read_back"] = m["read_back"] = int(spec[pi]["count"])
    cut_to_budget(spec, met, sides=r.sides)
    _settle(r, spec, met, pg)
    return Outcome(None, spec, met, pg)




def leg_bytes(run: ReadbackRun, outcome: Outcome) -> int:
    """The bytes a settled run brings back on its result leg: every executed side's readback,
    and every GPU's copies."""
    if outcome.args is None:
        return 0
    n = _inline_bytes(outcome.args) * run.sides
    pg = outcome.per_gpu
    if pg:
        n += _inline_bytes(outcome.args, pg["elems"]) * int(pg["gpus"])
    return n


def cut_of(args_spec: list, meta: list, per_gpu=None, stage_rest: bool = True) -> Optional[dict]:
    """What a settled run's readback cut, from the marks the cut left -> None when nothing was
    cut, else ``{"budget", "outputs", "inputs", "copies", "buffers", "words"}``: the most each
    side keeps of a buffer the budget cut (0: none), every GPU's copies' count, the buffers the
    per-buffer cap cut (``buffers``: their names, ``buffer_cap``: the most they keep) and the
    words the run's reply and the save line both say. A run that stages no rest (``stage_rest``
    False, Off) keeps only the glimpse of a buffer the cut staged, so its words promise no rest."""
    rows = [(m.get("name"), side_of(m), int(a.get("read_back") or 0),
             "budget" if m.get("read_back_cut") == "staged" and not stage_rest
             else m.get("read_back_cut"))
            for a, m in zip(args_spec or (), meta or ()) if a.get("kind") == "buffer"]
    sides: dict = {}
    for _n, sd, kept, why in rows:
        if why in ("budget", "staged"):
            sides[sd] = max(sides.get(sd, 0), kept)
    capped = [(n, kept) for n, _sd, kept, why in rows if why == "buffer"]
    copies = per_gpu.get("cut") if isinstance(per_gpu, dict) else None
    if not sides and not capped and copies is None:
        return None
    cut = {"budget": int(_rb_budget()), "outputs": sides.get("outputs"),
           "inputs": sides.get("inputs"), "copies": copies}
    if capped:
        cut["buffers"] = [n for n, _k in capped]
        cut["buffer_cap"] = max(k for _n, k in capped)
    cut["words"] = cut_words(cut, rows)
    return cut


def _names(names) -> str:
    names = [str(n) for n in names]
    return (" and ".join(names) if len(names) <= 2 else ", ".join(names[:2])
            + f" and {len(names) - 2} more")


def _kept_words(side: str, rows) -> list:
    """What the budget's cut kept of one side's buffers, in phrases: "the first 52,428 values of
    each output" when it cut every one of them to one count, else by name ("the first 1,024
    values of a and b", "none of x"). A buffer brought back as a glimpse with its rest staged
    adds "and the rest if the .h5 is opened in time"."""
    mine = [(n, kept, why) for n, sd, kept, why in rows if sd == side]
    out = []
    for mark, tail in (("budget", ""), ("staged", ", and the rest if the .h5 is opened in time")):
        cut = [(n, kept) for n, kept, why in mine if why == mark]
        if not cut:
            continue
        counts = sorted({k for _n, k in cut}, reverse=True)
        if len(cut) == len(mine) and len(counts) == 1:
            out.append((f"none of the {side}" if counts[0] == 0
                        else f"the first {counts[0]:,} values of each {side[:-1]}") + tail)
            continue
        out += [(f"none of {_names([n for n, k in cut if k == c])}" if c == 0
                 else f"the first {c:,} values of {_names([n for n, k in cut if k == c])}") + tail
                for c in counts]
    return out


def cut_words(cut: dict, rows=()) -> str:
    """A cut in one sentence, e.g. "Kept the first 52,428 values of each output, and none of the
    inputs, to fit the 8 MiB a run brings back." ``rows``: each buffer's (name, side, kept, cut
    mark), so a side the cut took only some of names them."""
    kept = _kept_words("outputs", rows) + _kept_words("inputs", rows)
    if cut.get("copies") is not None:
        kept.append("none of the other GPUs' copies" if cut["copies"] == 0
                    else f"the first {cut['copies']:,} values of each GPU's copies")
    words = []
    if kept:
        said = kept[0] if len(kept) == 1 else ", ".join(kept[:-1]) + ", and " + kept[-1]
        words.append(f"Kept {said}, to fit the {size_text(cut['budget'])} a run brings back.")
    if cut.get("buffers"):
        # each buffer's own count: the cap is in bytes, so a wider type keeps fewer values
        capped = [(n, kept) for n, _sd, kept, why in rows if why == "buffer"] \
            or [(n, cut["buffer_cap"]) for n in cut["buffers"]]
        parts = [f"the first {c:,} values of {_names([n for n, k in capped if k == c])}"
                 for c in sorted({k for _n, k in capped}, reverse=True)]
        said = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]
        words.append(f"Kept {said}, the most one buffer brings back.")
    return " ".join(words)


def _cut_on(o: Outcome, side=None) -> bool:
    """Whether a settled run cut any buffer on ``side`` (None: any at all)."""
    if o.args is None:
        return False
    if side is None:
        return cut_of(o.args, o.meta, o.per_gpu) is not None
    if side == "outputs" and isinstance(o.per_gpu, dict) and o.per_gpu.get("cut") is not None:
        return True
    return any(a.get("kind") == "buffer" and m.get("read_back_cut") and side_of(m) == side
               for a, m in zip(o.args, o.meta))


def _h5_elem_bytes(elem: str) -> int:
    """One element's bytes in the run's .h5 (bf16 is stored widened to f32: run_h5._NP_DTYPE)."""
    from ..run_h5 import _NP_DTYPE
    import numpy as np
    return int(np.dtype(_NP_DTYPE.get(elem, "float32")).itemsize)


def saves_of(run: ReadbackRun, outcome: Outcome) -> list:
    """What a settled run's .h5 holds of each buffer -> ``[{param, name, side, elem, count,
    kept, saved, bytes}]``: ``kept`` is what the file holds when the run ends (what comes back),
    ``saved`` what it holds once opened (a head return stages up to the whole buffer, fetched on
    the first open), both under the output's "Saved outputs" cap (``run.saved``), which never
    changes what comes back, and ``bytes`` is ``saved`` at the file's element size. A run that
    stages no rest (``run.stage_rest`` False, Off) takes no head return, so it saves what it keeps."""
    from ... import mcp_exec
    if outcome.args is None:
        return []
    rets = mcp_exec.spec_returns(outcome.args, readback_storage=run.storage,
                                 stage_rest=run.stage_rest)
    caps = run.saved or {}
    rows = []
    for pi, (a, m) in enumerate(zip(outcome.args, outcome.meta)):
        if a.get("kind") != "buffer":
            continue
        count, kept = int(a["count"]), int(a.get("read_back") or 0)
        blk = rets.get(pi) or {}
        saved = (min(count, int(blk["max_bytes"]) // _RUN_ELEM_BYTES[a["elem"]])
                 if kept and blk.get("mode") == "head" else kept)
        cap = caps.get(pi, count)
        rows.append({"param": pi, "name": m.get("name"), "side": side_of(m), "elem": a["elem"],
                     "count": count, "kept": min(kept, cap), "saved": min(saved, cap),
                     "bytes": min(saved, cap) * _h5_elem_bytes(a["elem"])})
    return rows


def _judged_bytes(run: ReadbackRun, a: dict, elem: str) -> int:
    """One element's bytes of the datasets beside an output with a reference: ref_* (compare),
    expected_* (plan expected), diff_abs_* and diff_rel_*, at the dtypes run_h5 keeps them
    (ref_dtype, diff_abs_dtype); 0 for an output with none. Compare runs with a plan expected keep
    both ref_* and expected_*, with diffs computed against ref_*."""
    import numpy as np
    from ..run_h5 import _NP_DTYPE, diff_abs_dtype, ref_dtype
    exp = a.get("expected")
    if exp is None and not run.compare:
        return 0
    arr = np.dtype(_NP_DTYPE.get(elem, "float32"))
    total = 0
    diff_ref = None
    if run.compare:
        total += arr.itemsize
        diff_ref = arr
    if exp is not None:
        held = (exp.get("dtype") if isinstance(exp, dict) else None) or arr
        exp_dt = ref_dtype(held, arr)
        total += exp_dt.itemsize
        if diff_ref is None and not (isinstance(exp, dict) and exp.get("set_row")):
            diff_ref = exp_dt
    if diff_ref is not None:
        total += diff_abs_dtype(arr, diff_ref).itemsize + 4
    return total


def _rows_now(rows: list) -> list:
    """``rows`` (:func:`saves_of`) as the .h5 holds them when the run ends, before an open fetches
    what the GPU server staged: each buffer's ``kept``."""
    return [dict(r, bytes=r["kept"] * _h5_elem_bytes(r["elem"])) for r in rows]


def staged_s() -> Optional[float]:
    """How long the GPU server keeps a run's staged bytes, the rest of a buffer that comes back as
    a glimpse (KernelBox capabilities.blob_store_policy.returns_ttl_s), or None when KernelBox does
    not say."""
    from ... import abi, kbox_client
    # a dry run or the preview reads only what kbox_client has cached
    caps = (kbox_client._caps_peek() if abi.caps_cache_only() else kbox_client.capabilities()) or {}
    pol = caps.get("blob_store_policy") if isinstance(caps, dict) else None
    ttl = pol.get("returns_ttl_s") if isinstance(pol, dict) else None
    return float(ttl) if isinstance(ttl, (int, float)) and not isinstance(ttl, bool) and ttl > 0 else None


def h5_bytes(run: ReadbackRun, outcome: Outcome, rows=None, side=None) -> int:
    """The bytes of values a settled run's .h5 holds once opened, of the buffers on ``side`` (None:
    all): each buffer; beside each output a compare's other side (ref_*), the plan's expected
    values (expected_*), both when a compare run has [expected], and the two differences
    (diff_abs_*, diff_rel_*, against ref_* in a compare and expected_* in a solo run), all kept at
    the compared window under the output's "Saved outputs" cap (run_h5 never grows them), at the
    dtypes the file keeps them (_judged_bytes); and every GPU's copies, an output's under its cap."""
    rows = saves_of(run, outcome) if rows is None else rows
    pg = outcome.per_gpu
    caps = run.saved or {}
    n = 0
    for r in rows:
        if side is not None and r["side"] != side:
            continue
        n += r["bytes"]
        if r["side"] == "outputs" and r["kept"]:
            n += r["kept"] * _judged_bytes(run, outcome.args[r["param"]], r["elem"])
        if pg:
            # an output's copies keep only what its own dataset may (run_h5._write_per_gpu)
            copies = int(pg["elems"].get(r["param"], 0))
            if r["param"] in caps:
                copies = min(copies, int(caps[r["param"]]))
            n += copies * _h5_elem_bytes(r["elem"]) * int(pg["gpus"])
    return n


def _compare_capture_refusal(args_spec: list, meta: list, probes=(), pinned: bool = False):
    """400 when a compare would run with capture off on an output, else None.

    The verdict covers only what comes back, so a PASS could certify less than the
    kernel wrote. A role-less meta counts as output; probes and not_judged buffers
    are exempt; `pinned` judges every buffer the kernel writes."""
    from ...acceptance import judged_as_output
    probes = set(probes or ())
    pin = {} if pinned else None
    off = [m["name"] for a, m in zip(args_spec, meta)
           if a["kind"] == "buffer" and a["read_back"] == 0
           and judged_as_output(m, pin) and m.get("name") not in probes
           and not m.get("not_judged")]
    if not off:
        return None
    names = ", ".join(off)
    table = ", ".join(f"{n} = 16" for n in off[:6]) + (", ..." if len(off) > 6 else "")
    return refuse(400, "request", "compare_capture_off",
                  "compare verifies every OUTPUT buffer, and capture is off (read_back 0) for "
                  f"{names}: the verdict would silently certify less than the kernel wrote"
                  + ("; the pinned predicate judges every buffer the kernel writes, whatever the "
                     "plan's readback or outputs say" if pinned else ""),
                  hint="read some of each back: the plan's `readback = 16` (every buffer), or "
                       f"`readback = {{{table}}}` (these only); a buffer that changes every launch "
                       "(a timestamp) goes in the plan's `probes` instead; or run without "
                       "'compare'")


def exact_outputs(outputs: list, rr) -> list:
    """A side's output rows (:func:`run_side_payload`) with the RunResult's own values, for the run's
    .h5: a row carries each NaN as the token "NaN", which loses its sign and payload, and a float
    buffer may hold FP64 halves or u32 sentinels whose bits are the data."""
    got = rr.outputs
    return [dict(o, values=got[o["param"]]["values"])
            if o.get("values") and o["param"] < len(got) and got[o["param"]] else o
            for o in outputs]


def run_side_payload(rr, pid: int, meta: list, elapsed_ms: int) -> dict:
    """One executed cubin's result as a wire dict (outputs + its own hash)."""
    from ...json_indent import json_sanitize
    outputs = []
    truncated = []
    for i, o in enumerate(rr.outputs):
        if o is None:
            # A buffer whose capture is off keeps a stub row: the row holds the capture control.
            m = meta[i] if i < len(meta) else {}
            if m.get("kind") == "buffer":
                ent = {"param": i, "name": m["name"], "type": m["type"], "elem": m.get("elem"),
                       "count": m.get("count"), "read_back": 0, "values": []}
                if m.get("shape"):
                    ent["shape"] = [int(v) for v in m["shape"]]
                outputs.append(ent)
            continue
        ent = {"param": i, "name": meta[i]["name"], "type": meta[i]["type"], "elem": o["elem"],
               "count": o["count"], "read_back": o["read_back"],
               "values": json_sanitize(o["values"])}
        if isinstance(o.get("full"), dict) and o["full"].get("file"):
            # The worker kept the full bytes fetchable (about 5 min): the .h5 upgrades on demand.
            ent["full"] = {"file": str(o["full"]["file"]), "sha256": o["full"].get("sha256"),
                           "nbytes": o["full"].get("nbytes")}
        if isinstance(o.get("full_bytes"), int):
            ent["full_bytes"] = o["full_bytes"]
        if o.get("full_truncated"):
            # the store behind `full` stops short of the buffer (KSCOPE_HEAD_FULL_MAX_BYTES)
            ent["full_truncated"] = True
            if isinstance(o.get("full_elements"), int):
                ent["full_elements"] = int(o["full_elements"])
            # stored_elements: what the store keeps; h5_elements: what the .h5 holds now
            truncated.append({"name": meta[i]["name"],
                              "count": o["count"],
                              "stored_elements": o.get("full_elements"),
                              "h5_elements": int(o["read_back"]),
                              "why": readback_why(meta[i], int(o["read_back"]),
                                                  o.get("full_elements")),
                              # a pack member has no whole digest or GPU compare, so only its
                              # readback counts: its side names the pick, and a cut says why
                              **({"packed": side_of(meta[i])} if meta[i].get("pack") else {}),
                              **({"read_back_cut": meta[i]["read_back_cut"]}
                                 if meta[i].get("read_back_cut") else {})})
        if isinstance(o.get("digest"), dict):
            ent["digest"] = dict(o["digest"])
        if meta[i].get("shape"):
            ent["shape"] = [int(v) for v in meta[i]["shape"]]
        outputs.append(ent)
    side = {"patch_id": pid, "cubin_sha256": rr.cubin_sha256,
            "launch": rr.launch, "outputs": outputs, "elapsed_ms": elapsed_ms,
            # null: the backend did not capture, rendered "unavailable", never an empty capture
            "stdout": getattr(rr, "stdout", None)}
    if truncated:
        side["readback_truncated"] = truncated
    return side


def per_gpu_copy_plan(args_spec: list, meta: list, gpus: int) -> dict:
    """What a plan's h5_every_gpu reads from each of ``gpus`` GPUs, whatever GPU zero's own
    readback mode: ``{"gpus", "elems": {param: elements}, "before": [params]}``. A buffer the
    plan names an input is read before the first launch, so it is what that GPU launched
    from."""
    elems, before = {}, []
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if a.get("kind") != "buffer":
            continue
        elems[pi] = per_gpu_copy_elems(a.get("count"), a.get("read_back", 0)
                                       if m.get("read_back_explicit") else None)
        if m.get("role") == "input":
            before.append(pi)
    return {"gpus": int(gpus), "elems": elems, "before": before}


class HeldValues(list):
    """A read-back row's values that the run's .h5 stores whole (:func:`mark_held`). To every
    reader and to JSON it is a plain list, so the mark never reaches a reply or a stored record;
    only an MCP reply made from the live payload may cut it (mcp_binding._cut_values). ``saved``
    is the most values the .h5 keeps of the row's output ("Saved outputs", run_h5.saved_caps), or
    None where it keeps every value read back."""
    saved: Optional[int] = None


def _held(values, saved: Optional[int]) -> HeldValues:
    held = HeldValues(values)
    held.saved = saved
    return held


def held_rows(payload: dict, held: set, compare_rows=()):
    """Each read-back row of a run's reply (``outputs``, or a compare's two sides) whose values
    the run's .h5 stores whole (``held``: write_run_h5's ``("got" | "ref", param)``, filled only
    once the file is written). An original buffer the compare found bit-identical over all its
    values counts as held when the patched copy is, because that copy then starts with the same
    values (the inputs, normally). The one rule both the trim and the MCP cut go by."""
    # param -> the window compared bit-identical (never a pass within tolerance)
    same = {r.get("param"): r.get("read_back") for r in compare_rows or ()
            if r.get("identical") is True}
    for side_k, key in ((None, "got"), ("original", "ref"), ("patched", "got")):
        for o in ((payload if side_k is None else payload.get(side_k)) or {}).get("outputs") or ():
            pi = o.get("param") if isinstance(o, dict) else None
            if isinstance(o.get("values") if pi is not None else None, list) and (
                    (key, pi) in held or (key == "ref" and ("got", pi) in held
                                          and same.get(pi) == len(o["values"]))):
                yield o


def mark_held(payload: dict, held: set, compare_rows=(), saved: Optional[dict] = None) -> None:
    """Mark, in place, each of :func:`held_rows` as :class:`HeldValues`, with its output's cap in
    ``saved`` (run_h5.saved_caps, as the file was written)."""
    for o in held_rows(payload, held, compare_rows):
        o["values"] = _held(o["values"], (saved or {}).get(o.get("param")))


def trim_compare_values(payload: dict, held: set, compare_rows=()) -> None:
    """Cut to the head glimpse, in place, each compare side's `values` that the run's .h5 stores
    whole (:func:`held_rows`); every other row ships whole.

    Called after the verdict, the digests and the .h5 have read the whole window, so only the
    reply shrinks; each row's `read_back` still says what was compared."""
    for o in held_rows(payload, held, compare_rows):
        o["values"] = _held(o["values"][:_HEAD_ELEMS], getattr(o["values"], "saved", None))


def trim_default_values(payload: dict, held: set, meta: list) -> None:
    """Cut a plain run's `values` to the head glimpse, in place, for each buffer the request left
    to the default window whose values the run read back whole for its .h5 (``held``), so the
    reply is the size it was when that window rode as a glimpse. Each row's `read_back` still says
    what the run read back; the .h5 keeps of it what "Saved outputs" allows (HeldValues.saved)."""
    for o in payload.get("outputs") or ():
        pi = o.get("param") if isinstance(o, dict) else None
        if (isinstance(pi, int) and ("got", pi) in held and pi < len(meta)
                and meta[pi].get("read_back_default")):
            o["values"] = _held(o["values"][:_HEAD_ELEMS], getattr(o["values"], "saved", None))


def run_of(prepared, picks: Optional[dict]) -> ReadbackRun:
    """The ReadbackRun of a prepared launch under ``picks`` ({inputs, outputs}, None for none)."""
    from ... import mcp_exec
    kw = readback_kw(prepared)
    return ReadbackRun(expected=prepared.expected, readback_mode=kw["readback_mode"],
                       capture_mode=kw["capture_mode"], compare=kw["compare"],
                       storage=kw["storage"], sides=kw["sides"],
                       readback_elements=dict(picks) if picks is not None else None,
                       gpus=int(kw["per_gpu_plan"]["gpus"]) if kw["per_gpu_plan"] else None,
                       copy_reads=(dict(kw["per_gpu_plan"]["elems"]) if kw["per_gpu_plan"]
                                   else None),
                       probes=kw["probes"], pinned=kw["pinned"],
                       return_head=bool(mcp_exec._seed_caps().get("return_head")),
                       saved=saved_caps_of(prepared), stage_rest=stages_rest(prepared))


def stages_rest(prepared) -> bool:
    """Whether a prepared launch's dispatch may stage the rest of a buffer behind a head return:
    never under an asked "selected", the page's Off, whose .h5 keeps only what comes back."""
    return getattr(prepared, "storage_asked", None) != "selected"


def saved_caps_of(prepared) -> dict:
    """{param: the most values the run's .h5 keeps of that output}: the "Saved outputs" setting,
    or the plan's own ``saved`` count where it is larger (run_h5.saved_caps). The run writes its
    .h5 with these (execute.py), and the preview prices the same file (:func:`saves_of`)."""
    from ..run_h5 import saved_caps
    plan = getattr(prepared.resolution, "plan", None) or {}
    return saved_caps(prepared.cfg.data_dir, prepared.params, plan.get("saved"))


def readback_kw(prepared) -> dict:
    """The readback keys of a prepared launch's dispatch (execute.py passes them to
    :func:`_apply_run_readback_shrinks`, and the readback preview passes the same)."""
    plan = getattr(prepared.resolution, "plan", None) or {}
    return dict(readback_mode=prepared.readback_mode, capture_mode=prepared.capture_mode,
                compare=bool(prepared.compare), storage=prepared.readback_storage,
                sides=2 if prepared.compare else 1,
                readback_elements=prepared.resolution.body.get("readback_elements"),
                per_gpu_plan=prepared.per_gpu_plan, probes=tuple(plan.get("probes") or ()),
                pinned=prepared.predicate is not None)


# The choices the page's save line offers each side (webui/settings.js launch.readback.*), and
# the whole-buffer storage choices (mcp_exec._selects). Any other count a request names is
# answered beside them.
PICKS = ("plan", "0", "10", "4096", "65536", "25%", "100%")
STORAGES = ("auto", "full", "selected")
# the refusal of any other readback_storage (prepare_launch, before an early run's collect too)
STORAGE_REFUSAL = "readback_storage must be 'auto', 'selected' or 'full'"


def storage_used(storage: str, args_spec) -> str:
    """The whole-buffer storage a dispatch of ``args_spec`` under ``storage`` uses: "selected" when
    it reads back only the selected elements, unhashed (mcp_exec._selects), else "full". ``storage``
    is the dispatch's, so an "auto" that this server reads whole is "full" already (prepare.py)."""
    from ... import mcp_exec
    return "selected" if mcp_exec._selects(storage, mcp_exec._buffer_bytes(args_spec)) else "full"


def undecided_note(hint: Optional[str], why: Optional[str], same_as: bool = False) -> str:
    """What a dry run or preview says of an "auto" it leaves to the run (:func:`resolve_storage`):
    the run decides it, the last capabilities known only hint at its answer (``hint``, "selected"
    or "full", with ``why`` it reads whole; None with none known), and "full" settles it. A same_as
    run (``same_as``) compares whole-buffer digests, so it is told that "full" guarantees them."""
    if hint is None:
        known = ("No answer is known yet: it keeps only the selected elements on a KernelBox that "
                 "slices returns on the GPU (and, for a compare, compares whole buffers there: "
                 "run_cubin_reference_compare), and every buffer whole on any other.")
    elif hint == "selected":
        known = ("On the last answer known, it would keep only the selected elements, and "
                 "whole-buffer digests may be null.")
    else:
        known = "On the last answer known, it would read every buffer whole" + (
            f": {why}." if why else ".")
    if same_as:
        known += (" A same_as run compares whole-buffer digests, so it needs every buffer whole, "
                  'which readback_storage: "full" guarantees.')
    return ('readback_storage "auto" is decided when the run starts, from the KernelBox\'s '
            "capabilities then, which a dry run or preview does not ask for. " + known +
            ' Send readback_storage: "full" to keep every buffer whole either way.')


def storage_block(asked: str, default: bool, used: str, buffer_bytes: int, *,
                  side0_used: Optional[str] = None, whole_why: Optional[str] = None,
                  undecided: bool = False, hint: Optional[str] = None,
                  side0_bytes: int = 0, same_as: bool = False) -> dict:
    """A run reply's ``readback_storage``: what was asked (``asked``: "auto" for a request that named
    none, "full" for a same_as run's), whether that was the default (``default``), what the dispatch
    used for these buffers (``used``) and their bytes, and ``side0_used`` when a compare's side 0
    used the other storage (a reference that takes other buffers). ``note`` says what a selected
    side loses and how to ask for "full", or why an "auto" past the threshold read whole.

    A dry run's "auto" past the threshold (``undecided``) is the run's to decide: ``used`` is
    "auto", ``undecided`` true, ``hint`` what the last capabilities known would make of it
    ("selected" or "full", ``whole_why`` why whole), and the note says so (:func:`undecided_note`,
    with a same_as run's need of whole buffers). Below the threshold on both sides
    (``side0_bytes``, a compare's side 0) "auto" keeps every buffer whole on any KernelBox, so
    that answer stands.

    An asked "selected" (the page's Off) reads as "auto" does (:func:`resolve_storage`), so a dry
    run's is "auto" too, but whichever way the run goes its .h5 keeps only what comes back, so it
    is never said to be undecided and its note says so
    (:data:`OFF_NOTE`)."""
    from ... import mcp_exec
    open_ = undecided and max(buffer_bytes, side0_bytes) >= mcp_exec.AUTO_WHOLE_BYTES
    if asked == "auto" and open_:
        return {"asked": asked, "default": bool(default), "used": "auto", "undecided": True,
                **({"hint": hint} if hint else {}), "buffer_bytes": buffer_bytes,
                "note": undecided_note(hint, whole_why, same_as)}
    out = {"asked": asked, "default": bool(default), "used": "auto" if open_ else used,
           "buffer_bytes": buffer_bytes}
    if side0_used is not None and side0_used != used and not open_:
        out["side0_used"] = side0_used
    whole_past = bool(whole_why) and buffer_bytes >= mcp_exec.AUTO_WHOLE_BYTES and not open_
    if asked == "selected":
        out["note"] = OFF_NOTE + (f" This run read every buffer back whole: {whole_why}."
                                  if whole_past and used == "full" else "")
    elif "selected" in (used, side0_used):
        out["note"] = ('readback_storage "auto" keeps buffers whole only below '
                       f'{size_text(mcp_exec.AUTO_WHOLE_BYTES)} in total, so only the selected '
                       # "most": a packed output's selection is not hashed (run_digests)
                       "elements came back and digests may be null (a single run hashes most outputs up to 64 MiB "
                       "whole). For all digests, a same_as baseline or an .h5 that can grow past the selection, "
                       # at most mcp_brief._STR_MAX (300) characters, so an MCP brief carries it whole
                       'use readback_storage: "full".')
    elif asked == "auto" and whole_past:
        out["note"] = f'readback_storage "auto" read every buffer back whole: {whole_why}.'
    return out


# What a reply says of an asked "selected" (storage_block): it reads as "auto" does, and only its
# .h5 keeps less.
OFF_NOTE = ('readback_storage "selected" reads buffers as "auto" does, which keeps them whole only '
            "below 1 MiB in total, so whole-buffer digests may be null, but its .h5 keeps only the "
            "values that come back, with no rest staged for a later fetch. For whole-buffer "
            'digests, a same_as baseline or an .h5 that can grow past the selection, run again with '
            'readback_storage: "full".')


def storage_reply(prepared, side0_args=None) -> dict:
    """:func:`storage_block` of a prepared launch, ``side0_args`` a compare's side 0 arguments
    (:func:`compare_side0_args`)."""
    from ... import mcp_exec
    from .. import run_digests
    storage = prepared.readback_storage
    asked = prepared.storage_asked or storage
    nbytes = mcp_exec._buffer_bytes(prepared.args)
    side0_bytes = mcp_exec._buffer_bytes(side0_args) if side0_args is not None else 0
    # the hint weighs the sides the undecided "auto" it hints at weighs: a compare's larger one
    hint = prepared.storage_hint
    if hint:
        hint = "selected" if mcp_exec._selects(hint, max(nbytes, side0_bytes)) else "full"
    return storage_block(
        asked, "readback_storage" not in prepared.resolution.body,
        storage_used(storage, prepared.args), nbytes,
        side0_used=storage_used(storage, side0_args) if side0_args is not None else None,
        whole_why=prepared.storage_whole_why, undecided=prepared.storage_undecided,
        hint=hint, side0_bytes=side0_bytes,
        same_as=run_digests.asks_digests(prepared.resolution.body))


# why a side read whole that prepare expected to select: the encoder reads the capabilities again
DISPATCH_WHOLE_WHY = ("the KernelBox's capabilities, read again for the dispatch, no longer "
                      "included run_cubin_return_bounded")


def storage_ran(block: Optional[dict], result, side0_result=None) -> Optional[dict]:
    """A run reply's ``readback_storage`` as the dispatch ran it. ``block`` is what prepare expected
    (:func:`storage_reply`); ``used`` and ``side0_used`` become what each side's result says its
    dispatch used (RunResult.readback_storage), so the reply and the record never state prepare's
    expectation where the encoder decided otherwise. A result that names none (no dispatch built
    it) keeps the expected one."""
    if not block:
        return block
    used = getattr(result, "readback_storage", None) or block["used"]
    # a compare's side 0 as its own result says, else as planned, else as side 1 ran
    side0 = (getattr(side0_result, "readback_storage", None) if side0_result is not None
             else None) or block.get("side0_used") or used
    if used == block["used"] and side0 == block.get("side0_used", block["used"]):
        return block
    return storage_block(block["asked"], block["default"], used, block["buffer_bytes"],
                         side0_used=side0, whole_why=DISPATCH_WHOLE_WHY)


def storage_bytes(prepared) -> int:
    """The buffer bytes "auto" weighs against mcp_exec.AUTO_WHOLE_BYTES for a prepared launch: a
    compare's larger side, since its side 0 can take other buffers (:func:`compare_side0_args`)."""
    from ... import mcp_exec
    n = mcp_exec._buffer_bytes(prepared.args)
    return max(n, mcp_exec._buffer_bytes(compare_side0_args(prepared))) if prepared.compare else n


def compare_side0_args(prepared) -> list:
    """A compare's side 0 arguments as its dispatch sends them (execute.py): the reference's own,
    bound by name (ref_signature.ref_spec), where side 0 is a reference with its own signature,
    else this kernel's."""
    from .entry import _wire_args
    side0 = prepared.reference_path or prepared.subject.base
    if prepared.reference_order is not None and side0 == prepared.reference_path:
        from ..ref_signature import ref_spec
        return ref_spec(prepared.args, prepared.reference_order)
    return _wire_args(prepared.args, prepared.entry, ref=side0 == prepared.reference_path)


def asked_storage(body: dict) -> Optional[str]:
    """The readback_storage a request asks, or None when it names none of STORAGES. Absent, it is
    "auto", or "full" for a same_as run, which compares whole-buffer digests."""
    from .. import run_digests
    asked = body.get("readback_storage", "full" if run_digests.asks_digests(body) else "auto")
    return asked if isinstance(asked, str) and asked in STORAGES else None


class StorageChoice(NamedTuple):
    """A request's whole-buffer storage (:func:`resolve_storage`)."""
    storage: str                # what its dispatch uses ("full" for an undecided "auto")
    asked: str                  # what it asked, or its default (asked_storage)
    why: Optional[str]          # why "auto" reads whole here, or would on the last answer known
    undecided: bool             # an "auto" a dry run or preview leaves to the run (cache_only)
    hint: Optional[str] = None  # an undecided "auto" on the last answer known: "auto" or "full"


def resolve_storage(body: dict, *, compare: bool = False,
                    cache_only: bool = False) -> Optional[StorageChoice]:
    """A request's :class:`StorageChoice`, or None when it names no valid storage. ``storage`` is
    "full" for an "auto" that this KernelBox cannot serve by selecting, else "auto" or "full".
    prepare_launch resolves every run with it, :func:`early_storage_serves` judges a collect by
    it, and the readback preview its storage choices, so all three follow one rule.

    A dry run and the preview (``cache_only``, or code inside abi.caps_from_cache) decide no
    "auto": the run does, from the capabilities it reads then, and a cached answer can be stale
    either way (a run asks a cached "no" again). Their "auto" is ``undecided`` and priced at its
    upper bound, "full", with what the cached capabilities would make of it as ``hint`` (None with
    none cached). They never ask the KernelBox.

    An asked "selected" (the page's Off) reads exactly as "auto" does, so it is left to the run,
    read whole and never refused where "auto" is; only its .h5 keeps less, since its dispatch
    stages no rest of any buffer (:func:`stages_rest`)."""
    from ... import abi, mcp_exec
    asked = asked_storage(body)
    if asked is None:
        return None
    inspect = cache_only or abi.caps_cache_only()
    if asked == "full":
        return StorageChoice(asked, asked, None, False)
    if inspect:
        if not mcp_exec.caps_cached():
            return StorageChoice("full", asked, None, True, None)
        why = mcp_exec.auto_whole_reason(compare=compare, cache_only=True)
        return StorageChoice("full", asked, why, True, "full" if why else "auto")
    why = mcp_exec.auto_whole_reason(compare=compare)
    return StorageChoice("full" if why else "auto", asked, why, False)


def early_storage_serves(body: dict, payload) -> bool:
    """Whether an early run's filed result serves a collector: it read every buffer whole wherever
    a fresh run of this request would (:func:`resolve_storage`, capability fallback included), so
    a collector whose own dispatch would keep whole-buffer digests never gets the early job's
    nulls. A failed early run serves as it is, and a request that names no valid storage is never
    served, so its own refusal follows. A result with no readback_storage block was filed by a
    serve whose replies did not say their storage (its default read every buffer whole), so its
    digests decide: it serves unless a buffer came back without one. prepare_launch asks this only
    of a result its local delivery gate would hand over, since the answer can need a capability
    probe.

    An Off collector (an asked "selected") is served only by an early run that asked "selected"
    too, which staged no rest, so it never keeps or fetches a rest another setting's early run
    staged; and an Off early run serves only an Off collector, so an
    Auto or On collector never misses the rest its own run would stage. Past that, "selected"
    reads as "auto" does."""
    from ... import mcp_exec
    asked = asked_storage(body)
    if asked is None:
        return False
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return True
    blk = payload.get("readback_storage")
    if (asked == "selected") != (isinstance(blk, dict) and blk.get("asked") == "selected"):
        return False
    if not isinstance(blk, dict):
        digs = payload.get("digests")
        return not (isinstance(digs, dict) and None in digs.values())
    used, nbytes = blk.get("used"), blk.get("buffer_bytes")
    if used == "full":
        return True
    if not (used == "selected" and asked in ("auto", "selected") and isinstance(nbytes, int)
            and mcp_exec._selects("auto", nbytes)):
        return False
    # The KernelBox is asked only here, where its answer decides: a fresh run's "auto" selects
    # these buffers too, unless this server would read them whole.
    return resolve_storage(body, compare=bool(body.get("compare"))).storage == "auto"


def collected_storage(body: dict, early_block: dict) -> dict:
    """A collected early run's ``readback_storage``: what the collector asked, and what the early
    job's dispatch used (:func:`early_storage_serves` holds that it serves the request)."""
    return storage_block(
        asked_storage(body), "readback_storage" not in body,
        early_block.get("used"), early_block.get("buffer_bytes") or 0,
        side0_used=early_block.get("side0_used"),
        whole_why="the early run this collects read every buffer whole")


def _shapes(storage: str, undecided: bool, off: bool = False) -> list:
    """The KernelBoxes a dry run's or the preview's price of a run under ``storage`` spans, as
    ``(capabilities assumed beside the cached ones, the storage its dispatch uses)``
    (mcp_exec.assuming). A decided storage is priced on the KernelBox the cache describes
    (mcp_exec.UNKNOWN_CAPS, the most capable, with none cached).

    An undecided one is priced on the most capable KernelBox joined with the cache, whatever the
    cache holds, because the run reads the capabilities again and a refresh may add what the cache
    lacks (a volume return, which keeps a packed pick the cache would cut): so its "up to" is never
    below the run's. An "auto" the run decides (past 1 MiB, :func:`resolve_storage`) is priced at
    the most of its outcomes: every buffer whole, only the selected elements (where "auto"
    selects), and selected on a KernelBox without head returns, since a head return keeps a
    10-value glimpse of a derived capture when the run ends and stages the rest, where any other
    keeps the capture.

    Off (``off``, an asked "selected") reads as "auto" does, so it spans the same ways, but it
    stages no rest, so the glimpse a head return keeps of a derived capture is all its .h5 keeps
    of it. A decided Off is therefore priced with head returns and without, unless the cache says
    the KernelBox has them: the run asks a cached "no" again and may find one, and with nothing
    cached the KernelBox may have none."""
    from ... import mcp_exec
    most = dict(mcp_exec.UNKNOWN_CAPS)
    if undecided:
        return [(most, storage), (most, "auto"), (dict(most, run_cubin_return_head=False), "auto")]
    if off and not (mcp_exec.caps_cached() and mcp_exec._seed_caps().get("return_head")):
        return [({"run_cubin_return_head": True, "fetch_blob": True}, storage),
                ({"run_cubin_return_head": False}, storage)]
    return [({}, storage)]


def _most_rows(each: list) -> list:
    """Buffer by buffer, the most several outcomes' rows (:func:`saves_of`) keep and save."""
    each = [rows for rows in each if rows]
    if not each:
        return []
    return [dict(same[0], kept=max(r["kept"] for r in same), saved=max(r["saved"] for r in same),
                 bytes=max(r["bytes"] for r in same)) for same in zip(*each)]


# What a price of several outcomes says before their cuts. The way a run goes depends on what the
# KernelBox it reaches can do (an undecided "auto", resolve_storage), and the ways
# priced are examples of that, not every way a KernelBox may take.
WAYS = "Depending on what the KernelBox can do when the run starts, the run "
MAY_CUT = WAYS + "may cut its readback. If it does: "


def _may_cut(cuts: list) -> Optional[dict]:
    """The cut a price of several outcomes says (:func:`cut_of`'s, or None for each), else None.
    Where only some outcomes cut, it is one the run may make (``may``). Where the outcomes that
    cut do not all cut the same way, it gives each way once, as examples, since none of them is
    the run's. Its other keys are the first cut's."""
    made = [c for c in cuts if c]
    if not made:
        return None
    ways = list(dict.fromkeys(c["words"] for c in made))  # each distinct cut once, in order
    may = {"may": True} if len(made) < len(cuts) else {}
    if len(ways) == 1:
        return dict(made[0], **may, words=MAY_CUT + ways[0]) if may else made[0]
    lead = WAYS + ("may cut" if may else "cuts") + " its readback, for example in one of these ways: "
    return dict(made[0], **may, words=lead + " Or: ".join(ways))


def _most_summary(each: list) -> dict:
    """The most of one choice's outcomes (readback_answer's summaries), buffer by buffer and size
    by size. A cut where any outcome makes one, and ``cut_may`` where only some do, so a choice
    says a cut the run may make as one it may make."""
    if len(each) == 1:
        return each[0]

    def col(key, most=max):
        lists = [s[key] for s in each if s[key]]
        return [most(v) for v in zip(*lists)] if lists else each[0][key]

    def ref(windows):
        known = [w for w in windows if w is not None]
        return max(known) if known else None
    cuts = [s["cut"] for s in each]
    return dict(each[0], saved=col("saved"), kept=col("kept"), refs=col("refs", ref),
                bytes_now=max(s["bytes_now"] for s in each), bytes=max(s["bytes"] for s in each),
                cut=any(cuts), **({"cut_may": True} if any(cuts) and not all(cuts) else {}))


def readback_answer(prepared, base, picks: Optional[dict]) -> dict:
    """What the next run saves, from the run's own readback steps: each buffer's count, what
    comes back and what its .h5 holds, the .h5's bytes and the result leg's against the budget,
    what was cut to fit it (``cut``, :func:`cut_of`), a refusal that is not the readback's size
    (``refusal``: a compare with an output's capture off), and the same for each choice of each
    side and of whole-buffer storage.

    ``prepared`` is the launch as asked, or None when prepare_launch refused it for its
    readback; ``base`` is the same launch with "plan" on both sides and no readback gates
    (None when ``picks`` are both "plan" and the ask prepared), from which a side's "plan"
    choice and a refused ask are replayed. ``picks`` None is a request that names none: it is
    answered as it runs, with its derived captures, each storage choice as the same request
    with that storage, and each pick from ``base`` as a client that sends that pick gets it.

    The preview decides no "auto" past 1 MiB (:func:`resolve_storage`): the run does. Such an
    "auto", the setting or a choice, says it is ``undecided`` and is priced at the most of the
    ways the run may go (:func:`_shapes`), buffer by buffer, so its "up to" is never below what
    the run keeps, whether the page counts what the .h5 holds once opened or when the run ends
    (Your Modal GPU). Every other choice is decided, on any cache.

    A "selected" (the page's Off) reads as "auto" does, so it is priced on the same ways, but it
    stages no rest, so it saves only what comes back (:func:`saves_of`) and has no storage left to
    decide: it is never said to be ``undecided``. Where its ways keep different counts, the answer
    says so (``kept_differ``, ``saved_differ``) and the page says its sizes as the most."""
    from ... import mcp_exec
    src = prepared if prepared is not None else base
    nbytes = storage_bytes(src)
    # the setting as asked ("auto" stays "auto" where it reads whole), not the storage it resolved to
    setting = src.storage_asked or src.readback_storage
    # an "auto" past 1 MiB is the run's to decide (resolve_storage), and priced at the most of
    # the ways the run may go; so is a "selected", which reads as "auto" does
    open_ = bool(src.storage_undecided) and mcp_exec._selects("auto", nbytes)
    undecided = open_ and setting == "auto"
    shapes = _shapes(src.readback_storage, open_, off=setting == "selected")

    def asked(r: ReadbackRun) -> Outcome:
        # the request as asked, settled as its dispatch would be under r's storage
        if prepared is None:
            return replay(r, base.args, base.params)
        args, meta = _copied(prepared.args, prepared.params)
        if r.assumed:
            # prepare cut the budget on the cached capabilities, which this way the run may go
            # does not assume (a volume return keeps a packed pick the cache would cut), and the
            # run cuts again on what it reads
            _uncut_budget(args, meta)
        kw = readback_kw(prepared)
        # the cut caps the copies in place, so the preview cuts its own copy of the plan
        pg = kw["per_gpu_plan"]
        kw["per_gpu_plan"] = dict(pg, elems=dict(pg["elems"])) if pg else None
        _apply_run_readback_shrinks(args, meta, prepared.expected, **dict(
            kw, readback_elements=r.readback_elements, storage=r.storage))
        return Outcome(None, args, meta, kw["per_gpu_plan"])

    def summary(o: Outcome, r: ReadbackRun, side=None) -> dict:
        rows = saves_of(r, o)
        mine = [x for x in rows if side is None or x["side"] == side]
        return {"saved": [x["saved"] for x in mine],
                # what comes back of each buffer, and the .h5's bytes when the run ends: a staged rest
                # is the file's only once an open fetches it (Your Modal GPU's never is)
                "kept": [x["kept"] for x in mine],
                "bytes_now": h5_bytes(r, o, _rows_now(rows), side),
                # the window of the reference and differences kept beside each output with a
                # reference (it never grows on open), None beside every other buffer
                "refs": [x["kept"] if x["side"] == "outputs" and x["kept"]
                         and _judged_bytes(r, o.args[x["param"]], x["elem"]) else None
                         for x in mine],
                "bytes": h5_bytes(r, o, rows, side),
                # whether this choice's buffers were cut to fit the budget or the per-buffer
                # cap (a side's own; the outputs' with every GPU's copies), so a side's choice
                # never says a cut it does not make
                "cut": _cut_on(o, side),
                # the refusal's code (a compare with an output's capture off): it never runs
                "refused": o.refusal[1].get("code") if o.refusal is not None else None}

    def choice(shapes: list, how, side=None, stage_rest: Optional[bool] = None) -> dict:
        # one choice's summary, the most of its outcomes, each settled and counted on its
        # KernelBox; stage_rest None keeps the setting's
        each = []
        for caps, storage in shapes:
            with mcp_exec.assuming(caps):
                r = replace(run_of(src, picks), storage=storage, assumed=bool(caps))
                if stage_rest is not None:
                    r = replace(r, stage_rest=stage_rest)
                each.append(summary(how(r), r, side))
        return _most_summary(each)

    # the run as asked, on each KernelBox its price spans
    tops = []
    for caps, storage in shapes:
        with mcp_exec.assuming(caps):
            r = replace(run_of(src, picks), storage=storage, assumed=bool(caps))
            o = asked(r)
            rows_r = saves_of(r, o)
            tops.append({"run": r, "now": o, "rows": rows_r, "bytes": h5_bytes(r, o, rows_r),
                         "bytes_now": h5_bytes(r, o, _rows_now(rows_r)), "leg": leg_bytes(r, o),
                         "cut": cut_of(o.args, o.meta, o.per_gpu, r.stage_rest)})
    run, now = tops[0]["run"], tops[0]["now"]
    rows = _most_rows([t["rows"] for t in tops])
    # whether the ways it may go keep different counts or sizes when the run ends (kept) and once
    # the .h5 is opened (saved): where they do, the save line says each as the most
    def differ(field: str, size: str) -> bool:
        return len({(tuple(r[field] for r in t["rows"]), t[size]) for t in tops}) > 1
    staged = any(r["saved"] > r["kept"] for r in rows)
    asked_picks = picks or {}

    def picked(side: str, p: str):
        # how a run settles this side's pick p: the request's own pick is the run as asked
        if p == asked_picks.get(side):
            return asked
        if p == "plan" or picks is None:
            # the plan's own choice, or a pick a request that names none would send, with
            # base's own copy counts (run's are the asked launch's); None without a base
            return None if base is None else (
                lambda r: replay(replace(run_of(base, picks), storage=r.storage,
                                         assumed=r.assumed), base.args,
                                 base.params, {side: p}))
        return lambda r: replay(r, src.args, src.params, {side: p})

    options: dict = {}
    for side in ("outputs", "inputs"):
        if not any(r["side"] == side for r in rows):
            continue
        listed = list(PICKS) + ([asked_picks[side]] if asked_picks.get(side, "plan") not in PICKS
                                else [])
        options[side] = [dict(choice(shapes, how, side),
                              pick=p)
                         for p in listed if (how := picked(side, p)) is not None]

    def stored(q: str) -> dict:
        # each storage choice as a run of it resolves here (resolve_storage): an "auto" past
        # 1 MiB is the run's to decide, a "selected" is priced as it is but stages nothing, so
        # it is never said to be undecided, and "full" is decided
        c = resolve_storage({"readback_storage": q}, compare=run.compare, cache_only=True)
        open_q = c.undecided and mcp_exec._selects("auto", nbytes)
        how = asked if c.storage == src.readback_storage else (
            lambda r: replay(r, src.args, src.params))
        return dict(choice(_shapes(c.storage, open_q, off=q == "selected"), how,
                           stage_rest=q != "selected"),
                    pick=q, **({"undecided": True} if open_q and q == "auto" else {}))

    options["storage"] = [stored(q) for q in STORAGES]
    return {"picks": dict(picks or {"inputs": None, "outputs": None}, storage=setting),
            **({"undecided": True} if undecided else {}),
            "budget": int(_rb_budget()), "sides": run.sides, "gpus": run.gpus,
            "buffers": rows, "bytes": max(t["bytes"] for t in tops),
            "leg_bytes": max(t["leg"] for t in tops),
            # the .h5's values when the run ends (each buffer's kept), and how long the GPU server
            # keeps the staged rest (saved beyond kept) for an open or a download to fetch
            "bytes_now": max(t["bytes_now"] for t in tops),
            "staged_s": staged_s() if staged else None,
            # what the budget cut: one the run may make where only some ways it may go cut it, and
            # each way's, as examples, where they cut differently
            "cut": _may_cut([t["cut"] for t in tops]),
            **({"kept_differ": True} if differ("kept", "bytes_now") else {}),
            **({"saved_differ": True} if differ("saved", "bytes") else {}),
            # a refusal that is not the readback's size (a compare with an output's capture off)
            "refusal": ({"code": now.refusal[1].get("code"), "error": now.refusal[1].get("error")}
                        if now.refusal is not None else None),
            "options": options,
            "alloc_bytes": mcp_exec._buffer_bytes(src.args),
            "auto_whole_bytes": mcp_exec.AUTO_WHOLE_BYTES}
