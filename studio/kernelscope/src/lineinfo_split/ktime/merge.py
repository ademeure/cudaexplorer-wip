"""ktime merge: shard buffers -> one per-point clock table (docs/KTIME_PLAN.md D6/D11), with
anchor drift measured across shards.

SR_CLOCKLO is 32-bit and free-running, so every delta is (a - b) mod 2^32 against the same
warp's entry anchor: exact while a warp's span is under 2^32 cycles (model.clock_wrap_s; the
artifact's ``clock.wrap`` says it per arch). Clock 0 means unfired (FLAG_SENTINEL_ZERO).
"""
from __future__ import annotations

from bisect import bisect_right

import os
import struct

import numpy as np

from .model import (FILE_HEADER, HEADER_COUNT_WORD, META_WORDS, KtimeError,
                    key_owner, pre_pid)


def point_name(pid: int) -> str:
    """A slot-map key as a reader can resolve it: a pre stamp's (-pid-1) or producer stamp's
    negative key is spelled as the point it belongs to (D11.1)."""
    owner, what = key_owner(pid)
    if what == "post":
        return f"point {pid}"
    return f"point {owner} {'producer' if what == 'prod' else 'pre'}"


_U32 = 1 << 32
# An anchor whose position differs across shards by more than this (or DRIFT_TOL_FRAC of it)
# means the shards saw different timing: the merge warns, never refuses.
DRIFT_TOL_CY = 32
DRIFT_TOL_FRAC = 0.05


def decode_header(raw: bytes) -> int:
    """The header counter (D11): warps that took a slot through the exit block's atomic."""
    if len(raw) < FILE_HEADER:
        raise KtimeError("ktime_identity_gate",
                         f"ktime buffer short: {len(raw)} bytes, no header")
    return struct.unpack_from("<I", raw, 4 * HEADER_COUNT_WORD)[0]


def decode_table(raw: bytes, table_words: int) -> list:
    """The per-SM counter table (D11): ``table_words`` u32 after the header."""
    n = int(table_words)
    if n <= 0:
        return []
    return list(struct.unpack_from(f"<{n}I", raw, FILE_HEADER))


def decode_buffer(raw: bytes, warp_slots: int, words_per_warp: int,
                  table_words: int = 0):
    """-> [{smid, exit_id, flags, warp, clocks}] per warp slot (``warp``: meta word 3, the
    global warp index; 0 where nothing wrote). Slot 0 follows the header and counter table."""
    base = FILE_HEADER + 4 * int(table_words)
    need = base + 4 * words_per_warp * warp_slots
    if len(raw) < need:
        raise KtimeError(
            "ktime_identity_gate",
            f"ktime buffer short: {len(raw)} bytes, need {need} "
            f"({warp_slots} warps x {words_per_warp} words + header"
            f"{' + ' + str(table_words) + ' table words' if table_words else ''})")
    if warp_slots <= 0:
        return []
    # One numpy view of every slot, then plain lists: the same ints a per-slot unpack gives.
    rows = np.frombuffer(raw, dtype="<u4", count=warp_slots * words_per_warp,
                         offset=base).reshape(warp_slots, words_per_warp)
    return [{"smid": m[0], "exit_id": m[1], "flags": m[2], "warp": m[3], "clocks": c}
            for m, c in zip(rows[:, :META_WORDS].tolist(), rows[:, META_WORDS:].tolist())]


def rel(clock: int, base: int) -> int:
    """Wrap-safe cycles since `base` (both u32)."""
    return (clock - base) % _U32


def _median(v: list):
    """The middle of a sorted list (the lower of an even pair): whole cycles, never averaged."""
    return v[len(v) // 2]


def merge_shards(shards: list[dict], raw_keys=(),
                 raw_index: int = 0) -> dict:
    """shards: [{"shard", "slot_of_pid", "warps" (decode_buffer output), "rings",
    "loops", "warp_totals"}]. Anchors are pids present in every shard. A stamp past its warp's
    ``warp_totals`` (entry to last exit stamp; one before the entry wraps past it too) is outside
    the warp's lifetime: it reads as unfired, and the shard's warning counts it.

    Every shard is a separate launch, so its clocks compare only with its own entry stamp; its
    points are then placed in shard 0's frame piecewise (D6). What alignment cannot remove is
    the residual: how much the shards disagree about the span between consecutive anchors.

    ``raw_keys`` (D2.4 marks): keys whose same-launch column is kept beside the aligned one,
    ``merged["raw"][key]``, from the shard that planned the point (an anchor: the shard at
    ``raw_index``), so marks of one shard compare within one launch.

    Ring records (D8) align their words like any clock;
    the counter stays raw; a ring in ``raw_keys`` also keeps ``raw_words`` and ``raw_shard``.

    -> {"warps", "points": {pid: [aligned clock|None]}, "raw", "rings", "loops",
        "anchor_drift": {"raw", "residual", "residual_tolerance", "ok", "aligned",
                         "residual_per_shard"}, "shard_drift", "warnings"}
    """
    if not shards:
        raise KtimeError("ktime_no_budget", "merge called with no shards")
    n_warps = len(shards[0]["warps"])
    for s in shards:
        if len(s["warps"]) != n_warps:
            raise KtimeError(
                "ktime_identity_gate",
                f"shard {s['shard']}: {len(s['warps'])} warp slots vs "
                f"{n_warps} in shard {shards[0]['shard']} — the shards "
                f"did not run the same launch")
    anchor_pids = set.intersection(*(set(s["slot_of_pid"]) for s in shards))
    # The column merge is 10-50x faster on a big grid. Anything it cannot hold exactly falls
    # back to the loops, and so does a merge naming ``raw_keys``: it keeps no same-launch words.
    if os.environ.get("KTIME_MERGE_COLUMNS", "1") != "0" and not raw_keys:
        try:
            return _carry_log(_merge_columns(shards, n_warps, anchor_pids), shards)
        except _ColumnsFallback:
            pass
    return _carry_log(_merge(_ListColumns(shards, n_warps, anchor_pids), raw_keys, raw_index),
                      shards)


def _merge_columns(shards: list, n_warps: int, anchor_pids: set) -> dict:
    """merge_shards' answer from numpy columns."""
    return _merge(_ArrayColumns(shards, n_warps, anchor_pids))


def _merge(cols, raw_keys=(), raw_index: int = 0) -> dict:
    """The merge over one column backend (_ListColumns or _ArrayColumns)."""
    shards = cols.shards
    warnings = [_entry_zero_warning(s, n_bad, cols.n)
                for s, n_bad in zip(shards, cols.entry_zeros()) if n_bad]
    keep_raw = set(raw_keys or ())
    if not 0 <= raw_index < len(shards):
        raw_index = 0
    points, raw_out = _merge_points(cols, keep_raw, raw_index)
    rings = _merge_rings(cols, keep_raw, points)
    _borrowed_last(points, raw_out, rings, keep_raw)
    loops = _merge_loops(cols)
    warnings += [_outside_warning(s, words, warps, cols.n)
                 for s, (words, warps) in zip(shards, cols.outside_lifetime()) if words]
    anchor_drift, shard_drift = _drift(cols, warnings)
    # Meta consistency: one launch shape gives the same exit ids (SMIDs may differ).
    x0 = [w["exit_id"] for w in shards[0]["warps"]]
    mism = sum(1 for s in shards[1:]
               for a, b in zip(x0, (w["exit_id"] for w in s["warps"])) if b != a)
    if mism:
        warnings.append(
            f"{mism} warp slots took a different EXIT across shards — "
            f"dynamic behavior differed; per-shard views kept")
    # D14: the smem ring rides shard 0 raw; the report decodes it per warp.
    smem_ring = shards[0].get("smem_ring")
    if smem_ring:
        smem_ring = dict(smem_ring, entry_slot=shards[0].get("entry_slot"))
    return {"warps": shards[0]["warps"], "points": points, "rings": rings,
            **({"raw": raw_out, "raw_shard": shards[raw_index]["shard"]} if keep_raw else {}),
            "smem_ring": smem_ring, "loops": loops, "relative": True,
            **({"global_rings": shards[0]["global_rings"]} if shards[0].get("global_rings") else {}),
            # D21: the drained ring's buffers, shard 0's like the ring's words
            **({"drain": shards[0]["drain"]} if shards[0].get("drain") else {}),
            "anchor_drift": anchor_drift, "shard_drift": shard_drift, "warnings": warnings}


def _entry_zero_warning(s: dict, n_bad: int, n_warps: int) -> str:
    """A captured warp whose entry stamp reads 0 loses every word, so it is named rather than
    silently read as "no measurable waits"."""
    return (f"shard {s['shard']}: {n_bad} of {n_warps} captured warps "
            f"carry clock words but an entry stamp of 0, so every "
            f"clock word of those warps is dropped (the words are "
            f"entry-relative, D6): the entry capture did not run, or "
            f"a later row overwrote its register before the exit block")


def _outside_warning(s: dict, n_words: int, n_warps: int, n: int) -> str:
    """Stamps outside their warp's lifetime are dropped like an unfired word, and named."""
    return (f"shard {s['shard']}: {n_words} stamp(s) in {n_warps} of {n} captured warps fall "
            f"outside their warp's lifetime (before its entry stamp or after its last exit "
            f"stamp), so they read as unfired: a stray store reached the record, or the word "
            f"was overwritten before the exit block stored it")


def _lifetimes(s: dict, n_warps: int):
    """Per warp, its entry-relative lifetime (``warp_totals``: entry to last exit stamp), None
    where unknown; None for a shard without them."""
    t = s.get("warp_totals")
    return list(t) if t is not None and len(t) == n_warps else None


def _merge_points(cols, keep_raw: set, raw_index: int) -> tuple:
    """({key: aligned column}, {key: same-launch column}) of every slot-map key.

    The canonical column of a post stamp is shard 0's for an anchor (per warp, the first
    shard that captured it), else the planning shard's. A pair aligns on its pre stamp and a
    producer stamp on its wait's, so wait and total never change under alignment."""
    points: dict = {}
    anchor_src: dict = {}  # pid -> per warp, the shard its column came from
    prod_cols: dict = {}  # key -> {shard index: aligned column}
    raw_out: dict = {}
    for i, s in enumerate(cols.shards):
        raw_cols = {pid: cols.entry_rel(i, slot) for pid, slot in s["slot_of_pid"].items()}
        for pid, col in raw_cols.items():
            if pid in keep_raw and (i == raw_index if pid in cols.anchor_pids
                                    else pid not in raw_out):
                raw_out[pid] = col
            owner, what = key_owner(pid)
            lead = None
            if what == "post":
                lead = raw_cols.get(pre_pid(pid))
            elif what == "prod":
                lead = raw_cols.get(pre_pid(owner), raw_cols.get(owner))
            aligned = cols.align(i, col, lead)
            if what == "prod":
                # Settled below: the word must come from the shard of the wait's own words, or
                # total would subtract two launches' clocks.
                prod_cols.setdefault(pid, {})[i] = aligned
                continue
            if pid in points and pid in cols.anchor_pids:
                # Warps an arrival-order filter left out of shard 0 (D11) take this shard's.
                points[pid] = cols.recover(points[pid], aligned, anchor_src[pid], i)
                continue
            points[pid] = aligned
            anchor_src.setdefault(pid, cols.from_shard(i))
    for pid, by_shard in prod_cols.items():
        owner, _what = key_owner(pid)
        src = anchor_src.get(owner)
        if src is None or pid in points:
            continue
        # Per warp, the shard the wait's post came from.
        col = cols.pick(by_shard, src)
        if col is not None:
            points[pid] = col
    return {pid: cols.out(col) for pid, col in points.items()}, raw_out


def _first_records(cols, kind: str, key: str):
    """(shard index, shard, key, record) for the first shard's record of each key: an
    anchor's is shard 0's."""
    seen = set()
    for i, s in enumerate(cols.shards):
        for r in s.get(kind) or ():
            k = int(r[key])
            if k not in seen:
                seen.add(k)
                yield i, s, k, r


def _merge_rings(cols, keep_raw: set, points: dict) -> dict:
    """D8 rings: words aligned like any clock (a pre-post entry on its own pre word), the
    counter raw."""
    rings: dict = {}
    for i, s, pid, r in _first_records(cols, "rings", "pid"):
        raw = [cols.entry_rel(i, int(r["start"]) + j) for j in range(int(r["words"]))]
        pair = r["layout"] == "pre-post"
        words = [cols.out(cols.align(i, col, raw[j - 1] if (pair and j % 2) else None))
                 for j, col in enumerate(raw)]
        rings[pid] = {"layout": r["layout"], "entries": int(r["entries"]), "words": words,
                      "count": cols.word(i, int(r["count"]))}
        if pid in keep_raw or (pid not in points and pre_pid(pid) in keep_raw):
            # D2.4: a mark names this loop point: keep the launch's own entry-relative words.
            # A borrowed ring's point has no clock word (``_borrowed_last``), so a mark naming
            # its first stamp takes that column from the ring too.
            rings[pid].update(raw_words=raw, raw_shard=s["shard"])
    return rings


def _borrowed_last(points: dict, raw_out: dict, rings: dict, keep_raw: set) -> None:
    """THE BORROWED RING (D8): a ring point whose stamps live in registers borrowed at the
    firing's rows has no clock word of its own, so the exit block stored nothing for it. Its
    last firing is the ring's newest entry, ``(count - 1) % entries``, and that entry's words
    become its columns here (the pre stamp's under ``pre_pid``), so every reader of ``points``
    sees the point as it sees one whose home reached the exit block. A warp whose counter is 0
    or unread stays unfired. A ring kept for a mark (``raw_words``) gives each named stamp its
    same-launch column the same way."""
    for pid, r in rings.items():
        if pid in points:
            continue
        pair, entries = r["layout"] == "pre-post", int(r["entries"])
        newest = [(int(c) - 1) % entries if c else None for c in r["count"]]

        def last(words: list, k: int) -> list:
            return [None if e is None else words[2 * e + k if pair else e][w]
                    for w, e in enumerate(newest)]

        for out, words, named in ((points, r["words"], None),
                                  (raw_out, r.get("raw_words"), keep_raw)):
            if words is None:
                continue
            got = {pid: last(words, 1 if pair else 0)}
            if pair:
                got[pre_pid(pid)] = last(words, 0)
            out.update((key, col) for key, col in got.items() if named is None or key in named)


def _merge_loops(cols) -> dict:
    """D8 loop records, the first shard's of each header: the iteration counter raw, the start
    clock (THE LOOP CLOCK) and the last pass's (D17 THE PASS STORE) entry-relative and aligned
    like any stamp."""
    out = {}
    for i, s, h, r in _first_records(cols, "loops", "header"):
        rec = dict(r, shard=s["shard"], count=cols.word(i, int(r["count"])))
        for clock in ("start", "last"):
            if r.get(clock) is not None:
                rec[clock] = cols.out(cols.align(i, cols.entry_rel(i, int(r[clock])), None))
        out[h] = rec
    return out


def _drift(cols, warnings: list) -> tuple:
    """(anchor_drift, shard_drift). Raw drift is an anchor's own position, shard k against
    shard 0: how far apart the launches ran. The residual is what alignment cannot remove,
    judged against 5 % of the span (floor 32 cy) so a launch that merely ran a little slower
    stays quiet. Per shard (D11 shards[].anchor_drift) the worst residual is ranked by its
    own tolerance, so ok == (max <= tol) by construction."""
    shards = cols.shards
    shard_drift = {s["shard"]: {"max_cycles": 0, "tolerance": DRIFT_TOL_CY,
                                "ok": True, "raw_cycles": 0}
                   for s in shards}
    raw_drift: dict = {}
    residual, residual_tol = 0, DRIFT_TOL_CY
    residual_between = None
    residual_ratio = 0.0
    per_shard_res = {}
    tested = 0  # shards with a span to check
    if len(shards) > 1:
        raw_drift = cols.raw_drift(shard_drift)
        for i in range(1, len(shards)):
            key = shards[i]["shard"]
            best, worst = 0, 0.0
            spans = cols.span_medians(i)
            # A shard with no common span cannot be tested and must not read as clean.
            tested += bool(spans)
            for (a, c), (med, s0_med) in sorted(spans.items()):
                tol = _tolerance(s0_med)
                best = max(best, med)
                # Ranked by its own tolerance, never by cycles: a long wide stretch must not
                # hide a short one over its own.
                if med / tol > worst:
                    worst = med / tol
                    shard_drift[key].update({"max_cycles": med, "tolerance": tol,
                                             "ok": med <= tol})
                if med / tol > residual_ratio:
                    residual_ratio = med / tol
                    residual, residual_tol = med, tol
                    residual_between = (a, c)
            per_shard_res[key] = best
        if residual > residual_tol:
            warnings.append(_residual_warning(residual, residual_tol, residual_between,
                                              max((d["med"] for d in raw_drift.values()),
                                                  default=0)))
    return ({"raw": raw_drift, "residual": residual, "residual_tolerance": residual_tol,
             "ok": residual <= residual_tol, "testable": tested > 0,
             "aligned": len(shards) > 1, "residual_per_shard": per_shard_res},
            shard_drift)


def _residual_warning(residual: int, tol: int, between: tuple, raw_worst: int) -> str:
    a, c = between
    # Pids through point_name: a pre stamp's negative key resolves for no reader.
    return (f"anchors align across shards to a RESIDUAL of {residual} "
            f"cy (tolerance {tol}), between "
            f"{point_name(a)} and {point_name(c)}: the launches "
            f"disagree by that much about the span between those "
            f"two anchors, so every point inside it was stretched "
            f"by that much. The raw offset before alignment was "
            f"{raw_worst} cy (median, worst anchor). Each point's "
            f"own wait (post - pre) is exact; POSITIONS of points "
            f"from different shards carry the residual")


def _carry_log(merged: dict, shards: list) -> dict:
    """D17: the direct firing log rides its one shard raw, like the smem ring, for the report
    to decode per warp. A merge whose shards carry no log is returned untouched."""
    logs = [s for s in shards if s.get("direct_log")]
    if not logs:
        return merged
    if len(logs) > 1 or logs[0] is not shards[0]:
        raise KtimeError(
            "ktime_identity_gate",
            f"direct log on shard(s) {[s['shard'] for s in logs]}: direct "
            f"capture is one shard, and the log is read in shard "
            f"{shards[0]['shard']}'s frame")
    merged["direct_log"] = dict(shards[0]["direct_log"],
                                entry_slot=shards[0].get("entry_slot"))
    return merged


# THE LOOPS: a column is a list per warp, None where the word or the entry did not fire.

class _ListColumns:
    """The merge's columns as per-warp lists: the reference the column merge must equal."""

    def __init__(self, shards: list, n_warps: int, anchor_pids: set):
        self.shards, self.n, self.anchor_pids = shards, n_warps, anchor_pids
        self.ends = [_lifetimes(s, n_warps) for s in shards]
        self.tabs = [_anchor_table(s, anchor_pids, n_warps, end)
                     for s, end in zip(shards, self.ends)]
        self.aligners = [_aligner(self.tabs[0], t) for t in self.tabs]
        # Warps a shard holds no record for (an arrival-order filter, D11; their rows are all
        # zero) take their anchors from the first shard that captured them, and their totals
        # read as absent, never zero.
        self.absent = [[not any(w["clocks"]) for w in s["warps"]] for s in shards]
        # per shard, {slot: warps} of the stamps outside their warp's lifetime
        self.outside = [{} for _ in shards]

    def entry_zeros(self) -> list:
        """Per shard, the captured warps whose entry stamp reads 0."""
        return [0 if s.get("entry_slot") is None else
                sum(1 for w, r in enumerate(s["warps"])
                    if not self.absent[i][w] and not r["clocks"][s["entry_slot"]])
                for i, s in enumerate(self.shards)]

    def outside_lifetime(self) -> list:
        """Per shard, ``(stamps, warps)`` outside their warp's lifetime among the words read."""
        return [(sum(map(len, d.values())), len(set().union(*d.values()))) for d in self.outside]

    def entry_rel(self, i: int, slot: int) -> list:
        """One word entry-relative in its own shard; None where it or the entry did not fire,
        or where it falls outside the warp's lifetime."""
        s = self.shards[i]
        es = s.get("entry_slot")
        end = self.ends[i]
        col = [None] * self.n
        for w in range(self.n):
            c = s["warps"][w]["clocks"][slot]
            e = s["warps"][w]["clocks"][es] if es is not None else None
            if c == 0 or not e:
                continue
            r = rel(c, e)
            if end is not None and end[w] is not None and r > end[w]:
                self.outside[i].setdefault(slot, set()).add(w)
                continue
            col[w] = r
        return col

    def align(self, i: int, col: list, lead) -> list:
        return _align_column(col, lead, self.aligners[i])

    def word(self, i: int, k: int) -> list:
        """A raw word (a count, never relative); None where the shard has no record of the
        warp."""
        s = self.shards[i]
        return [None if self.absent[i][w] else s["warps"][w]["clocks"][k]
                for w in range(self.n)]

    def from_shard(self, i: int) -> list:
        return [i] * self.n

    def recover(self, col: list, aligned: list, src: list, i: int) -> list:
        for w, (a, b) in enumerate(zip(col, aligned)):
            if a is None and self.absent[0][w] and b is not None:
                col[w] = b
                src[w] = i
        return col

    def pick(self, by_shard: dict, src: list):
        col = [None] * self.n
        for w in range(self.n):
            c = by_shard.get(src[w])
            if c is not None:
                col[w] = c[w]
        return col if any(v is not None for v in col) else None

    @staticmethod
    def out(col: list) -> list:
        return col

    def raw_drift(self, shard_drift: dict) -> dict:
        """{anchor: {med, max, n, pos_med}} over every warp and shard; each shard's own median
        goes to its ``raw_cycles``."""
        base_w = [{q: p for p, q in row} for row in self.tabs[0]]
        mine = [[{q: p for p, q in row} for row in tab] for tab in self.tabs]
        out = {}
        for pid in sorted(self.anchor_pids):
            deltas, pos = [], []
            for i in range(1, len(self.shards)):
                d_here, p_here = [], []
                for w in range(self.n):
                    a = base_w[w].get(pid)
                    b = mine[i][w].get(pid)
                    if a is None or b is None:
                        continue
                    d_here.append(abs(a - b))
                    p_here.append(a)
                deltas += d_here
                pos += p_here
                if d_here:
                    drift = shard_drift[self.shards[i]["shard"]]
                    drift["raw_cycles"] = max(drift["raw_cycles"], _median(sorted(d_here)))
            if deltas:
                deltas.sort()
                pos.sort()
                out[pid] = {"med": _median(deltas), "max": deltas[-1], "n": len(deltas),
                            "pos_med": _median(pos)}
        return out

    def span_medians(self, i: int) -> dict:
        """{(a, c): (median |span_k - span_0|, median span_0)} over the warps."""
        return {key: (_median(sorted(abs(sk - s0) for sk, s0 in rows)),
                      _median(sorted(s0 for _sk, s0 in rows)))
                for key, rows in _spans(self.tabs[0], self.tabs[i], self.n).items()}


def _anchor_table(s: dict, anchor_pids, n_warps: int, end=None) -> list:
    """One shard -> per warp, the sorted [(position, pid)] of every anchor that fired within
    the warp's lifetime (``end``, _lifetimes)."""
    es = s.get("entry_slot")
    tab = []
    for w in range(n_warps):
        e = s["warps"][w]["clocks"][es] if es is not None else None
        top = end[w] if end is not None and end[w] is not None else None
        row = []
        if e:
            for pid in anchor_pids:
                c = s["warps"][w]["clocks"][s["slot_of_pid"][pid]]
                if c and (top is None or rel(c, e) <= top):
                    row.append((rel(c, e), pid))
            row.sort()
        tab.append(row)
    return tab


def _aligner(base_tab: list, tab: list):
    """D6 piecewise alignment -> ``at(warp, position)``: the cycles to add so a point of this
    shard sits in shard 0's frame. Per warp, the common anchors bracketing the point map it
    linearly onto shard 0's interval, so a shard that ran 3 % slower is scaled back, not just
    shifted. Past the last common anchor a point takes that anchor's offset; before the first
    it keeps 0 (the entry stamp anchors every frame)."""
    if base_tab is tab:
        return lambda w, pos: 0  # shard 0 already defines the reference frame
    base = [{pid: p for p, pid in row} for row in base_tab]
    pairs_by_warp = [[(p, base[w][pid]) for p, pid in row if pid in base[w]]
                     for w, row in enumerate(tab)]
    positions = [[p for p, _ in pairs] for pairs in pairs_by_warp]

    def at(w: int, pos: int) -> int:
        return _offset_at(pairs_by_warp[w], positions[w], pos)
    return at


def _offset_at(pairs: list, positions: list, pos: int) -> int:
    """One warp's offset at ``pos`` over its (position, shard 0 position) anchor pairs."""
    lo = bisect_right(positions, pos) - 1
    if lo < 0:
        return 0
    pk, p0 = pairs[lo]
    if lo + 1 < len(pairs):
        qk, q0 = pairs[lo + 1]
        if qk > pk:
            return int(round(p0 + (pos - pk) * (q0 - p0) / (qk - pk))) - pos
    return p0 - pk


def _align_column(col: list, lead: list, at) -> list:
    """Move one clock column into shard 0's frame. ``lead``: a pair aligns both words on its
    pre stamp, so a wait (post - pre) never changes."""
    out = [None] * len(col)
    for w, c in enumerate(col):
        if c is None:
            continue
        ref = lead[w] if (lead is not None and lead[w] is not None) else c
        out[w] = c + at(w, ref)
    return out


def _spans(base_tab: list, tab: list, n_warps: int) -> dict:
    """The residual input: per pair of anchors consecutive in shard 0 and fired in both, one
    ``(span_k, span_0)`` per warp. Alignment fixes the anchors and stretches what lies
    between, so the leftover is how much the launches disagree about each span."""
    out: dict = {}
    for w in range(n_warps):
        b = {pid: p for p, pid in base_tab[w]}
        mine = {pid: p for p, pid in tab[w]}
        common = sorted((p, pid) for pid, p in b.items() if pid in mine)
        for (p0, a), (p1, c) in zip(common, common[1:]):
            s0, sk = p1 - p0, mine[c] - mine[a]
            # A span collapsed in one shard is the loudest disagreement and stays in; only one
            # empty in both is nothing to test.
            if s0 > 0 or sk > 0:
                out.setdefault((a, c), []).append((sk, s0))
    return out


def _tolerance(span: int) -> int:
    """How much a span may differ before it is drift: the floor or the fraction, the larger."""
    return max(DRIFT_TOL_CY, int(DRIFT_TOL_FRAC * span))


# THE COLUMNS: a column is ``(values, fired)``, int64 and a bool mask False where the loops
# hold None. Output is Python ints, plain lists and the loops' dict order, so the document is
# byte-identical. Alignment divides exact integers in the loops; float64 matches that only
# below 2^53, so warps past it use the loops' code.

class _ColumnsFallback(Exception):
    """The column merge cannot answer this input exactly: run the loops."""


_BIG = np.int64(1 << 62)  # sorts after every entry-relative position
_EXACT = 1 << 53  # float64 holds every int below this exactly
_MASK32 = np.int64(0xFFFFFFFF)


class _ArrayColumns:
    """The merge's columns as numpy arrays; refuses (:class:`_ColumnsFallback`) any input the
    loops answer differently: a word index the rows lack, ragged or non-int64 clocks."""

    def __init__(self, shards: list, n_warps: int, anchor_pids: set):
        if n_warps == 0:
            raise _ColumnsFallback("no warps")
        self.shards, self.n, self.anchor_pids = shards, n_warps, anchor_pids
        # column-major: every read is one word of every warp (a row-major column read touched a
        # cache line per warp, 10 ms a column at 16k warps)
        self.mats = [np.asfortranarray(_clock_matrix(s, n_warps)) for s in shards]
        ess = [s.get("entry_slot") for s in shards]
        self.entry = [_word(m, es) if es is not None else None
                      for m, es in zip(self.mats, ess)]
        self.absent = [~(m != 0).any(axis=1) if m.shape[1] else np.ones(n_warps, bool)
                       for m in self.mats]
        # an unknown lifetime bounds nothing: past every entry-relative word
        self.ends = [None if t is None else
                     np.array([_BIG if x is None else x for x in t], np.int64)
                     for t in (_lifetimes(s, n_warps) for s in shards)]
        self.outside = [{} for _ in shards]
        self.anchors = sorted(anchor_pids)
        # Anchor tables as [warps, anchors] position/fired matrices; a lone shard needs none,
        # but the loops read every anchor slot of its table, so its slots are checked too.
        self.tab_pos, self.tab_fired = [], []
        for i, s in enumerate(shards if len(shards) > 1 else ()):
            cols = [self.entry_rel(i, s["slot_of_pid"][pid]) for pid in self.anchors]
            self.tab_pos.append(np.stack([c[0] for c in cols], axis=1) if cols
                                else np.zeros((n_warps, 0), np.int64))
            self.tab_fired.append(np.stack([c[1] for c in cols], axis=1) if cols
                                  else np.zeros((n_warps, 0), bool))
        self.aligners = [None] + [_ColumnAligner(self.tab_pos[0], self.tab_fired[0],
                                                 self.tab_pos[i], self.tab_fired[i])
                                  for i in range(1, len(shards))]
        if len(shards) == 1:
            for pid in self.anchors:
                _word(self.mats[0], shards[0]["slot_of_pid"][pid])

    def entry_zeros(self) -> list:
        return [0 if s.get("entry_slot") is None
                else int((~self.absent[i] & (self.entry[i] == 0)).sum())
                for i, s in enumerate(self.shards)]

    def outside_lifetime(self) -> list:
        return [(int(sum(m.sum() for m in d.values())),
                 int(np.logical_or.reduce(list(d.values())).sum()) if d else 0)
                for d in self.outside]

    def entry_rel(self, i: int, slot: int) -> tuple:
        c = _word(self.mats[i], slot)
        e = self.entry[i]
        if e is None:
            return np.zeros(self.n, np.int64), np.zeros(self.n, bool)
        v, f = (c - e) & _MASK32, (c != 0) & (e != 0)
        if self.ends[i] is not None:
            out = f & (v > self.ends[i])
            if out.any():
                self.outside[i][slot] = out
                f = f & ~out
        return v, f

    def align(self, i: int, col: tuple, lead) -> tuple:
        v, f = col
        if self.aligners[i] is None:
            return v, f  # shard 0 is the reference frame
        ref = np.where(lead[1], lead[0], v) if lead is not None else v
        return v + self.aligners[i].offsets(ref, f), f

    def word(self, i: int, k: int) -> list:
        return _raw_list(_word(self.mats[i], k), self.absent[i])

    def from_shard(self, i: int) -> np.ndarray:
        return np.full(self.n, i, np.int64)

    def recover(self, col: tuple, aligned: tuple, src: np.ndarray, i: int) -> tuple:
        (pv, pf), (av, af) = col, aligned
        take = ~pf & self.absent[0] & af
        if not take.any():
            return col
        src[take] = i
        return np.where(take, av, pv), pf | take

    def pick(self, by_shard: dict, src: np.ndarray):
        v = np.zeros(self.n, np.int64)
        f = np.zeros(self.n, bool)
        for i, (cv, cf) in by_shard.items():
            sel = src == i
            v[sel] = cv[sel]
            f[sel] = cf[sel]
        return (v, f) if f.any() else None

    @staticmethod
    def out(col: tuple) -> list:
        return col_list(col)

    def raw_drift(self, shard_drift: dict) -> dict:
        p0, f0 = self.tab_pos[0], self.tab_fired[0]
        out = {}
        for j, pid in enumerate(self.anchors):
            deltas, pos = [], []
            for i in range(1, len(self.shards)):
                both = f0[:, j] & self.tab_fired[i][:, j]
                a = p0[both, j]
                d_here = np.abs(a - self.tab_pos[i][both, j])
                deltas.append(d_here)
                pos.append(a)
                if d_here.size:
                    drift = shard_drift[self.shards[i]["shard"]]
                    drift["raw_cycles"] = max(drift["raw_cycles"],
                                              int(np.sort(d_here)[d_here.size // 2]))
            dl = np.sort(np.concatenate(deltas))
            if dl.size:
                pl = np.sort(np.concatenate(pos))
                out[pid] = {"med": int(dl[dl.size // 2]), "max": int(dl[-1]),
                            "n": int(dl.size), "pos_med": int(pl[pl.size // 2])}
        return out

    def span_medians(self, i: int) -> dict:
        return _span_medians(self.tab_pos[0], self.tab_fired[0], self.tab_pos[i],
                             self.tab_fired[i], self.anchors)


def _clock_matrix(s: dict, n_warps: int) -> np.ndarray:
    """One shard's clock words as an int64 [warps, words] matrix (the runner's own, or built
    from the rows); anything it cannot hold exactly raises :class:`_ColumnsFallback`."""
    m = s.get("clock_matrix")
    if m is not None:
        if (not isinstance(m, np.ndarray) or m.ndim != 2
                or m.shape[0] != n_warps or m.dtype != np.int64):
            raise _ColumnsFallback("clock_matrix shape")
        return m
    rows = [w["clocks"] for w in s["warps"]]
    width = len(rows[0]) if rows else 0
    if any(len(r) != width for r in rows):
        raise _ColumnsFallback("ragged clocks")
    try:
        m = np.array(rows, dtype=None)
    except (OverflowError, ValueError, TypeError) as exc:
        raise _ColumnsFallback(str(exc)) from exc
    if m.size == 0:
        return np.zeros((n_warps, width), np.int64)
    if m.dtype != np.int64:
        raise _ColumnsFallback(f"clock words are {m.dtype}")
    return m.reshape(n_warps, width)


def _word(m: np.ndarray, k: int) -> np.ndarray:
    """Column ``k``; an index the rows lack is left to the loops' IndexError."""
    if not isinstance(k, int) or not -m.shape[1] <= k < m.shape[1]:
        raise _ColumnsFallback(f"word {k!r} out of range")
    return m[:, k]


def col_list(col) -> list:
    """``(values, fired)`` -> the loops' list (Python ints, None where unfired)."""
    v, f = col
    if f.all():
        return v.tolist()
    out = v.astype(object)
    out[~f] = None
    return out.tolist()


def _raw_list(v: np.ndarray, absent: np.ndarray) -> list:
    """A count word: raw, None where the shard has no record of the warp."""
    return col_list((v, ~absent))


class _ColumnAligner:
    """:func:`_aligner` over whole columns: ``offsets(ref)`` is at(w, ref[w]) for every warp."""

    def __init__(self, base_pos, base_fired, pos, fired):
        n, a = pos.shape
        common = base_fired & fired
        key = np.where(common, pos, _BIG)
        # A stable sort on position keeps the loops' pid tie-break.
        order = np.argsort(key, axis=1, kind="stable")
        self.pos = np.take_along_axis(key, order, axis=1)
        self.base = np.take_along_axis(np.where(common, base_pos, 0), order,
                                       axis=1)
        self.nc = common.sum(axis=1)
        self.n, self.a = n, a

    def _scalar_at(self, w: int, x: int) -> int:
        k = int(self.nc[w])
        pairs = [(int(p), int(b)) for p, b in zip(self.pos[w, :k], self.base[w, :k])]
        return _offset_at(pairs, [p for p, _ in pairs], x)

    def offsets(self, ref: np.ndarray, want: np.ndarray) -> np.ndarray:
        """int64 offsets for the warps in ``want`` (0 elsewhere)."""
        n, a = self.n, self.a
        off = np.zeros(n, np.int64)
        if a == 0 or not want.any():
            return off
        lo = (self.pos <= ref[:, None]).sum(axis=1) - 1
        has = want & (lo >= 0)
        if not has.any():
            return off
        rows = np.arange(n)
        li = np.clip(lo, 0, a - 1)
        pk = self.pos[rows, li]
        p0 = self.base[rows, li]
        qi = np.clip(lo + 1, 0, a - 1)
        qk = self.pos[rows, qi]
        q0 = self.base[rows, qi]
        interp = has & ((lo + 1) < self.nc) & (qk > pk)
        flat = has & ~interp
        off[flat] = (p0 - pk)[flat]
        if interp.any():
            dx = ref - pk
            dy = q0 - p0
            den = qk - pk
            # Exact only while every operand and the product fit float64.
            small = (interp & (np.abs(dx) < (1 << 26)) & (np.abs(dy) < (1 << 26))
                     & (np.abs(p0) < _EXACT) & (den < _EXACT))
            if small.any():
                num = dx[small] * dy[small]
                x = p0[small].astype(np.float64) + num / den[small]
                off[small] = np.rint(x).astype(np.int64) - ref[small]
            for w in np.nonzero(interp & ~small)[0].tolist():
                off[w] = self._scalar_at(w, int(ref[w]))
        return off


def _span_medians(p0, f0, pk, fk, anchors) -> dict:
    """:func:`_spans` reduced as the merge reads it: {(a, c): (median |span_k - span_0|, median
    span_0)} over the warps."""
    n, a = p0.shape
    if a < 2:
        return {}
    common = f0 & fk
    key0 = np.where(common, p0, _BIG)
    order = np.argsort(key0, axis=1, kind="stable")
    b = np.take_along_axis(key0, order, axis=1)
    m = np.take_along_axis(np.where(common, pk, 0), order, axis=1)
    nc = common.sum(axis=1)
    valid = (np.arange(1, a)[None, :] < nc[:, None])
    s0 = b[:, 1:] - b[:, :-1]
    sk = m[:, 1:] - m[:, :-1]
    keep = valid & ((s0 > 0) | (sk > 0))
    if not keep.any():
        return {}
    ai = order[:, :-1][keep]
    ci = order[:, 1:][keep]
    s0k = s0[keep]
    dk = np.abs(sk[keep] - s0k)
    g = ai * a + ci
    out = {}
    o1 = np.lexsort((dk, g))
    o2 = np.lexsort((s0k, g))
    gs = g[o1]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ends = np.r_[starts[1:], gs.size]
    d_sorted = dk[o1]
    s_sorted = s0k[o2]
    for st, en in zip(starts.tolist(), ends.tolist()):
        gv = int(gs[st])
        mid = st + (en - st) // 2
        out[(anchors[gv // a], anchors[gv % a])] = (int(d_sorted[mid]),
                                                   int(s_sorted[mid]))
    return out
