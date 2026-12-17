"""Reschedule that preserves NVIDIA's control words where provably safe."""

from __future__ import annotations

import types
from typing import Optional

import ldgsts_fill
import tryalloc_drain
import yield_predict
from analyze_deps import decode_ctrl
from . import surface as _surface
from . import suspended as _suspended
from .padding import _pad_path, _pad_range, _repair_barriers
from .posture import _with_posture
from .results import PreserveResult
from .words import (READB_SHIFT, REUSE_MASK, STALL_MASK, STALL_SHIFT, WATDB_SHIFT, WRTDB_SHIFT,
                    YIELD_SHIFT, pack_word, _refuse_reference_free, _refuse_variant,
                    InvalidScoreboard, check_barrier_indices, illegal_yield)


def _illegal_encoding(texts, stalls, ylds, addrs=None,
                      trusted_unresolved_bra=None) -> bool:
    """``fill_ctrl.assert_legal_encoding`` as a boolean (lazy: fill_ctrl imports sass_sched)."""
    import fill_ctrl as _fc
    try:
        _fc.assert_legal_encoding(texts, stalls, ylds, addrs=addrs,
                                  trusted_unresolved_bra=trusted_unresolved_bra)
        return False
    except AssertionError:
        return True


class Preserve:
    """Scheduler mixin: reorders that keep NVIDIA's words."""

    @staticmethod
    def fence_crossing(texts: list, new_order: list, addrs=None, his=None):
        """None when ``new_order`` moves no row across a fence or branch landing,
        else ``(fence, row, why)``; ValueError on a non-permutation. No gate sees
        a fence's effect, so a crossing refuses. ``his`` lets a waiting NOP count."""
        from . import fast as _fast
        return _fast.fence_crossing(texts, new_order, addrs, his=his)

    @_with_posture
    def preserve_reschedule(self, texts: list, his: list, new_order: list,
                            addrs: Optional[list] = None,
                            inherit_indices: bool = True,
                            clear_reuse: bool = True,
                            max_window_frac: float = 0.75) -> "PreserveResult":
        """See ``_preserve_reschedule_impl``; a changed field refuses on a suspended arch."""
        if getattr(self, "_rs_enabled", False):    # a host that is no Scheduler has no _refuse_if_rs
            self._refuse_if_rs("preserve_reschedule")
        _refuse_variant(self, "preserve_reschedule")
        res = self._preserve_reschedule_impl(
            texts, his, new_order, addrs=addrs,
            inherit_indices=inherit_indices, clear_reuse=clear_reuse,
            max_window_frac=max_window_frac)
        if res.ok and res.words is not None:
            _suspended.refuse_if_changed(self._edit_refusal(), his,
                                         res.words, "preserve_reschedule")
        return res

    @_with_posture
    def _preserve_reschedule_impl(self, texts: list, his: list, new_order: list,
                                  addrs: Optional[list] = None,
                                  inherit_indices: bool = True,
                                  clear_reuse: bool = True,
                                  max_window_frac: float = 0.75) -> "PreserveResult":
        """Reschedule keeping NVIDIA's words wherever the reorder provably cannot
        invalidate them (regenerating costs +1.2-16%). ``new_order[p]`` is the
        original row at position p.

        Identity rides the input words once they verify against these texts.
        Otherwise rows outside the smallest window holding every moved row ride
        verbatim, the window is regenerated, and the seams are reconciled only
        by add-only waits and raise-only stalls (``inherit_indices`` seeds the
        original barrier indices; ``clear_reuse`` strips reuse from lo-1). The
        result passes the from-scratch battery or refuses (``ok=False``).
        Keeping a moved row's own words is not a tier: it verified yet diverged
        on silicon.
        """
        _refuse_reference_free(self, "preserve_reschedule")
        n = len(texts)
        if len(his) != n or len(new_order) != n:
            raise ValueError("texts/his/new_order length mismatch")
        try:
            check_barrier_indices(his)
        except InvalidScoreboard as exc:
            return PreserveResult(ok=False, tier=None, words=None, reason=str(exc))
        if addrs is None:
            addrs = [16 * i for i in range(n)]
        if sorted(new_order) != list(range(n)):
            return PreserveResult(
                ok=False, tier=None, words=None,
                reason="new_order is not a permutation of range(%d)" % n)

        # a fence changes state no operand names, so no gate below sees the crossing
        cross = self.fence_crossing(texts, new_order, addrs, his=his)
        if cross is not None:
            from . import fast as _fast
            return PreserveResult(
                ok=False, tier=None, words=None,
                reason=_fast.crossing_reason(texts, cross))

        moved = [p for p in range(n) if new_order[p] != p]

        if not moved:
            words = list(his)
            st = [(h >> STALL_SHIFT) & STALL_MASK for h in words]
            yl = [(h >> YIELD_SHIFT) & 1 for h in words]
            # identity rows come from validated input, so label-target BRAs are attested
            if _illegal_encoding(texts, st, yl, addrs,
                                 trusted_unresolved_bra=True):
                return PreserveResult(
                    ok=False, tier=None, words=None,
                    reason="input words carry an illegal encoding")
            # identity proves nothing moved, not that ``his`` matches ``texts``
            ictl = [decode_ctrl(h) for h in words]
            iw = [c[2] for c in ictl]
            ir = [c[3] for c in ictl]
            iwt = [c[4] for c in ictl]
            bh = self._bhaz_scan(texts, st, yl, iw, ir, iwt, addrs=addrs)
            # a TRY_ALLOC drain window the input holds as it was is the input's own word, which
            # vouch reads as fill_partial does
            fh = self.verify(texts, words, st, yl, addrs,
                             wrtdb=iw, readb=ir, watdb=iwt,
                             reference=(list(texts), list(his), list(addrs)))
            if bh or fh:
                return PreserveResult(
                    ok=False, tier=None, words=None,
                    reason="the input control words do not verify against "
                           "these texts, so they cannot be ridden verbatim "
                           "(%r)" % ((bh[:1] or fh[:1]),))
            return PreserveResult(
                ok=True, tier="identity", words=words, window=None,
                cycle_delta=0, texts=list(texts), new_order=list(new_order))

        lo, hi = min(moved), max(moved)
        # a non-local reorder preserves almost nothing; let the caller regenerate
        if (hi - lo + 1) > max_window_frac * n:
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="window [%d,%d] spans %.0f%% (> %.0f%%) of the kernel — "
                       "not window-local" % (
                           lo, hi, 100.0 * (hi - lo + 1) / n,
                           100.0 * max_window_frac))

        # no gate models the reuse cache, so soundness rests on the strip
        if not clear_reuse:
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="clear_reuse=False is unsound for the window tier: the "
                       "regen disturbs the reuse latches over [lo-1, n) and no "
                       "gate models the reuse cache, so the stale bits could "
                       "feed an instruction the wrong operand")

        perm_texts = [texts[new_order[p]] for p in range(n)]
        nv_words = [his[new_order[p]] for p in range(n)]
        in_w = lambda p: lo <= p <= hi

        prefer = None
        if inherit_indices:
            prefer = {}
            for p in range(n):
                w = (nv_words[p] >> WRTDB_SHIFT) & 7
                r = (nv_words[p] >> READB_SHIFT) & 7
                if w != 7:
                    prefer[(p, "w")] = w
                if r != 7:
                    prefer[(p, "r")] = r

        try:
            # the original program keeps its barriers no checked dependency explains
            # (wait_keep), read in ptxas's own order with each position's original row
            ks = self.schedule_kernel(perm_texts, nv_words, addrs=addrs,
                                      want_yield=True, want_barriers=True,
                                      prefer=prefer,
                                      ptxas=(list(texts), list(his), list(addrs),
                                             list(new_order)))
        except RuntimeError as e:
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="window regen unschedulable: %s" % e)
        if ks.wrtdb is None or ks.barrier_hazards:
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="window regen did not produce a clean barrier plan")
        if ks.infeasibilities:
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="window regen cannot keep the original's barriers: %s"
                       % "; ".join(str(x) for x in ks.infeasibilities[:2]))

        stalls, ylds = [], []
        plan = types.SimpleNamespace(wrtdb=[], readb=[], watdb=[])
        for p in range(n):
            if in_w(p):
                stalls.append(ks.stalls[p])
                ylds.append(ks.yields[p])
                plan.wrtdb.append(ks.wrtdb[p])
                plan.readb.append(ks.readb[p])
                plan.watdb.append(ks.watdb[p])
            else:
                h = nv_words[p]
                stalls.append((h >> STALL_SHIFT) & STALL_MASK)
                ylds.append((h >> YIELD_SHIFT) & 1)
                if illegal_yield(stalls[p], ylds[p]):
                    return PreserveResult(
                        ok=False, tier=None, words=None, window=(lo, hi),
                        reason=f"illegal control word at instruction {p} (yield=1, stall={stalls[p]})")
                plan.wrtdb.append((h >> WRTDB_SHIFT) & 7)
                plan.readb.append((h >> READB_SHIFT) & 7)
                plan.watdb.append((h >> WATDB_SHIFT) & 0x3F)

        def _pack(base, i):
            return pack_word(base, stalls[i], ylds[i], plan.wrtdb[i],
                              plan.readb[i], plan.watdb[i])

        def _bhaz():
            return self._bhaz_scan(perm_texts, stalls, ylds, plan.wrtdb,
                                   plan.readb, plan.watdb, addrs=addrs)

        # the pre-reorder kernel: the drain windows it holds, unmoved, are vouched for
        original = (list(texts), list(his), list(addrs))

        def _fhaz():
            his2 = [_pack(nv_words[i], i) for i in range(n)]
            return self.verify(perm_texts, his2, stalls, ylds, addrs,
                               wrtdb=plan.wrtdb, readb=plan.readb,
                               watdb=plan.watdb, reference=original)

        def _drain_short():
            his2 = [_pack(nv_words[i], i) for i in range(n)]
            drains = _surface.hazard_surface(self, perm_texts, his2, addrs,
                                             families=(_surface.DRAIN,), stalls=stalls,
                                             ylds=ylds, wrtdb=plan.wrtdb)
            return [r for r, _x in self._drain_unvouched(
                perm_texts, his2, addrs, stalls, ylds, plan.wrtdb, plan.readb, plan.watdb,
                drains.metas, drains.fsig, original, drains, kept=[])]

        a2i = {ad: i for i, ad in enumerate(addrs)}
        n_hoist = n_pad = 0
        # bounded seam repair: add-only waits and raise-only stalls, else refuse
        for _ in range(8):
            changed = False
            bhaz = _bhaz()
            if bhaz:
                bw, bs = list(plan.watdb), list(stalls)
                if _repair_barriers(bhaz, plan, stalls, ylds):
                    changed = True
                    n_hoist += sum(plan.watdb[i] != bw[i] for i in range(n))
                    n_pad += sum(stalls[i] != bs[i] for i in range(n))
                else:
                    return PreserveResult(
                        ok=False, tier=None, words=None, window=(lo, hi),
                        reason="unrepairable barrier hazard at the seam: %r"
                               % (bhaz[:2],))
            drain = False
            for hz in _fhaz():
                ci = a2i.get(hz.addr)
                if ci is None or hz.kind == ldgsts_fill.LDGSTS_FILL:
                    continue  # a missing filler: no stall fixes it
                if hz.kind == tryalloc_drain.ALLOC_DRAIN:
                    drain = True    # its window may run through a branch: padded on its path
                    continue
                deficit = hz.floor - hz.spacing
                if deficit > 0 and _pad_range(
                        stalls, ylds, 0, ci, sum(stalls[:ci]) + deficit):
                    changed = True
                    n_pad += 1
            if drain:
                before = (list(stalls), list(ylds))
                for rec in _drain_short():
                    _pad_path(stalls, ylds, rec.path, rec.floor)
                if (list(stalls), list(ylds)) != before:
                    changed = True
                    n_pad += 1
            if not changed:
                break
        # final independent gate: never ship on round-cap exhaustion
        fh = _fhaz()
        if _bhaz() or fh:
            fill = [h for h in fh if h.kind == ldgsts_fill.LDGSTS_FILL]
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason=("the reorder lets a shared store reach an LDGSTS "
                        "with no @!PT LDS RZ, [RZ] between them (%s at %#x)"
                        % (fill[0].producer, fill[0].addr)) if fill else
                "residual hazards after bounded seam repair")
        # encoding legality of the whole program; only ridden rows attest label BRAs
        ridden = [p < lo or p > hi for p in range(n)]
        if _illegal_encoding(perm_texts, stalls, ylds, addrs,
                             trusted_unresolved_bra=ridden):
            return PreserveResult(
                ok=False, tier=None, words=None, window=(lo, hi),
                reason="illegal control word survived the seam repair")





        words = []
        for p in range(n):
            h = _pack(nv_words[p], p)
            if clear_reuse and p >= lo - 1 and \
                    yield_predict.lroot(perm_texts[p]) != "DEPBAR":
                # DEPBAR's bits 58-61 are its scoreboard immediate, not a latch
                h &= ~REUSE_MASK
            words.append(h)

        cyc_in = sum((nv_words[p] >> STALL_SHIFT) & STALL_MASK for p in range(n))
        # a pure reuse strip is expected, not a seam disturbance
        residual = sum(1 for p in range(n)
                       if not in_w(p)
                       and (words[p] & ~REUSE_MASK) != (nv_words[p] & ~REUSE_MASK))
        return PreserveResult(
            ok=True, tier="window", words=words, window=(lo, hi),
            cycle_delta=sum(stalls) - cyc_in, n_hoist=n_hoist, n_pad=n_pad,
            residual_changed=residual, texts=perm_texts,
            new_order=list(new_order))
