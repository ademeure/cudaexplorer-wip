"""Gates 4-6 of kbox climb: correctness, poison and determinism, checked in one batch."""
from __future__ import annotations

import hashlib
import time

from rsi_core import digest as _dg

from kernelbox import remote_run as rr
from kernelbox.climb import refcheck as rc
from kernelbox.climb import variants as va
from kernelbox.climb.common import (EXIT_REFUSED, MAX_ITEMS, Cand, Case, ClimbError, _cmp,
                                    _inline, _key, _loose)
from kernelbox.climb.task import launch_of

# Outputs up to this size return inline with the check launch while one call's readback lasts, so
# the check stays one call; the rest are fetched only when their bytes match no verified output.
INLINE_OUT_MAX = 4 << 20


def _seed_pre_ok(seed: dict, pre: str, entry: dict) -> bool:
    """Did the worker seed the bytes the host expanded? A sha256 echo is checked against
    ``pre``, any other digest against the recipe's fill_digest."""
    if seed.get("source") != "pattern":
        return True
    said = _dg.echo_digest(seed)
    if said is None:
        return False
    if _dg.sha256_hex(said) is not None:
        return _dg.sha256_hex(said) == pre
    try:
        sent = _dg.row_digest(entry)
    except ValueError:
        return False
    return sent is not None and said == sent


class Checks:
    """Climber's gates 4-6; the boundary and reference helpers live on Climber."""

    @staticmethod
    def _where(task, shape, vi, reveal: bool, fresh: bool = False) -> str:
        if vi == 0:
            return (f"shape {shape.name}, a fresh draw of the args' distributions" if fresh
                    else f"shape {shape.name}, args as written")
        n = len(task.check.input_variants)
        name = f" ({task.check.input_variants[vi - 1]})" if reveal else ""
        if fresh:
            return f"shape {shape.name}, a fresh draw of hidden input {vi}/{n}{name}"
        return f"shape {shape.name}, hidden input {vi}/{n}{name}"

    def _storeless_refusal(self, task) -> None:
        """Refuse, before any GPU work, what a server that keeps no store (kbox mcp --storeless)
        cannot check: deterministic = false judges an output on its checked launch's own bytes,
        which then come back with that launch, so they must fit one call's readback."""
        cut = rr.readback_budget_bytes()
        for s in task.shapes if self._storeless() else ():
            loose = [s.args[o] for o in task.check.outputs if _loose(task, s, o)]
            nb = sum(a.nbytes for a in loose)
            if nb > cut:
                raise ClimbError(
                    f"shape {s.name}: this boundary keeps no store (kbox mcp --storeless), and "
                    f"deterministic = false judges {', '.join(a.name for a in loose)} "
                    f"({nb / 2**20:.1f} MiB) on the checked launch's own bytes, more than one "
                    f"call brings back ({cut / 2**20:g} MiB, KBOX_READBACK_TOTAL_BYTES): use a "
                    "boundary with a store", exit_code=EXIT_REFUSED)

    def check(self, task, cand: Cand, refs: dict, secret: str, verified: dict, *,
              init: bool = False, reveal: bool = False, fresh: tuple = (None, {}),
              new_refs: bool = False) -> dict:
        """Gates 4-6: ``{gates, out_sha, fallback, worst_rel, identical}``, gates in order."""
        t0 = time.monotonic()
        nvar = 1 + len(task.check.input_variants)
        fsecret, fresh_refs = fresh
        cases = []
        for shape in task.shapes:
            int_out = any(shape.args[o].elem not in rc.FLOAT_ELEMS for o in task.check.outputs)
            ln = launch_of(shape, cand.launch, task.num_sms)
            for vi in shape.variants(task.check):
                cases.append(Case("P1", shape, vi, (shape.name, vi),
                                  self._plan(task, shape, vi, secret, poison=va.POISON_1),
                                  ln, refs[(shape.name, vi)], self._where(task, shape, vi, reveal)))
            if shape.name in fresh_refs:
                vi, ref = fresh_refs[shape.name]
                where = self._where(task, shape, vi, reveal, fresh=True)
                cases.append(Case("FR", shape, vi, (shape.name, "fresh"),
                                  self._plan(task, shape, vi, fsecret,
                                             poison=va.POISON_1, reseed=True),
                                  ln, ref, where))
                if int_out:
                    cases.append(Case("P2", shape, vi, (shape.name, "fresh"),
                                      self._plan(task, shape, vi, fsecret,
                                                 poison=va.POISON_2, reseed=True),
                                      ln, ref, where))
            # An integer output has no poison it could not also hold, so every input gets the
            # second fill; a float output only input 0.
            for vi in (shape.variants(task.check) if int_out else [0]):
                cases.append(Case("P2", shape, vi, (shape.name, vi),
                                  self._plan(task, shape, vi, secret, poison=va.POISON_2),
                                  ln, refs[(shape.name, vi)], self._where(task, shape, vi, reveal)))
        for c in cases:
            for i, raw in c.plan.built.items():
                want = (c.ref.get("inputs") or {}).get(i, {}).get("post")
                if want is not None and hashlib.sha256(raw).hexdigest() != want:
                    raise ClimbError(
                        f"{c.where}: the builder {task.check.spec(c.plan.name)['build']}() "
                        f"made other bytes for {c.shape.args[i].name} than it made for the "
                        "reference, from the same seed: it must draw from its rng only",
                        exit_code=EXIT_REFUSED)
        items, metas = [], []
        storeless, cut = self._storeless(), rr.readback_budget_bytes()
        room, n = cut, 0        # the call this launch joins, as Climber._batch packs it: room, launches
        for c in cases:
            judged = [o for o in task.check.outputs if c.tag != "P2" or _p2_judged(task, c.shape, o)]
            # A storeless server's loose outputs come back with their own launch, whatever their
            # size (_storeless_refusal saw each shape's fit one call), and start the next call when
            # this one cannot hold them; the others ride along while the call has room, so the
            # check stays one call when it fits, and are judged by sha256 otherwise.
            inline = [o for o in judged if storeless and _loose(task, c.shape, o)]
            nb = sum(c.shape.args[o].nbytes for o in inline)
            if n == MAX_ITEMS or nb > room:
                room, n = cut, 0
            room, n, volume = room - nb, n + 1, []
            for o in (o for o in judged if o not in inline):
                nb = c.shape.args[o].nbytes
                if nb <= min(INLINE_OUT_MAX, room):
                    inline.append(o)
                    room -= nb
                elif _p2_judged(task, c.shape, o) and not storeless:
                    # a rerun may write other bytes: judge this launch's own (on a storeless
                    # server a range compare is fetched in slices, as any other output)
                    volume.append(o)
            it, meta = self._item(task, c.shape, cand, c.plan, c.ln, inline=inline,
                                  volume=volume,
                                  repeat=2 if (c.tag != "P2" and task.check.deterministic)
                                  else None)
            items.append(it), metas.append(meta)
        n_in = sum(1 for c in cases if c.tag != "P2")
        self.echo(f"kbox climb: checking #{cand.id} on {n_in} shape x input pairs "
                  f"({len(items)} launches)")
        results = self._batch("check", items)

        bad = {"correctness": [], "poison": [], "determinism": []}
        out_sha, p2_sha, compares, in_post = {}, {}, {}, {}
        need = {}                    # case index -> {"out": [arg], "in": [arg], "xin": [arg]}
        fallback = set()             # (shape, vi) whose inputs the host could not reproduce
        for idx, (c, it, meta, r) in enumerate(zip(cases, items, metas, results)):
            shape, where = c.shape, c.where
            if not rr.ran(r):
                bad["correctness"].append(f"{where}: the launch failed: "
                                          f"{rr.item_error(r, it, r.get('_env') or {})}")
                continue
            self._read(r, it, meta, cand, task)
            bidx = shape.buf_index()
            xformed = {x.arg for x in c.plan.xforms}
            for k, m in enumerate(meta):
                if m.get("built_of") is not None:
                    a = shape.args[next(j for j, b in bidx.items() if b == m["built_of"])]
                    if r["outputs"][k]["sha256"] != hashlib.sha256(
                            c.plan.built[a.index]).hexdigest():
                        bad["correctness"].append(
                            f"{where}: inout {a.name}: the worker did not hold the bytes "
                            "the host built and shipped (their twin hashes otherwise)")
            for a in shape.args:
                if a.kind != "buffer" or a.role in ("output", "scratch"):
                    continue
                if c.tag == "P1" or c.tag == "FR":
                    in_post[c.key + (a.index,)] = r["outputs"][bidx[a.index]]["sha256"]
                if c.tag == "P2" and c.key in fallback:
                    # The reference reads the P1 launch's own inputs, proven untouched.
                    if a.role == "input" and r["outputs"][bidx[a.index]]["sha256"] \
                            != in_post.get(c.key + (a.index,)):
                        bad["correctness"].append(f"{where}: the kernel wrote into input "
                                                  f"{a.name}")
                    continue
                want = c.ref["inputs"][a.index]
                seed = r["seeds"][bidx[a.index]]
                got_post = r["outputs"][bidx[a.index]]["sha256"]
                pre_ok = _seed_pre_ok(seed, want["pre"], c.plan.args_spec[a.index])
                post_ok = a.role == "inout" or got_post == want["post"]
                if pre_ok and post_ok:
                    continue
                if (((init or new_refs) and c.tag == "P1") or c.tag == "FR") \
                        and (not pre_ok or a.index in xformed):
                    # The host's seed or transform arithmetic differs from the worker's on a new
                    # reference (init's, or this try's fresh input): read the worker's bytes.
                    fallback.add(c.key)
                    w = need.setdefault(idx, {"out": [], "in": [], "xin": []})
                    w["xin" if a.index in xformed else "in"].append(a.index)
                elif not pre_ok:
                    raise ClimbError(f"{where}: the worker seeded {a.name} with other bytes "
                                     f"than the host expands ({str(_dg.echo_digest(seed))[:19]} "
                                     f"vs {want['pre'][:12]}): its generator changed since init")
                elif a.index in c.plan.built:
                    bad["correctness"].append(
                        f"{where}: input {a.name}: its bytes after the launch are not the "
                        "bytes the host built and shipped (the kernel wrote into it, or the "
                        "worker did not apply them)")
                else:
                    bad["correctness"].append(
                        f"{where}: the kernel wrote into input {a.name} (its bytes after "
                        f"the launch are not the bytes it was given)")
            for o in task.check.outputs:
                e = r["outputs"][bidx[o]]
                if c.tag == "P2" and not _p2_judged(task, shape, o):
                    p2_sha[c.key + (o,)] = (e["sha256"], c.where)
                    continue
                # A loose output is compared with the reference on the P2 fill too.
                if c.tag != "P2":
                    out_sha[c.key + (o,)] = e["sha256"]
                ck = (idx, o)
                if c.key in fallback:
                    need.setdefault(idx, {"out": [], "in": [], "xin": []})["out"].append(o)
                elif c.tag in ("P1", "P2") and c.ref.get("n_alts", 1) == 1 \
                        and e["sha256"] in verified.get(_key(shape.name, c.vi, o), ()):
                    compares[ck] = {"ok": True, "identical": True}
                elif e["sha256"] == (c.ref.get("exact") or {}).get(o):
                    compares[ck] = {"ok": True, "identical": True, "exact": True}
                elif (e.get("encoding") in ("zlib+b64", "b64") and e.get("data") is not None) \
                        or (e.get("encoding") == "volume" and e.get("file")):
                    compares[ck] = self._compare(task, c, o, self._bytes(e))
                else:
                    need.setdefault(idx, {"out": [], "in": [], "xin": []})["out"].append(o)
            rep = r.get("repeat")
            if c.tag != "P2" and task.check.deterministic and isinstance(rep, dict) \
                    and rep.get("stable") is False:
                names = [a.name for a in shape.args if a.kind == "buffer"
                         and (rep.get("unstable_runs") or {}).get(str(bidx[a.index]))]
                bad["determinism"].append(f"{where}: {', '.join(names) or 'outputs'} "
                                          "differ between two launches from the same inputs")
        if need:
            self._fetch_and_compare(task, cand, cases, items, results, need, fallback,
                                    compares, bad)
        _one_alternative(cases, compares, bad)
        for (ci, o), cmp_ in sorted(compares.items()):
            if not cmp_["ok"]:
                c = cases[ci]
                a = c.shape.args[o]
                if cmp_.get("why"):
                    bad["poison" if c.tag == "P2" else "correctness"].append(
                        f"{c.where}: {a.name} ({cmp_['kind']}): {cmp_['why']}"
                        + (" (the 0x7F7F7F7F fill)" if c.tag == "P2" else ""))
                    continue
                msg = (f"{c.where}: {a.name}: {cmp_['bad']} of {cmp_['n']} elements outside "
                       f"atol {cmp_['atol']:g} + rtol {cmp_['rtol']:g}"
                       + (f" in [{cmp_['range'][0]}, {cmp_['range'][1]})"
                          if cmp_.get("range") else "")
                       + (" (the 0x7F7F7F7F fill)" if c.tag == "P2" else ""))
                if cmp_.get("poisoned"):
                    msg += f", {cmp_['poisoned']} never written (still the poison)"
                if cmp_.get("nonfinite"):
                    msg += (f", {cmp_['nonfinite']} a NaN or an infinity where the other "
                            "side is not (max_bad_frac excuses none)")
                fb = cmp_.get("first_bad")
                if fb:
                    msg += f"; first at [{fb['index']}]: got {fb['got']:.7g}, want {fb['want']:.7g}"
                bad["poison" if c.tag == "P2" else "correctness"].append(msg)
        for ck, (p2, where) in p2_sha.items():
            p1 = out_sha.get(ck)
            if p1 and p2 != p1:
                bad["poison"].append(
                    f"{where}: {task.shape(ck[0]).args[ck[2]].name} depends on what the "
                    "buffer held before the launch (NaN vs 0x7F7F7F7F fill): elements "
                    "are left unwritten or read before they are written")
        idn = sum(1 for x in compares.values() if x.get("identical"))
        exact = sum(1 for x in compares.values() if x.get("exact"))
        worst = max((x.get("max_rel", 0.0) for x in compares.values()), default=0.0)
        gates = []
        for g in ("correctness", "poison", "determinism"):
            lines = bad[g]
            if lines:
                more = f" (+{len(lines) - 3} more)" if len(lines) > 3 else ""
                gates.append({"gate": g, "ok": False, "detail": "; ".join(lines[:3]) + more})
            elif g == "correctness":
                gates.append({"gate": g, "ok": True, "detail":
                              f"{n_in} shape x input pairs ({nvar - 1} hidden inputs"
                              + (f", {len(fresh_refs)} fresh" if fresh_refs else "") + "): "
                              f"{idn - exact} outputs byte-identical to a verified run, "
                              f"{exact} to the rounded reference, "
                              f"{len(compares) - idn} compared element by element "
                              f"(worst rel err {worst:.2g})"})
            elif g == "poison":
                gates.append({"gate": g, "ok": True, "detail":
                              "every output element written (NaN and 0x7F7F7F7F fills agree"
                              + (", each checked against the reference" if any(
                                  _p2_judged(task, s, o) for s in task.shapes
                                  for o in task.check.outputs) else "") + ")"})
            else:
                gates.append({"gate": g, "ok": True, "detail":
                              "each launch wrote the same bytes twice" if task.check.deterministic
                              else "not required by the task"})
        wall = time.monotonic() - t0
        for gte in gates:
            gte["wall_s"] = round(wall, 2)
        return {"gates": gates, "out_sha": {k: v for k, v in out_sha.items() if k[1] != "fresh"},
                "fallback": sorted(fallback), "worst_rel": worst, "identical": idn}

    def _compare(self, task, c: Case, o: int, raw: bytes) -> dict:
        shape = c.shape
        k = task.check.outputs.index(o)
        vname = va.variant_names(task.check)[c.vi]
        atol, rtol, frac = task.check.tol(k, vname)
        poison = _poison(c)
        spec = _cmp(shape, o)
        kw = {}
        if spec.get("kind") == "topk_gather":
            kw = {"values_want": self._ref_out(c.ref, spec["values"]),
                  "gather": (self._gather_input(c, spec["input"]),
                             shape.args[spec["input"]].elem)}
        self._ref_out(c.ref, o)
        wants = [c.ref["out"]] + list(c.ref.get("alts") or [])
        r, ok = None, []
        for j, want in enumerate(wants):
            if spec.get("kind") == "topk_gather":
                kw["values_want"] = want[spec["values"]]
            try:
                rj = rc.judge(raw, shape.args[o].elem, want[o], spec,
                              atol=atol, rtol=rtol, poison=poison,
                              allclose=lambda b, e, w: rc.compare(
                                  b, e, w, atol=atol, rtol=rtol, max_bad_frac=frac,
                                  poison=poison), **kw)
            except ValueError as e:
                raise ClimbError(f"{c.where}: {shape.args[o].name}: {e}") from None
            if rj["ok"]:
                ok.append(j)
            if r is None or (rj["ok"] and not r["ok"]):
                r = rj
        r.update(atol=atol, rtol=rtol)
        if len(wants) > 1:
            # any_of: the alternatives this output matches; _one_alternative needs a common one.
            r["alts_ok"] = ok
        return r

    def _gather_input(self, c: Case, i: int) -> bytes:
        """Input ``i`` for a topk_gather compare: the reference's copy, else the host's, which
        must hash as the reference's input did."""
        if "out" not in c.ref:
            self._ref_out(c.ref, c.shape.compare and next(
                o for o, x in c.shape.compare.items() if x.get("input") == i))
        b = (c.ref.get("gather") or {}).get(i)
        if b is None:
            _pre, b = va.host_inputs(c.plan, [a.index for a in c.shape.args
                                               if a.index != i])[i]
            c.ref.setdefault("gather", {})[i] = b
        want = (c.ref.get("inputs") or {}).get(i, {}).get("post")
        if hashlib.sha256(b).hexdigest() != want:
            raise ClimbError(f"{c.where}: the host cannot reproduce input "
                             f"{c.shape.args[i].name}, which a topk_gather compare reads "
                             "(its reference read the worker's copy): start a new workdir",
                             exit_code=EXIT_REFUSED)
        return b

    def _fetch_and_compare(self, task, cand, cases, items, results, need, fallback,
                           compares, bad) -> None:
        """One more launch for the bytes still needed, without the repeat. A transformed input the
        host could not reproduce is read from a launch of the transform steps alone, so the
        kernel cannot have touched it. A server that keeps no store (kbox mcp --storeless) has no
        returns volume, so a buffer past one call's readback comes back in slices, each from a
        launch of its own, joined only when every launch hashed the whole buffer alike."""
        storeless, cut = self._storeless(), rr.readback_budget_bytes()
        # the server starts a slice only at a multiple of its element size, which 16 covers
        step = max(16, cut // 16 * 16)
        fitems, fkeys, room = [], [], cut      # one call's readback, as the check's
        for idx, want in sorted(need.items()):
            c = cases[idx]
            for kind, args in (("full", want["out"] + want["in"]), ("xform", want["xin"])):
                if not args:
                    continue
                inline = []
                for a in args:
                    if c.shape.args[a].nbytes <= min(INLINE_OUT_MAX, room):
                        inline.append(a)
                        room -= c.shape.args[a].nbytes
                big = [a for a in args if a not in inline]
                cuts = [{a: (off, min(step, c.shape.args[a].nbytes - off))}
                        for a in (big if storeless else ())
                        for off in range(0, c.shape.args[a].nbytes, step)]
                # The first launch brings the inline buffers (a store's big ones by volume) and
                # every sha256; on a storeless server each slice is a launch of its own.
                for k, sl in enumerate(([{}] if inline or not cuts else []) + cuts):
                    fitems.append(self._item(task, c.shape, cand, c.plan, c.ln,
                                             inline=() if k else inline,
                                             volume=() if storeless else big, slices=sl,
                                             kernel=kind == "full"))
                    fkeys.append((idx, kind, sl))
        n_cuts = sum(1 for k in fkeys if k[2])
        self.echo(f"kbox climb: fetching {sum(len(w['out']) + len(w['in']) + len(w['xin']) for w in need.values())} "
                  "buffers to compare element by element"
                  + (f" ({n_cuts} slices of up to {step / 2**20:g} MiB, one launch each: this "
                     "boundary keeps no store)" if n_cuts else ""))
        fres = self._batch("fetch", [it for it, _m in fitems])
        got, joined, broken = {}, {}, set()
        for (idx, kind, sl), (it, meta), r in zip(fkeys, fitems, fres):
            c = cases[idx]
            if (idx, kind) in broken:
                continue
            if not rr.ran(r):
                bad["correctness"].append(f"{c.where}: the launch failed on its second run: "
                                          f"{rr.item_error(r, it, r.get('_env') or {})}")
                broken.add((idx, kind))
                continue
            if kind == "full":
                self._read(r, it, meta, cand, task)
            else:
                try:
                    rr.check_echoes(r, it, meta)
                except rr.RemoteRunError as e:
                    raise ClimbError(f"[{e.stage}] {e}") from None
            first = got.setdefault((idx, kind), r)
            for a, b in ((a, c.shape.buf_index()[a]) for a in sl):
                if r["outputs"][b]["sha256"] != first["outputs"][b]["sha256"]:
                    bad["determinism"].append(
                        f"{c.where}: {c.shape.args[a].name} changed between the launches that "
                        "brought back its slices, from the same inputs (their whole-buffer "
                        "sha256 differ)")
                    broken.add((idx, kind))
                joined.setdefault((idx, kind, a), []).append(_inline(r["outputs"][b]) or b"")
        for (idx, kind, a), parts in joined.items():
            if (idx, kind) not in broken:
                # in order, as bytes; Climber._bytes holds them to the whole buffer's sha256
                b = cases[idx].shape.buf_index()[a]
                entry = got[(idx, kind)]["outputs"][b]
                got[(idx, kind)]["outputs"][b] = {"sha256": entry["sha256"], "data": b"".join(parts),
                                                  "nbytes": cases[idx].shape.args[a].nbytes}
        for key in broken:
            got.pop(key, None)
        for idx, want in sorted(need.items()):
            c = cases[idx]
            first, full = results[idx], got.get((idx, "full"))
            if (want["out"] or want["in"]) and full is None:
                continue
            bidx = c.shape.buf_index()
            if c.key in fallback and c.tag != "P2":
                # A P2 case shares its P1 case's reference, rebuilt there.
                if not self._fallback_ref(task, c, want, first, full, got.get((idx, "xform")),
                                          bad):
                    continue
            for o in want["out"]:
                e = full["outputs"][bidx[o]]
                f0 = first["outputs"][bidx[o]]
                if _loose(task, c.shape, o) and (f0.get("data") is not None or f0.get("file")):
                    e = f0            # the checked launch's own bytes, not a rerun's
                elif e["sha256"] != f0["sha256"] and not _loose(task, c.shape, o):
                    bad["determinism"].append(f"{c.where}: {c.shape.args[o].name} changed "
                                              "between two calls with the same inputs")
                    continue
                compares[(idx, o)] = self._compare(task, c, o, self._bytes(e))

    def _fallback_ref(self, task, c: Case, want, first, full, xres, bad) -> bool:
        """Rebuild ``c``'s reference from the worker's own input bytes; False when the kernel
        wrote into an input."""
        bidx = c.shape.buf_index()
        inputs = {}
        host = va.host_inputs(c.plan, [x.index for x in c.shape.args
                                        if x.role in ("output", "scratch")])
        for a in c.shape.args:
            if a.kind != "buffer" or a.role in ("output", "scratch"):
                continue
            if a.role == "inout":
                raise ClimbError(f"{c.where}: the host cannot reproduce the seeded bytes of "
                                 f"inout buffer {a.name}, and no worker copy of them is "
                                 "untouched by the launch")
            pre = first["seeds"][bidx[a.index]].get("sha256") or c.ref["inputs"][a.index]["pre"]
            after = first["outputs"][bidx[a.index]]["sha256"]
            if a.index in want["xin"]:
                if xres is None:
                    return False
                e = xres["outputs"][bidx[a.index]]
            elif a.index in want["in"]:
                e = full["outputs"][bidx[a.index]]
                if e["sha256"] != pre:
                    bad["correctness"].append(f"{c.where}: the kernel wrote into input "
                                              f"{a.name}")
                    return False
            else:
                inputs[a.index] = host[a.index]
                continue
            if after != e["sha256"]:
                bad["correctness"].append(f"{c.where}: the kernel wrote into input {a.name}")
                return False
            inputs[a.index] = (pre, self._bytes(e))
        fn = self._ref_fn(task)
        new = self._ref_from_inputs(task, fn, c.shape, c.vi, inputs, "worker")
        c.ref.clear()
        c.ref.update(new)
        self.echo(f"kbox climb: {c.where}: the host did not reproduce the worker's input "
                  "bytes; the reference now reads the worker's own copy")
        return True


def _p2_judged(task, shape, o: int) -> bool:
    """The P2 launch is compared with the reference, not the P1 bytes: a loose output, or a
    range-only compare whose outside elements keep their fill."""
    return _loose(task, shape, o) or bool(_cmp(shape, o).get("range"))


def _poison(c) -> int:
    return va.POISON_2 if c.tag == "P2" else va.POISON_1


def _one_alternative(cases, compares: dict, bad: dict) -> None:
    """An any_of case passes only when one alternative matches every output."""
    by_case = {}
    for (ci, o), cmp_ in compares.items():
        if "alts_ok" in cmp_:
            by_case.setdefault(ci, []).append(cmp_)
    for ci, cmps in sorted(by_case.items()):
        if not all(x["ok"] for x in cmps):
            continue
        common = set.intersection(*(set(x["alts_ok"]) for x in cmps))
        if not common:
            bad["correctness"].append(
                f"{cases[ci].where}: each output matches one of the reference's "
                f"{cases[ci].ref.get('n_alts')} alternatives (any_of), but no one "
                "alternative matches them all")
