"""``kbox climb``: keep a kernel only when it is really faster and still right.

:class:`Climber` runs ``init`` and ``try`` in one workdir; a try passes the gates of
docs/CLIMB.md ("The gates") in order and stops at the first that fails."""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import os
import secrets
import shutil
import sys
import time
import zlib

import numpy as np
from rsi_core.mathmode import IEEE_FLAGS, math_mismatch_warning

from kernelbox import phase_dither as pd
from kernelbox import remote_run as rr
from rsi_core.l2_policy import L2_PREP_BEFORE_ECHO, l2_prep_mismatch
from kernelbox.climb import build as bd
from kernelbox.climb import refcheck as rc
from kernelbox.climb import score
from kernelbox.climb import variants as va
from kernelbox.climb.checks import Checks
from kernelbox.climb.common import (EXIT_ACCEPTED, EXIT_ERROR, EXIT_NOT_FASTER,  # noqa: F401
                                    EXIT_REFUSED, MAX_ITEMS, Cand, ClimbError, GateFail, _cmp,
                                    _dithered, _inline, _key, _refilled, _summ)
from kernelbox.climb.journal import JOURNAL, Workdir, now
from kernelbox.climb.task import (FROZEN, TaskError, frozen_sha256, launch_of,
                                  load_task, sm_echo_refusal, task_sha256)
from kernelbox.climb.timing import Timing, _gap_of, _resolvable

FETCH_PAGE = 4 << 20
CALLS = ("check", "fetch", "time")
GATES = ("build", "schedule", "signature", "correctness", "poison", "determinism",
         "timing", "reverify", "confirm", "update")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class Climber(Checks, Timing):
    """One workdir; ``remote_factory()`` makes the ``remote_run.Remote`` on the first GPU call."""

    def __init__(self, workdir: str, *, remote_factory=None, toolchain=None,
                 echo=None, power: bool = True):
        self.wd = Workdir(workdir)
        self.power = bool(power)
        self._factory = remote_factory or (lambda: rr.Remote(None, prog="kbox climb"))
        self._remote = None
        #: the task this command loaded last (_snapshot_task, init), whose GPU and count its
        #: Remote takes (climb cli's _climber)
        self.loaded_task = None
        self.tc = toolchain or bd.Toolchain()
        self.echo = echo or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.calls: list = []
        self.gpu: dict = {}
        self._clocks: list = []
        self._run_clocks: list = []
        self._xform: bytes | None = None
        self.last_envs: list = []
        self.timing_note: dict = {}
        self._dither_problem: str | None = None
        # The last pass's per-shape rows from phase_dither.dithered_rounds: medians (the fallback),
        # strict (what a promotion takes), raw (what charge_tail weighs by).
        self._median_rows: dict = {}
        self._strict_rows: dict = {}
        self._raw_rows: dict = {}

    def remote(self):
        if self._remote is None:
            self._remote = self._factory()
        return self._remote

    def close(self) -> None:
        if self._remote is not None:
            self._remote.close()
            self._remote = None

    def _status(self) -> dict:
        try:
            st = self.remote().status()
        except rr.RemoteRunError as e:
            raise ClimbError(f"[{e.stage}] {e}") from None
        return st if isinstance(st, dict) else {}

    def _caps(self) -> dict:
        caps = self._status().get("capabilities")
        return caps if isinstance(caps, dict) else {}

    def _storeless(self) -> bool:
        """Does the server keep no store (kbox mcp --storeless), so no returns volume either?"""
        return self._status().get("storeless") is True

    def _batch(self, what: str, items: list, *, group: int = 1) -> list:
        """Run ``items`` in as few calls as the item cap and one call's inline readback allow,
        never splitting a group (timing items bring back no bytes); every result must come from
        one GPU."""
        try:
            chunks = rr.split_batches(items, max_items=max(group, (MAX_ITEMS // group) * group))
        except rr.RemoteRunError as e:
            raise ClimbError(f"[{e.stage}] {e}") from None
        results = []
        self.last_envs = []
        for chunk in chunks:
            if group > 1:
                # a group's arms (the incumbent beside its candidate) never share a context
                # their state outlives
                rr.keep_apart(chunk, self._caps())
            t0 = time.monotonic()
            try:
                # no host_sm_count: a climb task refuses [exec] (task.py), so no item has one
                env = self.remote().run_batch(chunk)
            except rr.RemoteRunError as e:
                raise ClimbError(f"[{e.stage}] {e}" + (f" (hint: {e.hint})" if e.hint else "")) from None
            if group > 1 and rr.shared_session(env.get("results")) is not None:
                raise ClimbError("the KernelBox ran the incumbent and the candidate in a session "
                                 "they shared, so the candidate could have read what the "
                                 "incumbent left; redeploy the kernelbox MCP server")
            wall = time.monotonic() - t0
            self.last_envs.append(env)
            self.calls.append({"what": what, "items": len(chunk), "wall_s": round(wall, 2),
                               "queue_s": env.get("queue_wait_s")})
            for i, r in enumerate(env["results"]):
                # A failed launch can still carry matching bytes, including
                # on a fetch of transformed inputs or a timed refill probe.
                if rr.ran(r) and r.get("ok") is not True:
                    gate = "timing" if what == "time" else "correctness"
                    raise GateFail(gate, f"{what} item {i} failed: {rr.item_error(r, chunk[i], env)}")
                r["_env"] = {"eval_timeout_cap_s": env.get("eval_timeout_cap_s")}
                g = rr.gpu_of(r)
                refused = sm_echo_refusal(self.loaded_task, g)
                if refused:
                    raise ClimbError(refused, exit_code=EXIT_REFUSED)
                if g.get("uuid"):
                    if self.gpu.get("uuid") and g["uuid"] != self.gpu["uuid"]:
                        raise ClimbError(f"results came from two GPUs ({self.gpu['uuid']}, "
                                         f"{g['uuid']}): a verdict needs one device")
                    self.gpu = {k: g.get(k) for k in ("uuid", "device_name", "sm_arch", "num_sms")}
                cur = (g.get("clocks_mhz") or {}).get("current") or {}
                if isinstance(cur.get("sm"), (int, float)):
                    self._clocks.append((cur["sm"], cur.get("memory"), what))
                # the SM clock read before and after the timed launches, the higher one: the
                # clock the flop peak scales to (never the snapshot after the batch, which an
                # idle board may already have dropped)
                run = [v for v in ((r.get("benchmark") or {}).get("sm_clock_mhz") or {}).values()
                       if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
                if run:
                    self._run_clocks.append(max(run))
            results += env["results"]
        return results

    def gpu_info(self) -> dict:
        out = dict(self.gpu)
        if self._clocks:
            sm = [c[0] for c in self._clocks]
            out["sm_mhz"] = [min(sm), max(sm)]
            mem = [c[1] for c in self._clocks if c[1]]
            if mem:
                out["mem_mhz"] = max(mem)
        return out

    def _sm_clock(self) -> float:
        """The highest SM clock read during any timed launch, which every shape's flop peak scales
        to: at least the clock each shape ran at, so a peak may read high but never too low (a
        refused right kernel is the harm); 0 when no result read one, so the peak scales to the
        board's max clock (score.roof)."""
        return float(max(self._run_clocks)) if self._run_clocks else 0.0

    def _xform_cubin(self, task) -> bytes:
        if self._xform is None:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xform.cu"),
                      "rb") as f:
                text = f.read()
            # rebuilt when xform.cu changes, from a copy beside its cubin in cands/, so every
            # nvcc a climb runs reads and writes only cands/ (KernelScope's sandboxed climb)
            src = self.wd.p("cands", f"xform-{hashlib.sha256(text).hexdigest()[:10]}.cu")
            path = src[:-len(".cu")] + ".cubin"
            if not os.path.isfile(path):
                os.makedirs(os.path.dirname(src), exist_ok=True)
                with open(src, "wb", opener=bd.nofollow) as f:
                    f.write(text)
                # internal kernel, not a user build: IEEE on purpose, so the inputs it
                # transforms are exact (the switches are nvcc's defaults, spelled out)
                ok, log, _ = self.tc.compile_cu(src, path, task.arch, ["-O3", *IEEE_FLAGS],
                                                "climb_xform_f32")
                if not ok:
                    raise ClimbError(f"cannot build the input transform kernel: {log[-800:]}")
            with open(path, "rb", opener=bd.nofollow) as f:
                self._xform = f.read()
        return self._xform

    def _item(self, task, shape, cand: Cand, plan, ln: dict, *, inline=(), volume=(), slices=None,
              repeat=None, bench=None, kernel: bool = True, refill=False):
        """One run_cubin item: the plan's transform steps, then (``refill``) a refill of the
        :func:`_refilled` buffers, then (``kernel``) the candidate. ``inline``/``volume`` name
        the buffers whose bytes come back, ``slices`` maps a buffer to the ``(offset, nbytes)``
        that comes back inline; every whole buffer's sha256 always does."""
        launch = rr.launch_from_args_spec(plan.args_spec, grid=ln["grid"], block=ln["block"],
                                          smem=ln["smem"])
        for o in launch["outputs"]:
            # sha256 only: a task's read_back would ride inline past the call's byte budget.
            o["return"] = {"mode": "none"}
        bidx = shape.buf_index()
        for i, raw in (getattr(plan, "built", None) or {}).items():
            # A builder variant's bytes ship inline; the worker must echo the seed, and the
            # post-launch sha256 is checked against the host's.
            seed = {"data_b64": _b64(zlib.compress(raw, 1)), "encoding": "zlib+b64"}
            launch["outputs"][bidx[i]]["seed"] = seed
            launch["meta"][bidx[i]]["seed_source"] = "inline"
            if shape.args[i].role == "inout":
                # The kernel rewrites an inout, so its own sha256 proves nothing: an untouched twin
                # seeded with the same bytes must still hash as built.
                launch["outputs"].append(dict(launch["outputs"][bidx[i]], seed=dict(seed)))
                launch["meta"].append(dict(launch["meta"][bidx[i]],
                                           name=f"{shape.args[i].name}@built", param=None,
                                           built_of=bidx[i]))
        for o in inline:
            launch["outputs"][bidx[o]]["return"] = {"mode": "inline",
                                                    "max_bytes": shape.args[o].nbytes}
        for o in volume:
            # Whole buffer: the default trims to 16 MiB and would hash only the trimmed bytes.
            launch["outputs"][bidx[o]]["return"] = {"mode": "volume",
                                                    "max_bytes": shape.args[o].nbytes}
        for o, (off, n) in (slices or {}).items():
            launch["outputs"][bidx[o]]["return"] = {"mode": "inline", "offset": off, "max_bytes": n}
        fields = {"cubins": [_b64(cand.cubin)], "func_names": [task.entry]}
        steps = []
        for x in plan.xforms:
            fn = "climb_xform_" + x.elem
            if fn not in fields["func_names"]:
                fields["cubins"].append(_b64(self._xform_cubin(task)))
                fields["func_names"].append(fn)
            wire = "float64" if x.elem == "f64" else "float32"
            step = {"kernel": fields["func_names"].index(fn),
                    "grid": [max(1, min(-(-x.count // 256), 4096)), 1, 1],
                    "block": [256, 1, 1], "smem": 0,
                    "params": [{"ptr": "output", "idx": x.buf},
                               {"scalar": "int64", "value": x.count},
                               {"scalar": wire, "value": x.scale},
                               {"scalar": wire, "value": x.offset},
                               {"scalar": "int32", "value": x.flags}],
                    "clear_outputs": False}
            if shape.cooperative:
                step["cooperative"] = False
            steps.append(step)
        if refill:
            for fn in ("climb_fill_u32", "climb_copy_u32"):
                if fn not in fields["func_names"]:
                    fields["cubins"].append(_b64(self._xform_cubin(task)))
                    fields["func_names"].append(fn)
            for a in _refilled(shape):
                grid = [max(1, min(-(-a.nbytes // 1024), 4096)), 1, 1]
                if a.role == "inout":
                    # A twin no step writes holds the start bytes (the wire seed carries its salt).
                    src = len(launch["outputs"])
                    launch["outputs"].append(dict(launch["outputs"][bidx[a.index]],
                                                  **{"return": {"mode": "none"}}))
                    launch["meta"].append(dict(launch["meta"][bidx[a.index]],
                                               name=f"{a.name}@start", param=None,
                                               start_of=bidx[a.index]))
                    params = [{"ptr": "output", "idx": bidx[a.index]},
                              {"ptr": "output", "idx": src},
                              {"scalar": "int64", "value": a.nbytes}]
                    fn = "climb_copy_u32"
                else:
                    params = [{"ptr": "output", "idx": bidx[a.index]},
                              {"scalar": "int64", "value": a.nbytes},
                              {"scalar": "uint32", "value": va.POISON_1}]
                    fn = "climb_fill_u32"
                step = {"kernel": fields["func_names"].index(fn), "grid": grid,
                        "block": [256, 1, 1], "smem": 0, "params": params,
                        "clear_outputs": False}
                if shape.cooperative:
                    step["cooperative"] = False
                steps.append(step)
        # A scratch buffer may hold anything after a launch: the repeat skips it.
        ws = {bidx[a.index] for a in shape.args if a.role == "scratch"}
        rep = ({"runs": repeat, "outputs": [k for k in range(len(launch["meta"]))
                                            if k not in ws]}
               if repeat else None)
        item = rr.make_item(fields, launch, eval_timeout_s=task.timing["eval_timeout_s"],
                            benchmark=bench, cooperative=shape.cooperative and kernel,
                            repeat=rep)
        if kernel:
            item["plan"]["steps"][:0] = steps
        else:
            item["plan"]["steps"] = steps
        return item, launch["meta"]

    def _read(self, r, item, meta, cand: Cand, task) -> None:
        try:
            rr.check_echoes(r, item, meta)
        except rr.RemoteRunError as e:
            raise ClimbError(f"[{e.stage}] {e}") from None
        for k in r.get("kernels") or []:
            if isinstance(k, dict) and k.get("function") == task.entry \
                    and k.get("cubin_sha256") not in (None, cand.sha256):
                raise ClimbError(f"the worker ran cubin {k['cubin_sha256'][:12]} for "
                                 f"{task.entry}, not the candidate's {cand.sha256[:12]}")

    def _bytes(self, entry: dict) -> bytes:
        enc = entry.get("encoding")
        if entry.get("return_offset"):
            # checks joins a storeless server's slices, so a slice alone is never the whole buffer
            raise ClimbError(f"an output came back as a slice from byte "
                             f"{entry['return_offset']}, not the whole buffer")
        elif enc == "volume" and entry.get("file"):
            chunks, off, total = [], 0, entry.get("returned_bytes") or entry.get("nbytes")
            t0 = time.monotonic()
            while True:
                last = bool(total) and off + FETCH_PAGE >= total
                try:
                    page = self.remote().call("fetch_blob", {
                        "path": entry["file"], "offset": off, "max_bytes": FETCH_PAGE,
                        "delete_after": last, "wait_s": 30})
                except rr.RemoteRunError as e:
                    raise ClimbError(f"fetch_blob {entry['file']}: [{e.stage}] {e}") from None
                data = zlib.decompress(base64.b64decode(page["data_b64"]))
                chunks.append(data)
                off += len(data)
                if page.get("eof") or not data or (total and off >= total):
                    break
            self.calls.append({"what": "fetch_blob", "items": len(chunks),
                               "wall_s": round(time.monotonic() - t0, 2)})
            raw = b"".join(chunks)
        elif (raw := _inline(entry)) is None:
            raise ClimbError(f"a buffer came back as {enc!r} without its bytes")
        if len(raw) != entry.get("nbytes") or hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise ClimbError("a fetched buffer does not hash to its result entry's sha256 "
                             f"({len(raw)} bytes of {entry.get('nbytes')})")
        return raw

    def _builders(self, task) -> va.Builders:
        key = task.dir
        if getattr(self, "_bld", None) is None or self._bld[0] != key:
            path, _func = task.ref_path()

            def load(name):
                try:
                    return rc.load_reference(path, name)
                except rc.RefError as e:
                    raise ClimbError(f"a builder variant: {e}",
                                     exit_code=EXIT_REFUSED) from None
            self._bld = (key, va.Builders(load))
        return self._bld[1]

    def _plan(self, task, shape, vi, secret, **kw) -> va.VariantPlan:
        try:
            return va.plan_variant(shape, vi, task.check, secret,
                                   builders=self._builders(task), **kw)
        except va.BuildError as e:
            raise ClimbError(str(e), exit_code=EXIT_REFUSED) from None

    def _ref_fn(self, task):
        path, func = task.ref_path()
        try:
            return rc.load_reference(path, func)
        except rc.RefError as e:
            raise ClimbError(str(e), exit_code=EXIT_REFUSED) from None

    def _one_ref(self, task, fn, shape, vi: int, secret: str, *, fresh: bool = False) -> dict:
        plan = self._plan(task, shape, vi, secret, reseed=fresh)
        inputs = va.host_inputs(plan, [a.index for a in shape.args
                                      if a.role in ("output", "scratch")])
        return self._ref_from_inputs(task, fn, shape, vi, inputs, "host")

    def _ref_from_inputs(self, task, fn, shape, vi, inputs: dict, mode: str) -> dict:
        try:
            alts = rc.run_reference_alts(fn, shape, task.check, inputs)
        except rc.RefError as e:
            raise ClimbError(str(e), exit_code=EXIT_REFUSED) from None
        out = alts[0]
        return {"inputs": {i: {"pre": pre, "post": hashlib.sha256(b).hexdigest()}
                           for i, (pre, b) in inputs.items()},
                # An any_of reference has no hash shortcut: a byte-identical output says nothing
                # about which alternative the others match.
                "out": out, "alts": alts[1:], "n_alts": len(alts),
                "exact": self._exact_shas(task, shape, vi, out) if len(alts) == 1 else {},
                "mode": mode,
                # Inputs a topk_gather compare reads; a cached reference rebuilds them.
                "gather": {c["input"]: inputs[c["input"]][1]
                           for c in getattr(shape, "compare", {}).values() if "input" in c}}

    def _host_refs(self, task, secret: str) -> dict:
        fn = self._ref_fn(task)
        for v in task.check.input_variants:
            if task.check.spec(v).get("build"):
                # a missing builder refuses here, before any GPU call
                self._builders(task).fn(task.check.spec(v)["build"])
        return {(s.name, vi): self._one_ref(task, fn, s, vi, secret)
                for s in task.shapes for vi in s.variants(task.check)}

    def _exact_shas(self, task, shape, vi, out: dict) -> dict:
        """``{output: sha256}`` of the reference rounded to each output's type, when that
        rounding is itself within tolerance: matching bytes need no fetch."""
        from kerneltools import seed_patterns as sp
        res = {}
        vname = va.variant_names(task.check)[vi]
        for o, arr in out.items():
            elem = shape.args[o].elem
            with np.errstate(invalid="ignore", over="ignore"):
                raw = (sp.bf16_bits_from_f32(arr.astype(np.float32)).tobytes()
                       if elem == "bf16" else arr.astype(sp.ELEMS[elem][0]).tobytes())
            atol, rtol, _frac = task.check.tol(task.check.outputs.index(o), vname)
            spec = _cmp(shape, o)
            if spec.get("kind") == "topk_gather":
                continue          # any valid index set passes: compare each one
            if rc.judge(raw, elem, arr, spec, atol=atol, rtol=rtol,
                        allclose=lambda r, e, w: rc.compare(r, e, w, atol=atol,
                                                            rtol=rtol))["ok"]:
                res[o] = hashlib.sha256(raw).hexdigest()
        return res

    def _save_refs(self, refs: dict, state: dict) -> None:
        state["integer_refs_exact"] = True
        state["finite_differences_checked"] = True
        state["inputs"] = {}
        for (s, vi), ref in refs.items():
            path = self.wd.ref_file(s, vi)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, **{f"out_{k}": v for k, v in ref["out"].items()},
                     **{f"alt{j}_{k}": v for j, alt in enumerate(ref.get("alts") or [], 1)
                        for k, v in alt.items()},
                     **{f"gin_{k}": np.frombuffer(v, np.uint8)
                        for k, v in (ref.get("gather") or {}).items()})
            state["inputs"][f"{s}|{vi}"] = {"mode": ref["mode"], "args": {
                str(k): v for k, v in ref["inputs"].items()},
                "exact": {str(k): v for k, v in ref["exact"].items()},
                "ref_sha256": _file_sha256(path)}
            if ref.get("n_alts", 1) > 1:
                state["inputs"][f"{s}|{vi}"]["alts"] = ref["n_alts"]

    def _load_refs(self, task, state: dict) -> dict:
        refs = {}
        for shape in task.shapes:
            for vi in shape.variants(task.check):
                rec = state["inputs"][f"{shape.name}|{vi}"]
                refs[(shape.name, vi)] = {
                    "inputs": {int(k): v for k, v in rec["args"].items()},
                    "exact": {int(k): v for k, v in (rec.get("exact") or {}).items()},
                    "mode": rec["mode"], "file": self.wd.ref_file(shape.name, vi),
                    "file_sha256": rec.get("ref_sha256"), "n_alts": int(rec.get("alts", 1))}
        return refs

    def _recheck_integer_refs(self, task, state: dict) -> None:
        """Discard hashes from before the overflow check and replay legacy integer references.

        The old reference files already lost any fractions. A try's fresh inputs alone
        cannot catch that loss on an args-only shape. Leave the files and journal intact
        if the host cannot reproduce the original inputs and answers.
        """
        if state.get("finite_differences_checked") is not True:
            # Both shortcuts could accept infinity for a finite reference when
            # the tolerance overflowed. Even args-only shapes must earn new hashes.
            state["verified"] = {}
            for rec in state.get("inputs", {}).values():
                rec["exact"] = {}
        elif state.get("integer_refs_exact") is True:
            return
        refs = None
        for shape in task.shapes:
            ints = [o for o in task.check.outputs if shape.args[o].elem not in rc.FLOAT_ELEMS]
            if not ints:
                continue
            # Even a workdir with checked indices could have rounded the
            # gathered integers to the floating values output's precision.
            if state.get("integer_refs_exact") is True and not any(
                    c.get("kind") == "topk_gather" and shape.args[c["input"]].elem in ("i64", "u64")
                    and shape.args[c["values"]].elem in rc.FLOAT_ELEMS for c in shape.compare.values()):
                continue
            if refs is None:
                refs, fn = self._load_refs(task, state), self._ref_fn(task)
            for vi in shape.variants(task.check):
                saved = refs.pop((shape.name, vi))
                self._ref_out(saved, ints[0])
                new = self._one_ref(task, fn, shape, vi, state["secret"])
                old_alts = [saved["out"], *saved["alts"]]
                new_alts = [new["out"], *new["alts"]]
                if (saved["inputs"] != new["inputs"] or len(old_alts) != len(new_alts)
                        or any(not np.array_equal(a[o], b[o])
                               for a, b in zip(old_alts, new_alts) for o in ints)):
                    raise ClimbError(f"cannot reproduce the saved integer reference for {shape.name}. "
                                     "Run init in a new workdir.", exit_code=EXIT_REFUSED)
                # The old top-k check cast both sides to double. A stored hash cannot
                # tell us which of two values that rounded together it accepted.
                for c in shape.compare.values():
                    if c.get("kind") != "topk_gather":
                        continue
                    i = c["input"]
                    arrays = [va.decode(new["gather"][i], shape.args[i].elem),
                              *(a[c["values"]] for a in new_alts)]
                    with np.errstate(invalid="ignore"):
                        if any(a.dtype.kind in "iu" and not np.array_equal(
                                a, a.astype(np.float64).astype(a.dtype)) for a in arrays):
                            raise ClimbError(f"the old topk_gather could round integers in {shape.name}. "
                                             "Run init in a new workdir.", exit_code=EXIT_REFUSED)
        state["integer_refs_exact"] = True
        state["finite_differences_checked"] = True

    @staticmethod
    def _ref_out(ref: dict, arg: int) -> np.ndarray:
        if "out" not in ref:
            # Pinned at init like the task copy: an edited file would change what right means.
            if ref.get("file_sha256") is None:
                raise ClimbError(f"climb.json holds no digest for {ref['file']} (a workdir "
                                 "made before the references were pinned): rerun init "
                                 "with --force, or start a new workdir",
                                 exit_code=EXIT_REFUSED)
            if _file_sha256(ref["file"]) != ref["file_sha256"]:
                raise ClimbError(f"{ref['file']} changed since init (the reference outputs "
                                 "every check compares with): start a new workdir",
                                 exit_code=EXIT_REFUSED)
            with np.load(ref["file"]) as z:
                ref["out"] = {int(k[4:]): z[k] for k in z.files if k.startswith("out_")}
                alts = {}
                for k in z.files:
                    if k.startswith("alt"):
                        j, o = k[3:].split("_")
                        alts.setdefault(int(j), {})[int(o)] = z[k]
                ref["alts"] = [alts[j] for j in sorted(alts)]
                if len(ref["alts"]) + 1 != ref.get("n_alts", 1):
                    raise ClimbError(f"{ref['file']} holds {len(ref['alts']) + 1} "
                                     f"alternatives; climb.json says {ref.get('n_alts', 1)}: "
                                     "start a new workdir", exit_code=EXIT_REFUSED)
                ref.setdefault("gather", {}).update(
                    {int(k[4:]): z[k].tobytes() for k in z.files if k.startswith("gin_")})
        return ref["out"][arg]

    def _fresh(self, task, cid: int) -> tuple:
        """This try's fresh inputs, drawn with a secret no file holds: per fully checked shape,
        one hidden variant by turns. Returns ``(secret, {shape: (vi, ref)})``."""
        secret = secrets.token_hex(16)
        fn = self._ref_fn(task)
        nv = len(task.check.input_variants)
        vi = 1 + (cid - 1) % nv if nv else 0
        return secret, {s.name: (vi, self._one_ref(task, fn, s, vi, secret, fresh=True))
                        for s in task.shapes if s.check == "all"}

    def _snapshot_task(self, state: dict):
        tdir = self.wd.p("task")
        sha = task_sha256(tdir)
        if sha != state["task"]["sha256"]:
            raise ClimbError(f"the task copy in {tdir} changed since init (its files are "
                             "what every check reads): restore it, or start a new workdir",
                             exit_code=EXIT_REFUSED)
        want = state["task"].get("frozen_sha256")
        if os.path.exists(self.wd.p(FROZEN)) or want:
            try:
                got = frozen_sha256(self.wd.p(FROZEN))
            except OSError:
                got = None
            if got is None or got != want:
                raise ClimbError(f"{self.wd.p(FROZEN)} changed since init (the "
                                 "task's resolved launches judge every try): "
                                 "start a new workdir", exit_code=EXIT_REFUSED)
        try:
            task = load_task(tdir, frozen=self.wd.p(FROZEN))
        except TaskError as e:
            raise ClimbError(f"task: {e}", exit_code=EXIT_REFUSED) from None
        self.loaded_task = task
        return task

    def _cand(self, state: dict, cid: int) -> Cand:
        rec = state["cands"][str(cid)]
        with open(os.path.join(self.wd.cand_dir(cid), "kernel.cubin"), "rb") as f:
            cubin = f.read()
        c = Cand(cid, cubin, rec.get("launch") or {}, rec.get("kind", "cu"),
                 rec.get("note", ""), out0=rec.get("out0") or {})
        if c.sha256 != rec["sha256"]:
            raise ClimbError(f"cands/{cid:04d}/kernel.cubin changed since it was verified")
        return c

    def init(self, task_dir: str, **kw) -> dict:
        """Start a climb of ``task_dir`` in this workdir (_init, which takes the keywords). The
        Remote it makes is closed on every path, a refusal's too."""
        try:
            return self._init(task_dir, **kw)
        finally:
            self.close()

    def _init(self, task_dir: str, *, force: bool = False,
              allow_unverified: bool = False, arch: str | None = None,
              gpu_type: str | None = None) -> dict:
        try:
            task = load_task(task_dir, arch=arch, gpu_type=gpu_type)
        except TaskError as e:
            raise ClimbError(f"task: {e}", exit_code=EXIT_REFUSED) from None
        if os.path.commonpath([self.wd.path, task.dir]) == task.dir:
            raise ClimbError(f"the workdir {self.wd.path} is inside the task directory "
                             f"{task.dir}: init copies the task, so pick a workdir "
                             "outside it", exit_code=EXIT_REFUSED)
        self.loaded_task = task
        with self.wd.lock():
            if self.wd.exists():
                st = self.wd.load()
                if st.get("incumbent") is not None and not force:
                    raise ClimbError(f"{self.wd.path} already holds a climb of "
                                     f"{st['task']['name']!r}; use another --workdir "
                                     "(or --force to start over here)", exit_code=EXIT_REFUSED)
            if task.gpu_type:
                # A task pinned to a GPU: the boundary must serve that GPU with the count the
                # task is sized for (the Remote's factory checks it) before --force wipes an old
                # climb here.
                try:
                    self.remote()
                except rr.RemoteRunError as e:
                    raise ClimbError(f"[{e.stage}] {e}") from None
            if os.path.exists(self.wd.p(JOURNAL)):
                # A new climb starts a new journal; the old one is kept whole.
                stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                n, dest = 0, self.wd.p(f"journal.{stamp}.jsonl")
                while os.path.exists(dest):
                    n += 1
                    dest = self.wd.p(f"journal.{stamp}.{n}.jsonl")
                os.rename(self.wd.p(JOURNAL), dest)
            for sub in ("task", "cands", "ref", "why"):
                shutil.rmtree(self.wd.p(sub), ignore_errors=True)
            for f in os.listdir(self.wd.path):
                if f in ("climb.json", FROZEN) \
                        or (f.startswith("xform") and f.endswith(".cubin")):
                    os.unlink(self.wd.p(f))
            shutil.copytree(task.dir, self.wd.p("task"),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
            try:
                # A plan task's resolved launches are frozen beside the copy for later commands.
                task = load_task(self.wd.p("task"), frozen=self.wd.p(FROZEN),
                                 freeze=True, arch=task.arch, gpu_type=gpu_type)
            except TaskError as e:
                raise ClimbError(f"task: {e}", exit_code=EXIT_REFUSED) from None
            self.loaded_task = task
            t0 = time.monotonic()
            state = {"task": {"src": os.path.abspath(task_dir), "name": task.name,
                              "sha256": task.sha256, "entry": task.entry, "arch": task.arch,
                              "frozen_sha256": frozen_sha256(self.wd.p(FROZEN))},
                     "secret": secrets.token_hex(16), "created": now(), "next_id": 1,
                     "incumbent": None, "baseline": 0, "cands": {}, "verified": {},
                     "inputs": {}}
            self.wd.save(state)
            rec = {"kind": "init", "id": 0, "note": "baseline", "task": state["task"],
                   "gates": [], "accepted": False}
            if allow_unverified:
                rec["allow_unverified"] = True
            try:
                res = self._init_body(task, state, rec, allow_unverified)
            except GateFail as g:
                rec.update(verdict="REFUSED", refused_by=g.gate)
                rec["gates"].append({"gate": g.gate, "ok": False, "detail": g.detail})
                res = rec
            except ClimbError as e:
                rec.update(verdict="ERROR", error=str(e))
                raise
            finally:
                rec.update(calls=self.calls, gpu=self.gpu_info(),
                           wall_s=round(time.monotonic() - t0, 2))
                self.wd.append(rec)
            return res

    def _init_body(self, task, state: dict, rec: dict, allow_unverified=False) -> dict:
        cdir = self.wd.cand_dir(0)
        t = time.monotonic()
        try:
            b = bd.build_candidate(task.baseline_path(), cdir, task, toolchain=self.tc)
        except bd.BuildError as e:
            raise GateFail("build", f"baseline.cu: {e}") from None
        rec["gates"].append({"gate": "build", "ok": True, "wall_s": round(time.monotonic() - t, 2),
                             "detail": _build_detail(b)})
        names = self.tc.kernel_names(b.cubin)
        if names is not None and task.entry not in names:
            raise GateFail("build", f"baseline.cu defines no kernel {task.entry!r} "
                           f"(the cubin holds {sorted(names)})")
        schedule_gate(rec, b, allow_unverified, what="baseline.cu: ")
        glb = self.tc.device_globals(b.cubin)
        if glb and not task.check.allow_device_globals:
            raise GateFail("build", "baseline.cu keeps state in device globals "
                           f"({', '.join(glb)}): set [check] allow_device_globals = true "
                           "if the task needs them")
        state["signature"] = {"layout": self.tc.param_layout(b.cubin, task.entry),
                              "source_sig": bd.source_signature(b.source or "", task.entry)}
        cand = Cand(0, b.cubin, b.launch, b.kind, "baseline")
        for s in task.shapes:
            launch_of(s, cand.launch, task.num_sms)
        self._storeless_refusal(task)
        self.echo("kbox climb: computing the host reference on every shape x input")
        refs = self._host_refs(task, state["secret"])
        chk = self.check(task, cand, refs, state["secret"], {}, init=True)
        for g in chk["gates"]:
            rec["gates"].append(g)
            if not g["ok"]:
                g["detail"] = "the baseline fails its own task: " + g["detail"]
                rec.update(verdict="REFUSED", refused_by=g["gate"])
                return rec
        self._save_refs(refs, state)
        verified = {}
        for (s, vi, o), sha in chk["out_sha"].items():
            verified.setdefault(_key(s, vi, o), [])
            if sha not in verified[_key(s, vi, o)]:
                verified[_key(s, vi, o)].append(sha)
        cand.out0 = {s.name: {str(o): chk["out_sha"][(s.name, 0, o)]
                              for o in task.check.outputs} for s in task.shapes}
        t = time.monotonic()
        stats = self.time(task, [("B", cand)], state["secret"], task.timing["rounds"],
                          self._timed_inputs(task, state))
        times = {s: _summ(v["B"]) for s, v in stats.items()}
        if self.timing_note.get("unverified"):
            rec["unverified"] = list(self.timing_note["unverified"])
        gain = 1.0 + float(task.timing["min_gain"])
        for name in task.targets:
            sn = self.timing_note["shapes"][name]
            q_us = (sn["quantum_ms"] or 0.0) * 1e3
            if _dithered(sn):
                continue
            if sn["launches"] is None and q_us > (1.0 - 1.0 / gain) * times[name]["mean_us"]:
                # promote_verdict refuses a timer step above the minimum effect: say so now, not
                # after the first win.
                bar = _resolvable(gain, q_us / 1e3, times[name]["mean_us"] / 1e3)
                rec.setdefault("notes", []).append(
                    f"target shape {name} ({times[name]['mean_us']:.1f} us) at one launch per "
                    f"sample: a {q_us:.2f} us timer step lets the promotion test certify "
                    + (f"only wins of {bar:.3g}x or more" if bar > gain else "no win")
                    + ", not the task's " + f"{gain:.3g}x; [task.timing] l2_start = \"none\" "
                    "chains its launches on a server that can")
        board, clock = self.gpu.get("device_name"), self._sm_clock()
        shapes = {}
        for s in task.shapes:
            tm = times[s.name]
            gap = _gap_of(self.timing_note, s.name, "B")
            # The roof reads the kernel alone where the null twin measured the launch.
            k_us = tm["mean_us"] - gap if gap is not None else None
            shapes[s.name] = {"us": tm["mean_us"], "ci95_us": tm["ci95_us"],
                              "median_us": tm["median_us"],
                              **score.sol(task, s, k_us if k_us and k_us > 0 else tm["mean_us"],
                                          board, clock)}
            if gap is not None:
                shapes[s.name].update(kernel_us=k_us, gap_us=gap)
            pw = ((self.timing_note.get("power") or {}).get(s.name) or {}).get("B")
            if pw is not None:
                shapes[s.name]["power"] = pw
        # The gate reads the time per launch: a refusal never rests on the kernel-alone estimate.
        beyond, off = self._beyond_light(
            task, {s.name: times[s.name]["mean_us"] for s in task.shapes}, board, clock)
        _lost_split_notes(rec, self.timing_note)
        _note(rec, off)
        if beyond:
            raise GateFail("timing", "the baseline: " + beyond)
        rec["gates"].append({"gate": "timing", "ok": True, "wall_s": round(time.monotonic() - t, 2),
                             "detail": f"{task.timing['rounds']} rounds x {len(task.shapes)} shapes"})
        state["cands"]["0"] = {"id": 0, "kind": b.kind, "sha256": b.sha256, "launch": b.launch,
                               "resources": b.resources, "note": "baseline", "out0": cand.out0,
                               "times": times, "shapes": shapes, "ts": now(),
                               "verdict": "BASELINE", "accepted": True,
                               "l2_prep": self.timing_note.get("l2_prep")}
        if b.nvcc_flags is not None:
            # a try's paired verdict compares the incumbent's math with the candidate's
            state["cands"]["0"]["nvcc_flags"] = b.nvcc_flags
        if b.unverified_schedule:
            state["cands"]["0"]["unverified_schedule"] = b.unverified_schedule
        if b.sched_mode:
            state["cands"]["0"]["sched_mode"] = b.sched_mode
        if b.verdict:
            state["cands"]["0"]["schedule"] = b.verdict
        state["verified"] = verified
        state["incumbent"] = 0
        state["baseline_times"] = times
        state["l2_prep"] = self.timing_note.get("l2_prep")
        self.wd.save(state)
        rec.update(verdict="BASELINE", accepted=True, shapes=shapes,
                   candidate={"kind": b.kind, "sha256": b.sha256, "launch": b.launch,
                              "resources": b.resources,
                              **({"math": b.math} if b.math else {})},
                   fallback=chk["fallback"])
        return rec

    def try_(self, path: str, *, note: str = "", launch: dict | None = None,
             flags=(), reveal: bool = False, again: bool = False,
             allow_unverified: bool = False) -> dict:
        with self.wd.lock():
            state = self.wd.load()
            if state.get("incumbent") is None:
                raise ClimbError("init did not finish in this workdir: rerun "
                                 "`kbox climb init <task-dir> --workdir W --force`",
                                 exit_code=EXIT_REFUSED)
            task = self._snapshot_task(state)
            self._recheck_integer_refs(task, state)
            # A marked incumbent or baseline runs only under the flag, as when it was kept.
            timed = [state["incumbent"]] + ([0] if task.timing["baseline_arm"]
                                            and state["incumbent"] != 0 else [])
            marked = marked_cands(state, timed)
            if marked and not allow_unverified:
                raise ClimbError(f"{marked}: every try times it; pass {ALLOW_UNVERIFIED} to "
                                 "run it again (a candidate that builds a verified schedule "
                                 "then replaces it the usual way)", exit_code=EXIT_REFUSED)
            cid = state["next_id"]
            state["next_id"] = cid + 1
            self.wd.save(state)
            t0 = time.monotonic()
            inc_id = state["incumbent"]
            rec = {"kind": "try", "id": cid, "note": note, "path": os.path.abspath(path),
                   "incumbent_before": inc_id, "gates": [], "accepted": False}
            if allow_unverified:
                rec["allow_unverified"] = True
            if marked:
                rec.setdefault("notes", []).append(f"timed against {marked}")
            try:
                self._try_body(task, state, rec, cid, path, launch or {}, flags, reveal,
                               again, allow_unverified)
            except (GateFail, ClimbError) as e:
                if state["cands"].pop(str(cid), None) is not None:
                    # Checked, then refused later: not a verified candidate (nor a DUPLICATE).
                    self.wd.save(state)
                if isinstance(e, ClimbError):
                    rec.update(verdict="ERROR", error=str(e))
                    raise
                rec.update(verdict="REFUSED", refused_by=e.gate)
                rec["gates"].append({"gate": e.gate, "ok": False, "detail": e.detail})
            finally:
                rec.update(calls=self.calls, gpu=self.gpu_info(),
                           wall_s=round(time.monotonic() - t0, 2),
                           incumbent_after=state["incumbent"])
                self.wd.append(rec)
                self.close()
            return rec

    def _try_body(self, task, state, rec, cid, path, launch, flags, reveal,
                  again=False, allow_unverified=False) -> None:
        cdir = self.wd.cand_dir(cid)
        t = time.monotonic()
        try:
            b = bd.build_candidate(path, cdir, task, flags=flags, toolchain=self.tc)
        except bd.BuildError as e:
            raise GateFail("build", str(e)) from None
        b.launch.update(launch)
        names = self.tc.kernel_names(b.cubin)
        if names is not None and task.entry not in names:
            raise GateFail("build", f"no kernel {task.entry!r} in the cubin "
                           f"(it holds {sorted(names)})")
        rec["gates"].append({"gate": "build", "ok": True, "wall_s": round(time.monotonic() - t, 2),
                             "detail": _build_detail(b)})
        rec["candidate"] = {"kind": b.kind, "sha256": b.sha256, "launch": b.launch,
                            "resources": b.resources, **({"math": b.math} if b.math else {}),
                            # a refused try is not in climb.json: its record keeps the flags a
                            # rebuild elsewhere (KernelScope's climb load) needs
                            **({"nvcc_flags": b.nvcc_flags} if b.nvcc_flags is not None else {})}
        inc_id = state["incumbent"]
        warn = math_mismatch_warning(
            (state["cands"].get(str(inc_id)) or {}).get("nvcc_flags"), b.nvcc_flags,
            labels=(f"incumbent #{inc_id}", f"candidate #{cid}"))
        if warn:
            # the A/B below pairs two maths: warned, never refused; the CLI prints it first
            rec["warning"] = warn
        schedule_gate(rec, b, allow_unverified)
        # Same bytes and launch as a verified candidate: nothing new, unless --again asks for a
        # second reading of a non-incumbent (a noisy PARITY).
        dup, again_of = _duplicate(state, b.sha256, b.launch, again)
        if dup is not None:
            rec["gates"].append({"gate": "signature", "ok": True, "detail": "unchanged"})
            rec.update(verdict="DUPLICATE", duplicate_of=dup)
            return
        if again_of is not None:
            rec["again_of"] = again_of
        base_sig = state.get("signature") or {}
        sig = {"layout": self.tc.param_layout(b.cubin, task.entry),
               "source_sig": bd.source_signature(b.source, task.entry) if b.source else None}
        why = bd.signature_problem(base_sig, sig)
        if why:
            raise GateFail("signature", why)
        glb = self.tc.device_globals(b.cubin)
        if glb and not task.check.allow_device_globals:
            raise GateFail("signature", "the candidate keeps state in device globals "
                           f"({', '.join(glb)}): state that lives across launches lets a "
                           "timed launch differ from its checked one; the task allows none "
                           "([check] allow_device_globals). A read-only table belongs in "
                           "__constant__ memory")
        try:
            for s in task.shapes:
                launch_of(s, b.launch, task.num_sms)
        except TaskError as e:
            raise GateFail("signature", f"the candidate's launch: {e}") from None
        rec["gates"].append({"gate": "signature", "ok": True, "detail":
                             "entry parameters match the baseline" + (
                                 f"; own launch {b.launch}" if b.launch else "")})
        cand = Cand(cid, b.cubin, b.launch, b.kind, rec["note"])
        # here, so a try that fails to build or repeats one asks the server nothing
        self._storeless_refusal(task)
        refs = self._load_refs(task, state)
        fresh = self._fresh(task, cid)
        chk = self.check(task, cand, refs, state["secret"], state["verified"], reveal=reveal,
                         fresh=fresh)
        for g in chk["gates"]:
            rec["gates"].append(g)
            if not g["ok"]:
                rec.update(verdict="REFUSED", refused_by=g["gate"])
                return
        cand.out0 = {s.name: {str(o): chk["out_sha"][(s.name, 0, o)]
                              for o in task.check.outputs} for s in task.shapes}
        for (s, vi, o), sha in chk["out_sha"].items():
            lst = state["verified"].setdefault(_key(s, vi, o), [])
            if sha not in lst:
                lst.append(sha)
                del lst[:-64]
        state["cands"][str(cid)] = {"id": cid, "kind": b.kind, "sha256": b.sha256,
                                    "launch": b.launch, "resources": b.resources,
                                    "note": rec["note"], "out0": cand.out0, "ts": now(),
                                    "accepted": False}
        if b.nvcc_flags is not None:
            state["cands"][str(cid)]["nvcc_flags"] = b.nvcc_flags
        if b.unverified_schedule:
            state["cands"][str(cid)]["unverified_schedule"] = b.unverified_schedule
        if b.sched_mode:
            state["cands"][str(cid)]["sched_mode"] = b.sched_mode
        if b.verdict:
            state["cands"][str(cid)]["schedule"] = b.verdict
        self.wd.save(state)
        verdict = self._judge(task, state, rec, cand, task.timing["rounds"])
        if verdict["overall"] == "FASTER":
            top = max(verdict["speedups"].values())
            suspicious = top > task.check.suspicious_speedup
            if suspicious:
                rec["suspicious"] = {"speedup": round(top, 3),
                                     "threshold": task.check.suspicious_speedup}
                self._reverify(task, state, rec, cand, reveal)
            promote = self._caps().get("run_cubin_bench_verify") is True
            if suspicious or task.timing["confirm"] or promote:
                # The best of many tries keeps lucky noise: a win must repeat in fresh rounds (at
                # least 4 for the promotion test).
                rec["first_timing"] = rec["shapes"]
                n = min(16, 2 * task.timing["rounds"]) if suspicious else task.timing["rounds"]
                verdict = self._judge(task, state, rec, cand, max(4, n) if promote else n,
                                      again=True)
        rec["verdict"] = verdict["overall"]
        acc = verdict["overall"] == "FASTER"
        t = time.monotonic()
        entry = state["cands"][str(cid)]
        entry.update(times={s: v["cand"] for s, v in verdict["times"].items()},
                     shapes=rec["shapes"], verdict=verdict["overall"],
                     l2_prep=self.timing_note.get("l2_prep"))
        if acc:
            entry["accepted"] = True
            state["incumbent"] = cid
        rule = "every" if task.timing["accept"] == "all" else "one"
        held = "; ".join(f"{k}: {', '.join(ns)}" for k in ("SLOWER", "INCONCLUSIVE")
                         if (ns := [n for n, s in rec["shapes"].items() if s.get("call") == k]))
        rec["gates"].append({"gate": "update", "ok": acc, "wall_s": round(time.monotonic() - t, 2),
                             "detail": (f"#{cid} is the new incumbent" if acc else
                                        f"#{state['incumbent']} stays: a new incumbent must be "
                                        f"FASTER on {rule} target shape "
                                        f"({', '.join(task.targets)}) and SLOWER on no shape, "
                                        "target or not"
                                        + (f" ({held})" if held else ""))})
        rec["accepted"] = acc
        self.wd.save(state)

    def _judge(self, task, state, rec, cand: Cand, rounds: int, *, again=False) -> dict:
        """Time the incumbent, the candidate (and the baseline) and judge; a target counts
        toward FASTER only at 1 + min_gain. ``again``: the confirm gate, whose reading replaces
        the first."""
        inc = self._cand(state, state["incumbent"])
        arms = [("I", inc), ("C", cand)]
        if task.timing["baseline_arm"] and inc.id != 0:
            arms.append(("B", self._cand(state, 0)))
        t = time.monotonic()
        inc_times = (state["cands"].get(str(inc.id)) or {}).get("times") or {}
        stats = self.time(task, arms, state["secret"], rounds, self._timed_inputs(task, state),
                          probe=None if again else cand,
                          ref_us={n: v.get("mean_us") for n, v in inc_times.items()})
        note = self.timing_note
        board, clock = self.gpu.get("device_name"), self._sm_clock()
        shapes, calls, speedups, times = {}, {}, {}, {}
        base_times = state.get("baseline_times") or {}
        # Init's baseline times from another L2 prep do not compare.
        stale = l2_prep_mismatch(base_l2_prep(state), note.get("l2_prep"))
        if stale and inc.id != 0 and not task.timing["baseline_arm"]:
            line = (f"the baseline's init times were {stale}; vs_base is left out (init "
                    "again, or set [timing] baseline_arm = true)")
            _note(rec, line)
        else:
            stale = None
        for s in task.shapes:
            st = stats[s.name]
            v = rr.paired_verdict(st["I"], st["C"],
                                  quantum_ms=note["shapes"][s.name]["quantum_ms"],
                                  dithered=_dithered(note["shapes"][s.name]))
            ti, tc = _summ(st["I"]), _summ(st["C"])
            tb = _summ(st["B"]) if "B" in st else None
            sp = ti["mean_us"] / tc["mean_us"] if tc["mean_us"] else float("inf")
            base_us = tb["mean_us"] if tb else (ti["mean_us"] if inc.id == 0 else None
                                                 if stale else
                                                 (base_times.get(s.name) or {}).get("mean_us"))
            row = {"call": v["call"], "cand_us": tc["mean_us"], "inc_us": ti["mean_us"],
                   "cand_ci95_us": tc["ci95_us"], "cand_median_us": tc["median_us"],
                   "speedup": sp, "noise_us": (v.get("noise_ms") or 0.0) * 1e3,
                   "delta_us": v["delta_mean_ms"] * 1e3, "target": s.target}
            pw = (note.get("power") or {}).get(s.name) or {}
            if pw.get("C") is not None or pw.get("I") is not None:
                row["power"] = {"cand": pw.get("C"), "inc": pw.get("I")}
            if base_us:
                row["base_us"] = base_us
                row["vs_base"] = base_us / tc["mean_us"] if tc["mean_us"] else None
                row["base_from"] = "this call" if tb or inc.id == 0 else "init"
            if v.get("inconclusive"):
                row["why"] = v["inconclusive"]
            elif v.get("within_quantum") and v["call"] == "PARITY":
                row["why"] = (f"within one timer step ({v['quantum_ms'] * 1e3:.2f} us): the "
                              "timer cannot split it")
            if _dithered(note["shapes"][s.name]):
                row["dithered"] = True
            if "P+C" in st:
                row["refilled_us"] = (st["P+C"][0]["mean_ms"] - st["P"][0]["mean_ms"]) * 1e3
            gc, gi = (_gap_of(note, s.name, lab) for lab in ("C", "I"))
            if gc is not None:
                row.update(cand_kernel_us=tc["mean_us"] - gc, cand_gap_us=gc)
            if gi is not None:
                row.update(inc_kernel_us=ti["mean_us"] - gi, inc_gap_us=gi)
            ln = note["shapes"][s.name].get("launch_note")
            if ln:
                # The arms launch differently: each per-launch verdict carries its own launch cost.
                gaps = (f" (launch gaps: incumbent {gi:.2f} us, candidate {gc:.2f} us; "
                        "the verdict reads the time per launch, each arm's own gap "
                        "included)" if gc is not None and gi is not None else "")
                row["launch_note"] = ln + gaps
                _note(rec, f"shape {s.name}: {ln}{gaps}")
            k_us = row.get("cand_kernel_us")
            row.update(score.sol(task, s, k_us if k_us and k_us > 0 else tc["mean_us"], board,
                                 clock))
            shapes[s.name], calls[s.name], speedups[s.name] = row, v["call"], sp
            times[s.name] = {"cand": tc, "inc": ti}
        rec["shapes"] = shapes
        gate = "confirm" if again else "timing"
        _lost_split_notes(rec, note)
        # The gate reads the time per launch (see init).
        probe, skipped = self._probe_problem(task, stats, note, board)
        beyond, off = self._beyond_light(
            task, {s.name: times[s.name]["cand"]["mean_us"] for s in task.shapes}, board, clock)
        for line in skipped + [off]:
            _note(rec, line)
        beyond = probe or beyond
        if beyond:
            raise GateFail(gate, beyond)
        tg = task.targets
        gain = 1.0 + float(task.timing["min_gain"])
        unverified = list(note.get("unverified") or [])
        for n, sn in (note.get("shapes") or {}).items():
            if sn.get("unchecked"):
                unverified.append(f"shape {n}: the server did not check every timed launch "
                                  f"({'; '.join(sn['unchecked'])}): no promotion there")
        promo = {}
        if again and note.get("verify"):
            # On the confirm rounds the promotion test, not climb's verdict, decides each target.
            for n in tg:
                q = note["shapes"][n]["quantum_ms"]
                # Dithered rounds resolve below the step: the task's gain.
                bar = (gain if _dithered(note["shapes"][n]) else
                       _resolvable(gain, q, _summ(stats[n]["I"])["mean_us"] / 1e3))
                clk = rr.clock_guard(stats[n]["I"], stats[n]["C"])
                if note.get("clock") and not clk.get("available"):
                    # Advertised, but no sample came back: say so.
                    unverified.append(f"shape {n}: {clk.get('why') or 'no clock sample'}: "
                                      "the clock guard could not compare the arms")
                pguards = {"clock": clk, "contention": note.get("contention") or {}}
                rows, pdither = (stats[n], note["shapes"][n].get("dither"))
                if note["shapes"][n].get("promote_rows"):
                    # Dithered: rounds no summary had to clean (or the medians); a tail the fence
                    # took from the candidate alone is charged to it.
                    rows, pdither = note["shapes"][n]["promote_rows"]
                    rows, charge = pd.charge_tail(rows, note["shapes"][n].get("raw_rows")
                                                  or {}, "I", "C")
                    if charge:
                        shapes[n]["tail_charge_us"] = charge * 1e3
                    if pdither.get("ok") is not True:
                        bar = _resolvable(gain, q, _summ(stats[n]["I"])["mean_us"] / 1e3)
                    pguards["clock"] = rr.clock_guard(rows["I"], rows["C"])
                p = rr.promote_verdict(
                    rows["I"], rows["C"], min_speedup=bar, quantum_ms=q,
                    guards=pguards, checked=note["shapes"][n]["checked"],
                    dither=pdither)
                promo[n] = p
                shapes[n]["promote"] = {k: p.get(k) for k in (
                    "promote", "min_speedup", "lower_bound", "lower_bound_timer_adjusted",
                    "why") if k in p}
                if bar > gain:
                    shapes[n]["promote"]["why"] = (
                        f"{p.get('why')} (the minimum is raised from {gain:.4g}x to "
                        f"{bar:.4g}x: a {q * 1e3:.2f} us timer step per launch resolves no "
                        "smaller win here)")
            shapes_launch = {n: sn.get("launches") for n, sn in note["shapes"].items()}
            if any(v is not None for v in shapes_launch.values()):
                rec["launches_per_sample"] = shapes_launch
        if unverified:
            rec["unverified"] = list(dict.fromkeys((rec.get("unverified") or []) + unverified))
        wins = {n: calls[n] == "FASTER" and speedups[n] >= gain
                and (n not in promo or promo[n].get("promote") is True) for n in tg}
        held = [f"{n}: {promo[n].get('why')}" for n in tg
                if calls[n] == "FASTER" and n in promo and promo[n].get("promote") is not True]
        if any("timer" in h for h in held) and all(
                sn.get("launches") is None and not _dithered(sn)
                for sn in note["shapes"].values()):
            held.append("a short shape needs chained launches: [task.timing] l2_start = \"none\" "
                        "chains them on a server with run_cubin_bench_launches")
        if any(c == "SLOWER" for c in calls.values()):
            overall = "SLOWER"
        elif any(c == "INCONCLUSIVE" for c in calls.values()):
            overall = "INCONCLUSIVE"
        elif (all if task.timing["accept"] == "all" else any)(wins.values()):
            overall = "FASTER"
        else:
            overall = "PARITY"
        small = [n for n in tg if calls[n] == "FASTER" and speedups[n] < gain]
        # The gate passes when the timing could be judged; the verdict feeds the update gate.
        rec["gates"].append({"gate": gate, "ok": True, "verdict": overall,
                             "wall_s": round(time.monotonic() - t, 2),
                             "detail": f"{overall} vs #{inc.id} ({rounds} interleaved rounds"
                                       + (" as {rounds} short rounds of {benchtime_s:g} s"
                                          .format(**note["short_rounds"])
                                          if note.get("short_rounds") else "")
                                       + ("; fresh rounds after a first FASTER" if again else "")
                                       + "; " + ", ".join(f"{n} {c}" for n, c in calls.items())
                                       + ")" + (f"; below the {gain - 1:.1%} minimum gain: "
                                                + ", ".join(small) if small else "")
                                       + ("; not promoted: " + "; ".join(held) if held else "")})
        return {"overall": overall, "speedups": speedups, "times": times}

    def _reverify(self, task, state, rec, cand: Cand, reveal: bool) -> None:
        secret = secrets.token_hex(16)
        self.echo(f"kbox climb: a {rec['suspicious']['speedup']:.2f}x speedup is above "
                  f"{task.check.suspicious_speedup:g}x: re-verifying on fresh hidden inputs")
        refs = self._host_refs(task, secret)
        chk = self.check(task, cand, refs, secret, {}, reveal=reveal, new_refs=True)
        for g in chk["gates"]:
            if not g["ok"]:
                raise GateFail("reverify", f"fresh inputs: {g['gate']}: {g['detail']}")
        rec["gates"].append({"gate": "reverify", "ok": True, "wall_s": chk["gates"][0]["wall_s"],
                             "detail": "correctness, poison and determinism hold on freshly "
                                       "drawn hidden inputs"})


ALLOW_UNVERIFIED = "--allow-unverified"


def marked_cands(state: dict, ids) -> str:
    out = []
    for i in dict.fromkeys(ids):
        u = (state["cands"].get(str(i)) or {}).get("unverified_schedule")
        if u:
            role = "the incumbent" if i == state.get("incumbent") else "the baseline"
            out.append(f"{role} #{i} carries an UNVERIFIED schedule "
                       f"({', '.join(u.get('kinds') or [str(u.get('kind'))])})")
    return "; ".join(out)


def schedule_gate(rec: dict, b, allow: bool, *, what: str = "") -> None:
    """Gate 2: a build whose schedule nobody verified against the floors is refused before the
    GPU unless ``allow``; then it runs every other gate, marked not guaranteed. A ``.cu``
    without ``__sass__`` ships ptxas's schedule: no row."""
    u = b.unverified_schedule
    if u is None:
        if b.kind != "cu":
            rec["gates"].append({"gate": "schedule", "ok": True, "detail": (
                "the verdict store: %s" % (b.verdict or {}).get("line", "verified"))
                + (f" (mode {b.sched_mode})" if b.sched_mode else "")})
        return
    rec["unverified_schedule"] = u
    if not allow:
        fix = "fix the rows below, or " if u.get("deps") or u.get("changes") or u.get("contract") else ""
        raise GateFail("schedule", f"{what}{bd.marker_summary(u, head=True)}; not run: "
                       f"{fix}{ALLOW_UNVERIFIED} times it, marked UNVERIFIED (not "
                       f"guaranteed). {u.get('reason') or ''}".rstrip())
    rec["gates"].append({"gate": "schedule", "ok": True, "detail":
                         f"{what}{bd.marker_summary(u, head=True)}; run under "
                         f"{ALLOW_UNVERIFIED}: marked UNVERIFIED, not guaranteed. "
                         f"{u.get('reason') or ''}".rstrip()})


def _duplicate(state: dict, sha: str, launch: dict, again: bool) -> tuple:
    """``(duplicate_of, again_of)``: the verified candidate with the same cubin and launch,
    incumbent first, unless ``again`` asks to re-time a non-incumbent."""
    same = sorted((int(k) for k, c in state["cands"].items()
                   if c.get("verdict") and c["sha256"] == sha
                   and (c.get("launch") or {}) == launch),
                  key=lambda i: (i != state["incumbent"], i))
    if not same:
        return None, None
    if again and same[0] != state["incumbent"]:
        return None, same[-1]
    return same[0], None


def _note(rec: dict, line: str | None) -> None:
    """Add ``line`` to the record's notes once: a confirm re-times on the same record."""
    if line and line not in rec.setdefault("notes", []):
        rec["notes"].append(line)


def _lost_split_notes(rec: dict, note: dict) -> None:
    for n, sn in (note.get("shapes") or {}).items():
        if sn.get("launch_error"):
            _note(rec, f"shape {n}: launch gap not measured ({sn['launch_error']}): SOL reads "
                  "the time per launch")


def base_l2_prep(state: dict):
    """The L2 prep the init baseline times came from; older states predate the echo."""
    return state.get("l2_prep", L2_PREP_BEFORE_ECHO)


def cand_l2_prep(entry: dict):
    return entry.get("l2_prep", L2_PREP_BEFORE_ECHO)


def _file_sha256(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def _build_detail(b) -> str:
    r = b.resources
    bits = [f"{b.kind} {b.sha256[:10]}", f"{b.seconds:.1f}s"]
    if b.math:
        bits.append(f"math {b.math['mode']}")
    if "regs" in r:
        bits.append(f"{r['regs']} regs")
    if r.get("spill_st") or r.get("spill_ld"):
        bits.append(f"SPILLS {r['spill_st']}B st/{r['spill_ld']}B ld")
    if r.get("smem"):
        bits.append(f"{r['smem']}B smem")
    return ", ".join(bits)
