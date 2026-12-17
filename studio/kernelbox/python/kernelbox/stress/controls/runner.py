"""``python -m kernelbox.stress controls [--json OUT]``: build the controls from source and
validate each; exit 0 only when every positive control fails and the negative passes. The
candidate builds ``--mode exact`` (pinned below-contract spans); the reference drops spans,
builds ``nvidia_mimicry`` and is made ultrasafe."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile

from kernelbox import remote_run as rr
from .. import plan as pl
from .. import shapes as sh
from .. import ultrasafe as us
from .. import validate as va

HERE = os.path.dirname(os.path.abspath(__file__))


def _lineinfo_split(*args):
    """``lineinfo-split inline-sass`` in a subprocess: a __sass__ kernel
    never builds through NVRTC. The CLI is found through KernelBox's one
    KernelScope seam (_kscope_cli), like every other verb that runs it, so
    KSCOPE_INLINE_SASS_CLI and the venv's console script apply here too.
    When nothing resolves, its InlineSassError (a RuntimeError) names the
    override, and the control is recorded as NOT_BUILT with those words."""
    from kernelbox._kscope_cli import run_kscope_cli
    return run_kscope_cli(
        ["inline-sass", *args],
        runner=lambda cmd, *, env, timeout: subprocess.run(
            cmd, capture_output=True, text=True, env=env))


def _strip_spans(src: str) -> str:
    out = [re.sub(r"\{[^}]*\}\s*", "", ln, count=1) if ln.lstrip().startswith("{") else ln
           for ln in src.splitlines()]
    return "\n".join(out).replace("sched(exact)", "sched(nvidia_mimicry)")


def _build(name, kernel, wd, arch="sm_120a", edit=None):
    """-> ``(cand_bytes, ref_bytes, note)``."""
    src = os.path.join(HERE, name + ".cu")
    cand = os.path.join(wd, name + "_cand.cubin")
    r = _lineinfo_split(src, "--arch", arch, "--mode", "exact", "-o", cand,
                        "--json", cand + ".json")
    if r.returncode != 0:
        raise RuntimeError("candidate build of %s refused: %s" % (name, (r.stdout + r.stderr)[-300:]))
    ref_src = os.path.join(wd, name + "_ref.cu")
    with open(src) as f:
        open(ref_src, "w").write(_strip_spans(f.read()))
    ref = os.path.join(wd, name + "_ref.cubin")
    r = _lineinfo_split(ref_src, "--arch", arch, "--mode", "nvidia_mimicry", "-o", ref,
                        "--json", ref + ".json")
    note = ""
    if r.returncode != 0:
        # nvidia_mimicry refused (a spanless block): fall back to the
        # byte-equal ptxas build and say so.
        note = "nvidia_mimicry reference refused; fell back to ptxas"
        raise RuntimeError("reference build of %s refused: %s (no ptxas fallback wired for this "
                           "control)" % (name, (r.stdout + r.stderr)[-200:]))
    with open(ref, "rb") as f:
        ref_bytes = f.read()
    ref_us = us.ultrasafe(ref_bytes, kernel, verify=True)
    if edit:
        cand = _control_edit(cand, kernel, edit)
        note = "candidate = exact build + kbox sass control %s on the %s row (--allow-hazard)" % (
            " ".join(edit["args"]), edit["match"])
    with open(cand, "rb") as f:
        cand_bytes = f.read()
    return cand_bytes, ref_us, note


def _control_edit(cubin, kernel, edit):
    """``kbox sass control <row> <args> --allow-hazard`` on the row matching ``edit['match']``:
    a hazard inline SASS always refuses is reachable only this way, as the audit built it."""
    from rsi_core import nvdisasm as nvd
    rows = nvd.kernels(nvd.disasm(cubin, "-c", "-hex")).get(kernel) or []
    hits = [i for i, (_w, t) in enumerate(rows) if edit["match"] in t]
    if len(hits) != 1:
        raise RuntimeError("control edit: %d rows match %r" % (len(hits), edit["match"]))
    out = cubin[:-len(".cubin")] + "_hz.cubin"
    r = subprocess.run([sys.executable, "-m", "kernelbox.sassedit", "control", cubin, str(hits[0]),
                        "--kernel", kernel, *edit["args"], "--allow-hazard", "-o", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("kbox sass control refused: %s" % (r.stdout + r.stderr)[-300:])
    return out


def _variant(args_spec, grid, block):
    def make_item(cubin_bytes, func_name, smem_dyn):
        fields, _ = rr.target_fields(bytes(cubin_bytes), kernel=func_name)
        launch = rr.launch_from_args_spec(args_spec, grid=grid, block=block, smem=int(smem_dyn))
        return rr.make_item(fields, launch), launch["meta"]
    return make_item


def _controls():
    """The control table. ``args`` is a kbox args spec sized to the grid."""
    g16 = 2256  # 188*12: chain16 at full occupancy
    return [
        {"name": "c6k", "kernel": "c6k_auto", "kind": "positive", "expect": "FAILED",
         "edit": {"match": "STG.E.128", "args": ["--rd-barrier", "7", "--stall", "1"]},
         "grid": [376, 1, 1], "block": [1024, 1, 1], "launches": 500,
         "args": [{"kind": "buffer", "elem": "f32", "count": 376 * 1024, "init": "randn", "seed": 7},
                  {"kind": "buffer", "elem": "f32", "count": 4 * 376 * 1024, "init": "zero"},
                  {"kind": "buffer", "elem": "f32", "count": 16 * 376 * 1024, "init": "zero"}]},
        {"name": "c7", "kernel": "c7_pin", "kind": "positive", "expect": "FAILED",
         "grid": [188, 1, 1], "block": [32, 1, 1], "launches": 500,
         "args": [{"kind": "buffer", "elem": "f32", "count": 188 * 32, "init": "randn", "seed": 3},
                  {"kind": "buffer", "elem": "f32", "count": 188 * 32, "init": "zero"}]},
        {"name": "chainf16", "kernel": "chainf16", "kind": "positive", "expect": "FAILED",
         "grid": [188, 1, 1], "block": [128, 1, 1], "launches": 500,
         "args": [{"kind": "buffer", "elem": "f32", "count": 188 * 128, "init": "randn", "seed": 5},
                  {"kind": "buffer", "elem": "i32", "count": 2 * 188 * 128, "init": "zero"}]},
        {"name": "chain16", "kernel": "chain", "kind": "negative", "expect": "clean",
         "grid": [g16, 1, 1], "block": [128, 1, 1], "launches": 2000,
         "args": [{"kind": "buffer", "elem": "f16", "count": 8192, "init": "randn", "seed": 1},
                  {"kind": "buffer", "elem": "f16", "count": 4096, "init": "randn", "seed": 2},
                  {"kind": "buffer", "elem": "f32", "count": g16 * 128 * 4, "init": "zero"},
                  {"kind": "scalar", "ctype": "i32", "value": 64}]},
    ]


def _as_expected(c, rec):
    """A positive control must fail on a real wrong or unstable word, not a refusal; a negative
    must be clean everywhere. -> ``(ok, unproven_shape_names)``."""
    real_bad = any((s.get("wrong") or s.get("unstable")) for s in rec["shapes"].values())
    unproven = [k for k, s in rec["shapes"].items() if s.get("diagnosis")]
    if c["kind"] == "positive":
        return rec["verdict"] == "FAILED" and real_bad, unproven
    return rec["verdict"] == "clean", unproven


def run_controls(boundary=None, arch="sm_120a", *, wd=None, launches_override=None):
    remote = rr.Remote(boundary, prog="kbox stress controls", whole_step=False)
    own_wd = wd is None
    wd = wd or tempfile.mkdtemp(prefix="kbox_stress_controls_")
    results = []
    try:
        remote.preflight()
        num_sms = pl.served_num_sms(remote.call("gpu_catalog", {}), arch) or 188
        for c in _controls():
            try:
                cand, ref, note = _build(c["name"], c["kernel"], wd, arch, c.get("edit"))
            except (RuntimeError, ValueError) as e:
                # An unbuilt control proves nothing: record it and fail the run.
                results.append({"name": c["name"], "kind": c["kind"], "verdict": "NOT_BUILT",
                                "expected": c["expect"], "as_expected": False, "caught_by": [],
                                "unproven_shapes": [], "why": str(e)[-300:], "note": "",
                                "shapes": {}, "gpu": None, "cost": None})
                continue
            block_threads = math.prod(c["block"])
            cell = pl.cell_resources(cand, c["kernel"])
            shape_plan = sh.plan_shapes(block_threads, c["grid"], cell["regcount"],
                                        cell["smem_static"], 0, num_sms, arch)
            variant = _variant(c["args"], c["grid"], c["block"])
            n = launches_override or c["launches"]
            rec = va.validate(remote, [variant], candidate=cand, candidate_kernel=c["kernel"],
                              candidate_posture=("below_contract" if c["kind"] == "positive"
                                                 else "exact"),
                              reference=ref, reference_kernel=c["kernel"],
                              reference_posture="ultrasafe",
                              below_contract=(c["kind"] == "positive"), shape_plan=shape_plan,
                              launches_per_shape=n, census=True)
            caught = sorted(k for k, s in rec["shapes"].items()
                            if s.get("wrong") or s.get("unstable"))
            passed, unproven = _as_expected(c, rec)
            results.append({"name": c["name"], "kind": c["kind"], "verdict": rec["verdict"],
                            "expected": c["expect"], "as_expected": passed, "caught_by": caught,
                            "unproven_shapes": unproven, "why": rec["why"], "note": note,
                            "shapes": {k: {kk: s.get(kk) for kk in
                                           ("ctas_per_sm", "warps_per_smsp", "launches", "wrong",
                                            "unstable", "proven_launches", "diagnosis", "census")}
                                       for k, s in rec["shapes"].items()},
                            "gpu": rec["gpu"], "cost": rec["cost"]})
    finally:
        remote.close()
        if own_wd:
            import shutil
            shutil.rmtree(wd, ignore_errors=True)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kernelbox.stress controls")
    ap.add_argument("--boundary")
    ap.add_argument("--arch", default="sm_120a")
    ap.add_argument("--launches", type=int, help="override launches per shape (all controls)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        results = run_controls(a.boundary, a.arch, launches_override=a.launches)
    except (rr.RemoteRunError, va.StressError, RuntimeError, ValueError) as e:
        print("controls: %s" % e, file=sys.stderr)
        return 2
    ok = True
    for r in results:
        line = "%-9s %-8s verdict=%-8s expected=%-8s %s" % (
            r["name"], r["kind"], r["verdict"], r["expected"],
            "OK" if r["as_expected"] else "!! NOT AS EXPECTED")
        if r["kind"] == "positive":
            line += "  caught_by=%s" % (r["caught_by"] or "NONE")
        elif r["unproven_shapes"]:
            line += "  overlap-unproven=%s (no verified overlap with noise)" % r["unproven_shapes"]
        print(line)
        if r["why"]:
            print("    why: %s" % r["why"][:160])
        ok = ok and r["as_expected"]
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1, default=str)
        print("controls record -> %s" % a.json, file=sys.stderr)
    print("controls: %s" % ("PASS (every positive caught, negative clean)" if ok
                            else "FAIL (a control was not as expected)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
