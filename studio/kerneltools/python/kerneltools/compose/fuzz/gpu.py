"""The GPU half of the composer's fuzzer: run each case's reference and its composed kernel through the KernelBox
boundary (``rsi_core.mcp``: the boundary the GPU tier names, or KBOX_MCP_URL and KBOX_MCP_TOKEN_FILE) on the same
seeded arena, and compare the arenas bit for bit.

``python -m kerneltools.compose.fuzz.gpu OUT.jsonl CASE_DIR...`` appends one line per case to OUT.jsonl, and
refuses a case whose ``result.json`` (run.case) does not say it composed. Each case is two items of a
``run_cubin_batch`` call, the reference and the composed kernel, and KernelBox runs each twice from the seeded arena
(``repeat``), so a kernel that differs from itself shows. The outcomes:

- ``same``: the composed kernel left the reference's bytes, both times.
- ``differs``: it left other bytes (``diff``: the first differing words of each region), so the composer
  verified a wrong kernel.
- ``unstable``: it differs from itself: a race of the case's that the reference's timing hid, or the composer's.
- ``failed``: its run failed (a trap, or still running after ``EVAL_S``), in KernelBox's words.
- ``toolchain``: it differs, failed or is unstable, and a template unit of the case, built two ways by nvcc (as
  the composer reads it, and its twin with the reference's flags, run.build), leaves two results on the case's
  arena, so ptxas compiled one source into two kernels that disagree, and the composer, which copies the first,
  is not to blame (``composed_outcome``: what the composed kernel did; ``templates``: each unit's verdict).
- ``invalid``: the reference failed, differs from itself, or left a region a call writes (launch.json ``runs``,
  gen.runs) as seeded, so a component never ran: the generator's bug, never the composer's.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import zlib

from rsi_core import mcp

EVAL_S = 5.0           # a case's kernels run in microseconds; one still running after this hangs
CASES_PER_CALL = 8     # two items a case, each carrying its arena (at most about 1 MB) both ways
PLAN = ("recs", "queue", "wrecs", "wqueue", "init", "nthreads")   # gen.py's fz_plan after its base pointer
SUSPECT = ("differs", "failed", "unstable")    # what blames the composer, unless the case's toolchain disagrees


def _load(case: str) -> dict:
    result = os.path.join(case, "result.json")
    outcome = json.load(open(result)).get("outcome") if os.path.exists(result) else "no result.json"
    if outcome != "composed":
        raise ValueError(f"{case} did not compose ({outcome}), so it has no composed kernel to run")
    return {"case": case, "launch": json.load(open(os.path.join(case, "launch.json"))),
            "arena": open(os.path.join(case, "arena.bin"), "rb").read()}


def _kernel(x: dict, cubin: str, name: str) -> dict:
    return {"cubin": open(os.path.join(x["case"], cubin), "rb").read(), "name": name}


def _item(x: dict, kernel: dict) -> dict:
    """One kernel on the case's arena: fz_plan's base pointer is the arena and its words the launch's."""
    launch, arena = x["launch"], x["arena"]
    params = [{"ptr": "output", "idx": 0}] + [{"scalar": "uint32", "value": launch[k]} for k in PLAN]
    return {"cubins": [base64.b64encode(kernel["cubin"]).decode()], "func_names": [kernel["name"]],
            "n": 1, "plan": {"steps": [{"kernel": 0, "grid": [launch["grid"], 1, 1], "block": [launch["block"], 1, 1],
                                        "smem": launch["smem"], "params": params, "clear_outputs": False}]},
            "outputs": [{"spec": f"uint8;n={len(arena)}",
                         "seed": {"data_b64": base64.b64encode(zlib.compress(arena)).decode(), "encoding": "zlib+b64"},
                         "return": {"mode": "inline", "max_bytes": len(arena)}}],
            "eval_timeout_s": EVAL_S, "repeat": {"runs": 2, "outputs": [0]}}


def _side(x: dict, kernel: dict, res) -> dict:
    """``{"error"}``, or ``{"bytes", "stable"}`` once the result's echoes show it ran what was sent."""
    res = res.get("result", res) if isinstance(res, dict) else {"error": repr(res)}
    if not res.get("ok") or res.get("error"):
        return {"error": str(res.get("error") or "not ok")[:2000]}
    out, rep = res["outputs"][0], res.get("repeat") or {}
    raw = base64.b64decode(out["data"])
    raw = zlib.decompress(raw) if out.get("encoding", "").startswith("zlib") else raw
    sent = [hashlib.sha256(kernel["cubin"]).hexdigest()]
    if rep.get("runs") != 2 or [k.get("cubin_sha256") for k in res.get("kernels") or []] != sent \
            or len(raw) != len(x["arena"]) or hashlib.sha256(raw).hexdigest() != out.get("sha256"):
        raise RuntimeError(f"{x['case']} {kernel['name']}: KernelBox's result does not echo the request: "
                           f"{json.dumps({k: res.get(k) for k in ('repeat', 'kernels')})[:1000]}")
    return {"bytes": raw, "stable": rep.get("stable") is True, "unstable_words": rep.get("unstable_words")}


def judge(x: dict, ref: dict, shell: dict) -> dict:
    """The case's outcome from its two kernels' results."""
    launch, arena = x["launch"], x["arena"]
    if "error" in ref or not ref["stable"]:
        return {"outcome": "invalid", "why": ref.get("error") or "the reference differs from itself"}
    regions = launch["regions"]
    silent = [n for n in launch["runs"] if _span(ref["bytes"], regions[n]) == _span(arena, regions[n])]
    changed = sum(arena[k:k + 4] != ref["bytes"][k:k + 4] for k in range(0, len(arena), 4))
    row = {"changed": changed}
    if silent or not changed:
        return {**row, "outcome": "invalid", "why": f"the reference left {silent or 'the whole arena'} as seeded"}
    if "error" in shell:
        return {**row, "outcome": "failed", "why": shell["error"]}
    if not shell["stable"]:
        return {**row, "outcome": "unstable", "unstable_words": shell["unstable_words"]}
    if shell["bytes"] != ref["bytes"]:
        return {**row, "outcome": "differs", "diff": diff(launch, ref["bytes"], shell["bytes"])}
    return {**row, "outcome": "same"}


def toolchain(x: dict, row: dict, units: dict) -> dict:
    """``row`` with each template unit's verdict (``units``: unit -> its two builds' results, as the composer reads
    it and its twin), and the outcome ``toolchain`` when a unit's builds disagree: both ran stable and left other
    bytes, or only one of them ran. A unit whose builds both failed, or one of which differs from itself, tells
    nothing, so it keeps the row's outcome."""
    verdicts = {}
    for unit, (whole, twin) in units.items():
        if "error" in whole or "error" in twin:
            failed = [f"{who}: {s['error']}" for who, s in (("unit", whole), ("twin", twin)) if "error" in s]
            verdicts[unit] = {"verdict": "unknown" if len(failed) == 2 else "disagree", "why": "; ".join(failed)}
        elif not (whole["stable"] and twin["stable"]):
            verdicts[unit] = {"verdict": "unknown", "why": "a build differs from itself"}
        elif whole["bytes"] != twin["bytes"]:
            verdicts[unit] = {"verdict": "disagree", "diff": diff(x["launch"], twin["bytes"], whole["bytes"])}
        else:
            verdicts[unit] = {"verdict": "agree"}
    out = {**row, "templates": verdicts}
    if any(v["verdict"] == "disagree" for v in verdicts.values()):
        out.update(outcome="toolchain", composed_outcome=row["outcome"])
    return out


def _span(data: bytes, region) -> bytes:
    off, size = region
    return data[off:off + size]


def diff(launch, want: bytes, have: bytes, most: int = 6) -> list:
    """The regions where ``have`` differs from ``want``: each with its differing words and the first few."""
    out = []
    for name, (off, size) in sorted(launch["regions"].items(), key=lambda kv: kv[1][0]):
        a, b = want[off:off + size], have[off:off + size]
        if a == b:
            continue
        words = [k for k in range(0, size, 4) if a[k:k + 4] != b[k:k + 4]]
        out.append({"region": name, "words": len(words),
                    "first": [[k // 4, a[k:k + 4][::-1].hex(), b[k:k + 4][::-1].hex()] for k in words[:most]]})
    return out


def served_arch() -> str | None:
    """The sm_arch of the GPU a batch that names none runs on: the boundary's ``gpu_catalog`` default. The cases
    are built for sm_100a, which no other card loads."""
    cat = mcp.call("gpu_catalog", {}, timeout_s=60)
    return next((g.get("sm_arch") for g in cat.get("gpus") or [] if g.get("gpu_type") == cat.get("default_gpu_type")),
                None)


def _batch(runs: list[tuple[dict, dict]]) -> list[dict]:
    """Each ``(case, kernel)`` run on its case's arena, two cases' worth to a run_cubin_batch call; each one's
    ``_side``."""
    out, per = [], 2 * CASES_PER_CALL
    for i in range(0, len(runs), per):
        part = runs[i:i + per]
        got = mcp.call("run_cubin_batch", {"items": [_item(x, k) for x, k in part], "session": False}, timeout_s=600)
        results = got.get("results")
        if not isinstance(results, list) or len(results) != len(part):
            raise RuntimeError(f"run_cubin_batch answered {json.dumps(got)[:2000]}")
        out += [_side(x, k, res) for (x, k), res in zip(part, results)]
    return out


def run(out_path: str, cases: list[str]) -> list[dict]:
    """Run ``cases`` (directories holding launch.json, arena.bin, both kernels' cubins and each template unit's
    two), a few to a call, append each one's line to ``out_path`` as its calls answer, and return the lines."""
    rows = []
    for i in range(0, len(cases), CASES_PER_CALL):
        xs = [_load(case) for case in cases[i:i + CASES_PER_CALL]]
        got = _batch([(x, _kernel(x, x["launch"][side]["cubin"], x["launch"][side]["kernel"]))
                      for x in xs for side in ("ref", "shell")])
        judged = [judge(x, got[2 * k], got[2 * k + 1]) for k, x in enumerate(xs)]
        # a case that blames the composer: does each of its template units, built two ways, agree with itself?
        checks = [(k, t) for k, row in enumerate(judged) if row["outcome"] in SUSPECT
                  for t in xs[k]["launch"].get("templates", [])]
        twins = _batch([(xs[k], _kernel(xs[k], t[build], t["kernel"])) for k, t in checks
                        for build in ("cubin", "twin")])
        with open(out_path, "a") as out:
            for k, x in enumerate(xs):
                units = {t["unit"]: (twins[2 * j], twins[2 * j + 1]) for j, (of, t) in enumerate(checks) if of == k}
                row = {"case": x["case"], **(toolchain(x, judged[k], units) if units else judged[k])}
                out.write(json.dumps(row) + "\n")
                rows.append(row)
    return rows


if __name__ == "__main__":
    for row in run(sys.argv[1], sys.argv[2:]):
        print(row["case"], row["outcome"], row.get("why", ""), [(d["region"], d["words"]) for d in row.get("diff", [])],
              {unit: v["verdict"] for unit, v in row.get("templates", {}).items()})
