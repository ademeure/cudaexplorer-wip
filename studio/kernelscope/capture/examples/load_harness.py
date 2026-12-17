"""A KernelBox ``run_harness`` test file for the loader examples (the GPU end-to-end check).

Pass this file as ``test_source`` and stage, as ``files``, the example programs
(``load_vadd_triton.py``, ``load_vadd_cute.py``), ``driver_images.py``, every
``kscope_capture/**.py`` file and the load directory ``kscope_load/<entry>/{manifest.json,
edited.cubin}`` that ``kscope-capture pull`` or the ``load_export`` op gives. ``init_once()``
runs each program three times, each in its own process:

* ``built``: as built;
* ``loaded``: under ``python -m kscope_capture run --load kscope_load``;
* ``changed``: the same, with ``--changed`` (other code under the kernel's name).

The programs are the Triton example, the CuTe DSL example, and the CuTe DSL example compiled as
a TVM FFI function (``--tvm-ffi``), which runs when ``tvm_ffi`` imports here and is reported as
skipped otherwise. It prints one compact JSON line per run, then, last, one summary line per
program (its verdict and what each run ran) and ``{"loader_e2e": "pass"}`` or ``"FAIL"``.
KernelBox keeps only the console's last 3 KiB, so the summaries come last and are kept short.

The proof of what ran is the driver's own record (``driver_images.py``, through CUPTI): the
images the driver loaded, and the cubin each launch ran among those loaded in its context when
it happened. A program passes when:

* ``built`` matches the torch reference, reports the cubin it built, and every launch of the
  kernel ran that cubin;
* ``loaded`` matches the torch reference, built the same cubin, the loader says it loaded the
  edit, every launch of the kernel ran the edit of an entry of the program's DSL, no launch at
  all ran the built cubin, and the driver never loaded it;
* in both, the GPU is the SM the edit was built for, every launch's kernel is named, every
  launch of the kernel succeeded and its cubin is known, and no launch ran kernels the record
  cannot attribute (a CUDA graph's, a multi-device cooperative launch's); the built run never
  loaded the edit;
* the edit is not the built cubin, and ``changed`` is refused with ``LoadMismatch``.

A launch of another named kernel whose cubin is not known (torch's own, say) does not fail a
run, because it cannot have run the edited kernel's code: it is counted as ``other_launches``.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
#: (label, the program and its arguments, its DSL, the module it needs)
PROGRAMS = [("load_vadd_triton", ["load_vadd_triton.py"], "triton", None),
            ("load_vadd_cute", ["load_vadd_cute.py"], "cutedsl", None),
            ("load_vadd_cute_tvm_ffi", ["load_vadd_cute.py", "--tvm-ffi"], "cutedsl", "tvm_ffi")]
LOAD_DIR = "kscope_load"
#: seconds one program run may take: the nine runs share the GPU task's budget (about 285 s on a
#: 300 s task), so a run that hangs must leave time for the others
RUN_TIMEOUT_S = 75
SHA256 = re.compile(r"[0-9a-f]{64}")
GOOD = []


def entries(root: str) -> list[dict]:
    """``[{dsl, edited, symbols, sm}]``: each entry of the staged load directory."""
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        try:
            with open(os.path.join(root, name, "manifest.json")) as fh:
                m = json.load(fh)
            out.append({"dsl": m["dsl"], "edited": m["edited"]["sha256"],
                        "symbols": [k["symbol"] for k in m["base"]["kernels"]],
                        "sm": m["base"]["sm"]})
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return out


def _run(args: list) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        p for p in (HERE, os.environ.get("PYTHONPATH")) if p))
    try:
        r = subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True,
                           text=True, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else e.stderr or ""
        tail = [f"timed out after {RUN_TIMEOUT_S} s", *err.strip().splitlines()[-2:]]
        return {"exit": None, "refused": False, "said_loaded": False, "stderr_tail": tail}
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("{")), None)
    rec = json.loads(line) if line else {}
    rec["exit"] = r.returncode
    rec["refused"] = "LoadMismatch" in r.stderr
    rec["said_loaded"] = "loaded the edited cubin" in r.stderr
    if not line or r.returncode:
        rec["stderr_tail"] = r.stderr.strip().splitlines()[-2:]
    return rec


def launches_of(rec: dict) -> tuple[list, str | None]:
    """The driver's record of each launch in a run, or why there is none."""
    di = rec.get("driver_images")
    if not isinstance(di, dict):
        return [], "the program reported no driver record"
    if di.get("error"):
        return [], f"no driver record: {di['error']}"
    if di.get("errors"):
        return [], f"the driver record failed: {di['errors'][:2]}"
    return [la for la in di.get("launches") or () if isinstance(la, dict)], None


def verdict(dsl: str, runs: dict, staged: list) -> list[str]:
    """Why a program's three runs do not prove the swap (empty when they do). ``staged`` is
    :func:`entries`'s list."""
    why = []
    mine = [e for e in staged if e["dsl"] == dsl]
    if not mine:
        why.append(f"the load directory holds no {dsl} entry")
    edited = {e["edited"] for e in mine}
    symbols = {s for e in mine for s in e["symbols"]}
    b, ld, ch = runs["built"], runs["loaded"], runs["changed"]
    for tag, rec in (("built", b), ("loaded", ld)):
        if rec.get("ok") is not True or rec.get("exit") != 0:
            why.append(f"the {tag} run failed (ok {rec.get('ok')}, exit {rec.get('exit')})")
    built = b.get("built_cubin_sha256")
    if not (isinstance(built, str) and SHA256.fullmatch(built)):
        why.append("built run: the program did not report the cubin it built "
                   f"({b.get('built_cubin_error', built)})")
        built = None
    elif ld.get("built_cubin_sha256") != built:
        why.append("loaded run: the program built another cubin than the built run did")
    if built is not None and built in edited:
        why.append("the edit is the built cubin: loading it changes nothing")
    sms = sorted({e.get("sm") for e in mine})
    for tag, rec, want, wrong, what in (("built", b, {built} - {None}, edited, "the built cubin"),
                                        ("loaded", ld, edited, {built} - {None}, "the edit")):
        if mine and [rec.get("arch")] != [f"sm_{sm}" for sm in sms]:
            why.append(f"{tag} run: the GPU is {rec.get('arch')}, the edit is built for "
                       f"{', '.join(f'sm_{sm}' for sm in sms)}")
        every, err = launches_of(rec)
        if err:
            why.append(f"{tag} run: {err}")
            continue
        ran = [la for la in every if la.get("name") in symbols]
        if not ran:
            why.append(f"{tag} run: the driver saw no launch of {sorted(symbols) or 'the kernel'}")
        images = (rec.get("driver_images") or {}).get("loaded") or []
        if any(sha in image for image in images for sha in wrong):
            why.append(f"{tag} run: the driver loaded "
                       f"{'the built cubin' if tag == 'loaded' else 'the edit'}")
        for la in every:
            name, cubin = la.get("name"), la.get("cubin")
            if la.get("unattributable"):
                why.append(f"{tag} run: {la.get('why')}")
            elif name in symbols and la.get("result") not in (0, None):
                why.append(f"{tag} run: {la.get('count')} launch(es) of {name} failed with CUDA "
                           f"error {la.get('result')}")
            elif name in symbols and cubin is None:
                why.append(f"{tag} run: a launch of {name}: {la.get('why')}")
            elif name in symbols and cubin not in want:
                why.append(f"{tag} run: {name} ran {cubin[:12]}, not {what}")
            elif cubin in wrong:
                other = "the built cubin" if tag == "loaded" else "the edit"
                why.append(f"{tag} run: a launch ran {other} ({name or 'its kernel not named'})")
            elif name is None:
                why.append(f"{tag} run: {la.get('count')} launch(es) whose kernel the driver did "
                           f"not name ({(cubin or '')[:12] or la.get('why')})")
    if not (ld.get("loaded_edits") and ld.get("said_loaded")):
        why.append("loaded run: the loader did not say it loaded the edit")
    if "loaded_cubin_sha256" in ld and ld["loaded_cubin_sha256"] not in edited:
        why.append("loaded run: Triton handed the driver another cubin than the edit")
    if ch.get("exit") == 0 or not ch.get("refused"):
        why.append("changed run: not refused with LoadMismatch")
    return why


def _short(tag: str, label: str, rec: dict, staged: list) -> dict:
    keep = ("ok", "exit", "refused", "said_loaded", "us_per_launch", "gbps", "max_abs_err",
            "loaded_edits", "arch", "triton", "cutlass_dsl", "tvm_ffi", "built_cubin_error",
            "stderr_tail")
    out = {"run": tag, "program": label, **{k: rec[k] for k in keep if k in rec}}
    if out.get("stderr_tail"):
        out["stderr_tail"] = [ln[:160] for ln in out["stderr_tail"]][-1:]
    for k in ("built_cubin_sha256", "loaded_cubin_sha256"):
        if rec.get(k):
            out[k[:-7]] = rec[k][:12]
    symbols = {s for e in staged for s in e["symbols"]}
    every, err = launches_of(rec)
    out["ran"] = err or [f"{la['count']}x {(la.get('cubin') or '')[:12] or la.get('why')}"
                         for la in every if la.get("name") in symbols or la.get("name") is None
                         or la.get("unattributable")]
    out["other_launches"] = sum(la.get("count", 0) for la in every
                                if la.get("name") not in symbols and la.get("name") is not None)
    return out


def summary(label: str, runs: dict, staged: list, why: list) -> dict:
    """One short line of what proves a program's verdict: per run the GPU, the cubin each
    launch of the kernel ran (count x sha256 prefix), the count of other kernels' launches, and
    the time per launch; the edit's sha256 prefix; and the first reasons when it failed."""
    out = {"program": label, "verdict": "pass" if not why else "FAIL"}
    for tag in ("built", "loaded"):
        s = _short(tag, label, runs[tag], staged)
        out[tag] = {k: s[k] for k in ("arch", "ran", "other_launches", "us_per_launch") if k in s}
    out["edit"] = sorted({e["edited"][:12] for e in staged})
    out["changed"] = "refused" if runs["changed"].get("refused") else "NOT refused"
    if why:
        out["why"] = [w[:160] for w in why[:3]]
    return out


def init_once():
    import torch
    staged = entries(os.path.join(HERE, LOAD_DIR))
    ok, summaries = bool(staged), []
    for label, prog, dsl, needs in PROGRAMS:
        if not os.path.exists(os.path.join(HERE, prog[0])):
            continue
        if needs and importlib.util.find_spec(needs) is None:
            print(json.dumps({"program": label, "verdict": "skipped",
                              "why": [f"{needs} is not installed"]}, separators=(",", ":")))
            continue
        load = ["-m", "kscope_capture", "run", "--load", LOAD_DIR, *prog]
        runs = {"built": _run(prog), "loaded": _run(load), "changed": _run(load + ["--changed"])}
        for tag, rec in runs.items():
            print(json.dumps(_short(tag, label, rec, staged), separators=(",", ":")))
        why = verdict(dsl, runs, staged)
        summaries.append(summary(label, runs, staged, why))
        ok = ok and not why
    for line in summaries:
        print(json.dumps(line, separators=(",", ":")))
    print(json.dumps({"loader_e2e": "pass" if ok else "FAIL"}))
    GOOD.append(ok)
    return {"inputs": [torch.zeros(1, device="cuda")],
            "expected": [torch.ones(1, device="cuda")],
            "atol": 0.0, "rtol": 0.0, "benchmark": False}


def run(inputs):
    import torch
    return torch.ones(1, device="cuda") if GOOD and GOOD[-1] else torch.zeros(1, device="cuda")
