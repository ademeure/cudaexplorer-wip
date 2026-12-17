"""CompileIQ campaigns: CPU compilation, GPU scoring through an injected MCP dispatcher.

NVIDIA CompileIQ is a closed-source evolutionary tuner over ptxas "Advanced Controls" (ACF files
for ``ptxas --apply-controls``). Its package is optional, operator-installed on the coordinator,
never bundled (EULA) and never imported here: the search runs in
:mod:`kernelbox.compileiq_worker`. Only the ``gpu_latency`` objective exists; static SASS
objectives must never be reported as measured performance (docs/COMPILEIQ.md)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import sys
import time
import tempfile

from rsi_core.l2_policy import l2_prep_mismatch, l2_prep_of
from rsi_core import pidreclaim

from .volume_gate import GATE

SCHEMA = "kernelbox/compileiq@1"
TERMINAL = {"completed", "failed", "cancelled", "timed_out", "interrupted"}
MAX_PTX_BYTES = 8 * 1024 * 1024
# What an operator does to offer CompileIQ.
SETUP_HINT = ("Install the optional compileiq package and the CUDA 13.5 ptxas on the "
              "MCP server (KBOX_PTXAS names the ptxas); on Modal, deploy with "
              "KBOX_MCP_COMPILEIQ=1 (an operator change; kbox_help('compileiq') "
              "says what it runs)")


TRIALS_SCHEMA = "kernelbox/compileiq-trials@1"
# Trial bytes one reply carries inline; more goes to one returns/ bundle.
TRIALS_INLINE_MAX_BYTES = 1024 * 1024
TRIALS_MAX_BYTES = 64 * 1024 * 1024
TRIALS_SYNTAX = "trials is 'all', 'top:K' (the K fastest valid trials) or trial indices like '3,7'"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_trials(spec):
    """A ``trials`` selector (``all``, ``top:K``, ``3,7`` or a list) -> ``("all", None)``,
    ``("top", K)`` or ``("list", [index, ...])``, duplicates dropped."""
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text == "all":
            return ("all", None)
        m = re.fullmatch(r"top:\s*([0-9]{1,4})", text)
        if m:
            k = int(m.group(1))
            if not 1 <= k <= 512:
                raise ValueError(f"top:K needs 1 <= K <= 512; got {spec!r}")
            return ("top", k)
        if not re.fullmatch(r"[0-9]{1,4}(?:\s*,\s*[0-9]{1,4})*", text):
            raise ValueError(f"{TRIALS_SYNTAX}; got {spec!r}")
        spec = [int(x) for x in text.split(",")]
    if not isinstance(spec, list) or not spec or len(spec) > 512 or any(
            type(i) is not int or not 1 <= i <= 512 for i in spec):
        raise ValueError(f"{TRIALS_SYNTAX} (indices 1..512); got {spec!r}")
    return ("list", list(dict.fromkeys(spec)))


def select_trials(trials, spec):
    """The rows ``spec`` names, in order: all; the K fastest valid by search speedup; or the
    listed indices, unknown ones refused."""
    kind, arg = parse_trials(spec)
    if kind == "all":
        return list(trials)
    if kind == "top":
        valid = [t for t in trials if t.get("status") == "valid"
                 and isinstance(t.get("speedup"), (int, float))]
        return sorted(valid, key=lambda t: (-t["speedup"], t.get("index", 0)))[:arg]
    by_index = {t.get("index"): t for t in trials}
    missing = [i for i in arg if i not in by_index]
    if missing:
        raise ValueError(f"no trial {', '.join(map(str, missing))} in this campaign "
                         f"(it has {len(trials)} trial{'s' if len(trials) != 1 else ''})")
    return [by_index[i] for i in arg]


def number(value, name, lo, hi, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not lo <= value <= hi or (integer and not isinstance(value, int)):
        raise ValueError(f"{name} must be {'an integer ' if integer else ''}in [{lo}, {hi}]")
    return value


def validate_request(request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    r = copy.deepcopy(request)
    allowed = {"ptx", "arch", "cases", "objective", "budget", "search_space", "ptxas_flags", "label", "provenance", "bandwidth"}
    if set(r) - allowed:
        raise ValueError(f"unknown campaign fields: {sorted(set(r) - allowed)}")
    if r.get("objective", "gpu_latency") != "gpu_latency":
        raise ValueError("only gpu_latency is supported; static SASS scoring is not implemented")
    r["objective"] = "gpu_latency"
    if not isinstance(r.get("ptx"), str) or not r["ptx"].strip() or len(r["ptx"].encode()) > MAX_PTX_BYTES:
        raise ValueError("ptx must be nonempty text, at most 8 MiB")
    if not isinstance(r.get("arch"), str) or not re.fullmatch(r"sm_[0-9]{2,3}[af]?", r["arch"]):
        raise ValueError("arch must be an explicit CUDA architecture, e.g. sm_100a")
    flags = r.setdefault("ptxas_flags", [])
    if not isinstance(flags, list) or len(flags) > 16 or any(
        not isinstance(f, str) or not re.fullmatch(r"(?:-O[0-3]|--maxrregcount=[1-9][0-9]{0,2}|--(?:allow-expensive-optimizations|fmad)=(?:true|false))", f)
        for f in flags
    ):
        raise ValueError("ptxas_flags permits -O0..3, --maxrregcount=N, --fmad=true|false and --allow-expensive-optimizations=true|false")
    b = r.setdefault("budget", {})
    defaults = {"trials": 32, "seconds": 900, "compile_seconds": 30, "holdout_rounds": 6, "min_speedup": 1.01}
    if not isinstance(b, dict) or set(b) - defaults.keys():
        raise ValueError("unknown budget fields")
    for key, value in defaults.items():
        b.setdefault(key, value)
    for key, lo, hi in (("trials", 1, 512), ("holdout_rounds", 4, 30)):
        number(b[key], f"budget.{key}", lo, hi, integer=True)
    for key, lo, hi in (("seconds", 10, 7200), ("compile_seconds", 1, 120), ("min_speedup", 1, 10)):
        number(b[key], f"budget.{key}", lo, hi)
    space = r.setdefault("search_space", {})
    if not isinstance(space, dict) or set(space) - {"version", "variant", "tag", "pool_size", "generations", "mutate_rate", "init_with_true_random_threshold"}:
        raise ValueError("unknown search_space fields")
    space.setdefault("pool_size", 8)
    space.setdefault("generations", max(1, math.ceil(b["trials"] / space["pool_size"])) if isinstance(space["pool_size"], int) and space["pool_size"] else 1)
    space.setdefault("mutate_rate", 0.25)
    number(space["pool_size"], "pool_size", 6, 64, integer=True)
    number(space["generations"], "generations", 1, 128, integer=True)
    number(space["mutate_rate"], "mutate_rate", 0.001, 0.999)
    if "init_with_true_random_threshold" in space:
        number(space["init_with_true_random_threshold"], "init_with_true_random_threshold", 0, 1)
    for k in ("version", "variant", "tag"):
        if k in space and (not isinstance(space[k], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", space[k])):
            raise ValueError(f"search_space.{k} must be a catalog identifier")
    if "label" in r and (not isinstance(r["label"], str) or len(r["label"]) > 200):
        raise ValueError("label must be a string of at most 200 characters")
    if "provenance" in r and not isinstance(r["provenance"], dict):
        raise ValueError("provenance must be an object")
    cases = r.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
        raise ValueError("cases must contain 1..8 launch cases")
    for i, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) - {"item", "compare_outputs", "name",
                                                      "host_sm_count"}:
            raise ValueError(f"cases[{i}] needs item and compare_outputs, and takes only name and "
                             "host_sm_count beside them")
        host = case.get("host_sm_count")
        if host is not None and (type(host) is not int or host <= 0):
            raise ValueError(f"cases[{i}].host_sm_count must be a positive SM count")
        item = case.get("item", {})
        if not isinstance(item, dict) or not isinstance(item.get("plan"), dict):
            raise ValueError(f"cases[{i}].item needs a launch plan object")
        steps = item["plan"].get("steps", [])
        if not isinstance(steps, list) or any(not isinstance(s, dict) for s in steps):
            raise ValueError("plan.steps must be a list of launch objects")
        if any(not isinstance(item.get(k), list) for k in ("cubins", "func_names", "outputs")):
            raise ValueError("cubins, func_names and outputs must be lists")
        if len(steps) != 1 or steps[0].get("kernel", 0) != 0 or len(item["cubins"]) != 1 or len(item["func_names"]) != 1:
            raise ValueError(f"cases[{i}] must launch one kernel from one baseline cubin")
        checked = case.get("compare_outputs")
        if not isinstance(checked, list) or not checked or any(type(idx) is not int for idx in checked) or len(set(checked)) != len(checked):
            raise ValueError(f"cases[{i}].compare_outputs must list distinct output indices")
        for idx in checked:
            if type(idx) is not int or not 0 <= idx < len(item.get("outputs", [])):
                raise ValueError(f"cases[{i}]: invalid output index {idx!r}")
        # Hash the full selected buffers after the correctness launch;
        # return one byte plus the hash.
        if not isinstance(item.get("outputs"), list) or any(not isinstance(o, dict) for o in item["outputs"]):
            raise ValueError("outputs must be a list of buffer objects")
        for idx, output in enumerate(item["outputs"]):
            output["return"] = {"mode": "inline", "max_bytes": 1, "hash": True} if idx in checked else {"mode": "none", "hash": False}
        bench = item.setdefault("benchmark", {"benchtime": 0.1, "warmup": 10})
        if not isinstance(bench, dict):
            raise ValueError("each case needs a benchmark object")
        bench.setdefault("l2_mode", "memset_read")
        number(bench.get("benchtime", 0.1), "benchtime", 0.01, 1)
        item.setdefault("eval_timeout_s", 5)
    bw = r.get("bandwidth")
    if bw is not None:
        if not isinstance(bw, dict) or set(bw) - {"bytes_per_launch", "peak_gbps", "basis"}:
            raise ValueError("bandwidth needs bytes_per_launch, peak_gbps and a basis")
        number(bw.get("bytes_per_launch"), "bytes_per_launch", 1, 1e15)
        number(bw.get("peak_gbps"), "peak_gbps", 1, 1e6)
        if not isinstance(bw.get("basis"), str) or not bw["basis"].strip():
            raise ValueError("bandwidth.basis must explain the traffic estimate")
        if len(cases) != 1:
            raise ValueError("bandwidth estimates require a single launch case")
    return r


def ptxas_path():
    from rsi_core import toolkit
    path = toolkit.resolve("ptxas", lambda: os.environ.get("KBOX_PTXAS") or shutil.which("ptxas"),
                           override="KBOX_PTXAS")       # under an epoch the root's, KBOX_PTXAS held to it
    if not path:
        raise ValueError("ptxas is unavailable on the MCP server; install CUDA 13.5 or set KBOX_PTXAS")
    return str(Path(path).resolve())


def capabilities():
    """Whether this process can run a campaign, from package metadata only."""
    try:
        version = importlib.metadata.version("compileiq")
    except importlib.metadata.PackageNotFoundError:
        return {"available": False,
                "reason": "the optional compileiq package is not installed on this MCP server",
                "hint": SETUP_HINT, "objectives": ["gpu_latency"], "static_sass": False}
    try:
        compiler = ptxas_path()
    except ValueError as exc:
        return {"available": False, "reason": str(exc), "hint": SETUP_HINT,
                "objectives": ["gpu_latency"], "static_sass": False}
    return {"available": True, "version": version, "ptxas": compiler, "objectives": ["gpu_latency"], "static_sass": False}


#: How long a stop waits for the process after a signal, or after a group it may not signal.
STOP_WAIT_S = 3.0


async def stop_process(proc):
    """Stop ``proc`` and its group, and wait until it is gone. A cancel that arrives while it stops
    (a second canceller: compileiq_cancel, then a session end) waits for the stop to finish and is
    raised after it, so a compiler that ignores SIGTERM still gets its SIGKILL."""
    stop = asyncio.ensure_future(_stop_now(proc))
    interrupted = False
    while not stop.done():
        try:
            await asyncio.shield(stop)
        except asyncio.CancelledError:
            interrupted = True
    stop.result()
    if interrupted:
        raise asyncio.CancelledError()


async def _stop_now(proc):
    # Each subprocess owns a session: kill its descendants even after the leader exited.
    if proc.stdin is not None:
        proc.stdin.close()
    if proc.returncode is None:
        try:
            pidreclaim.signal_group(proc.pid, signal.SIGTERM)
            await asyncio.wait_for(proc.wait(), STOP_WAIT_S)
        except pidreclaim.SignalRefused:
            # Not our group: nothing was signalled, so never wait unbounded.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), STOP_WAIT_S)
            return
        except (ProcessLookupError, asyncio.TimeoutError):
            pass
    try:
        pidreclaim.signal_group(proc.pid, signal.SIGKILL)
    except pidreclaim.SignalRefused:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), STOP_WAIT_S)
        return
    except ProcessLookupError:
        pass
    await proc.wait()


async def command(argv, directory: Path, log_name: str, timeout: float):
    """Run ``argv`` with its output in ``directory/log_name``."""
    log = directory / log_name
    with log.open("wb") as out:
        proc = await asyncio.create_subprocess_exec(*argv, stdout=out, stderr=out, start_new_session=True)
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        finally:
            await stop_process(proc)
    if proc.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 12000))
            tail = stream.read().decode(errors="replace")
        raise ValueError(f"compiler exited {proc.returncode}: {tail}")
    return log.read_text(errors="replace")[-12000:]


def checked_result(result, case, cubin):
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ValueError(f"GPU evaluation failed: {str(result)[:1500]}")
    kernels = result.get("kernels", [])
    if len(kernels) != 1 or kernels[0].get("cubin_sha256") != digest(cubin):
        raise ValueError("GPU result does not attest the requested cubin SHA256; update the worker")
    if case["item"].get("cooperative") and not result.get("cooperative"):
        raise ValueError("GPU worker did not confirm the cooperative launch")
    from ._remote_launch import exec_side_echo_problem
    # host_sm_count: the count the client sized a grid of num_sms from under the plan's [exec]
    why = exec_side_echo_problem(case["item"], result, case.get("host_sm_count"))
    if why:
        raise ValueError(f"GPU {why}; update the worker or drop exec_side")
    outputs = result.get("outputs", [])
    hashes = []
    for idx in case["compare_outputs"]:
        entry = outputs[idx] if idx < len(outputs) else {}
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or not entry.get("nbytes"):
            raise ValueError(f"GPU worker did not return a full-buffer hash for output {idx}")
        hashes.append((entry["nbytes"], sha))
    bench = result.get("benchmark", {})
    from kerneltools.run_echoes import bench_key_echo_refusal
    why = bench_key_echo_refusal(case["item"].get("benchmark"), bench)
    if why:
        raise ValueError(f"GPU worker: {why}; update the worker")
    us = bench.get("median_us")
    number(us, "GPU median_us", 1e-6, 1e12)
    mode = case["item"]["benchmark"]["l2_mode"]
    if bench.get("l2_mode") != mode:
        raise ValueError("GPU worker did not confirm the requested L2 policy")
    return {"median_us": us, "hashes": hashes, "gpu": result.get("gpu"),
            "l2_prep": l2_prep_of(bench),
            "benchmark": {k: v for k, v in bench.items() if k not in ("samples_ms", "samples")}}


def same_l2_prep(row, ref, what):
    """Refuse a measurement from another L2 prep than the baseline's."""
    why = l2_prep_mismatch(ref.get("l2_prep"), row.get("l2_prep"))
    if why or (ref.get("l2_prep") is None) != (row.get("l2_prep") is None):
        raise ValueError(f"{what}: {why or 'one side ran no L2 prep'}")


def holdout_summary(pairs, minimum):
    """Paired log speedups over independent A/B rounds, with a conservative 99% Student-t
    interval (df <= 29) rather than treating correlated launches as independent."""
    logs = [math.log(a / b) for a, b in pairs]
    n = len(logs)
    if n < 4:
        raise ValueError("at least four fresh A/B rounds are required")
    # Two-sided 99% t values for df 3..29, rounded up.
    critical = [5.841, 4.605, 4.033, 3.708, 3.500, 3.356, 3.250, 3.170,
                3.106, 3.055, 3.013, 2.978, 2.947, 2.922, 2.899, 2.879,
                2.861, 2.846, 2.832, 2.820, 2.808, 2.798, 2.788, 2.780,
                2.772, 2.764, 2.757][min(n - 4, 26)]
    mean = statistics.mean(logs)
    margin = critical * statistics.stdev(logs) / math.sqrt(n)
    lo, hi = math.exp(mean - margin), math.exp(mean + margin)
    return {"speedup": math.exp(mean), "speedup_ci99": [lo, hi], "rounds": n,
            "validated": lo > minimum, "minimum_speedup": minimum,
            "method": "paired log-ratio Student-t, 99% CI; fresh alternating A/B rounds",
            "baseline_us": statistics.median(a for a, _ in pairs),
            "candidate_us": statistics.median(b for _, b in pairs)}


class Campaign:
    """One bounded, sequential campaign over the MCP GPU path.

    ``directory`` keeps what the record names (ACFs, cubins, the search log); on Modal it is on
    the task-store volume, whose reloads take the mount away (volume_gate.py). A subprocess's
    file I/O cannot be kept out of a reload, so ptxas and the search child read and write only
    ``work``, a directory on local disk for the run, and each kept file is copied into
    ``directory`` inside the task-store gate, on a worker thread."""

    def __init__(self, request, directory, dispatch, publish, *, validation_seed=None):
        self.request = validate_request(request)
        # None until run() makes one, for a campaign that keeps its artifacts elsewhere.
        self.directory = None if directory is None else Path(directory)
        self.dispatch = dispatch
        self.publish = publish
        self.validation_seed = validation_seed
        self.record = {"schema": SCHEMA, "status": "queued", "objective": "gpu_latency",
                       "mode": "validation" if validation_seed else "search",
                       "label": self.request.get("label", "Compiler tuning"), "trials": [],
                       "budget": self.request["budget"], "best": None, "validation": None,
                       "request_sha256": digest(json.dumps(self.request, sort_keys=True).encode()),
                       "ptx_sha256": digest(self.request["ptx"].encode()), "arch": self.request["arch"],
                       "ptxas_flags": self.request["ptxas_flags"],
                       "provenance": self.request.get("provenance", {}), "created_at": time.time()}
        self.reference = []

    def update(self, **values):
        self.record.update(values, updated_at=time.time())
        self.publish(copy.deepcopy(self.record))

    async def keep(self, name: str, data: bytes) -> None:
        """Keep one campaign artifact (an ACF or a cubin) the record names."""
        await GATE.to_thread((self.directory / name).write_bytes, data)

    async def artifact(self, name: str) -> bytes:
        """The bytes of one artifact the campaign kept."""
        return await GATE.to_thread((self.directory / name).read_bytes)

    async def compile(self, acf, stem):
        dest = self.work / (stem + ".cubin")
        argv = [self.compiler, f"-arch={self.request['arch']}", "-lineinfo", "-v", *self.request["ptxas_flags"]]
        if acf is not None:
            await self.keep(stem + ".acf", acf)         # kept even when ptxas refuses it
            control = self.work / (stem + ".acf")
            control.write_bytes(acf)
            argv += ["--apply-controls", str(control)]
        argv += [str(self.work / "kernel.ptx"), "-o", str(dest)]
        log = await command(argv, self.work, stem + ".log", self.request["budget"]["compile_seconds"])
        data = dest.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise ValueError("ptxas did not produce an ELF cubin")
        await self.keep(stem + ".cubin", data)
        return data, log

    async def measure(self, cubins, *, establish=False):
        items = []
        for case, cubin in zip(self.request["cases"], cubins):
            item = copy.deepcopy(case["item"])
            item["cubins"] = [base64.b64encode(cubin).decode()]
            items.append(item)
        envelope = await self.dispatch(items)
        results = envelope.get("results", [])
        if len(results) != len(items):
            raise ValueError("GPU dispatcher returned the wrong number of results")
        rows = [checked_result(result, case, cubin) for result, case, cubin in zip(results, self.request["cases"], cubins)]
        if not establish:
            for i, (row, ref) in enumerate(zip(rows, self.reference)):
                if row["hashes"] != ref["hashes"]:
                    raise ValueError(f"correctness mismatch in case {i}: full output buffers differ from baseline")
                same_l2_prep(row, ref, f"case {i}")
        return rows

    async def run(self):
        with tempfile.TemporaryDirectory(prefix="kbox-ciq-") as work:
            self.work = Path(work)
            return await self._run()

    async def _run(self):
        deadline = time.monotonic() + self.request["budget"]["seconds"]
        await GATE.to_thread(lambda: self.directory.mkdir(parents=True, exist_ok=True))
        self.compiler = ptxas_path()
        (self.work / "kernel.ptx").write_text(self.request["ptx"])
        version = await command([self.compiler, "--version"], self.work, "compiler.log", 10)
        match = re.search(r"release (\d+\.\d+)", version)
        if not match or tuple(map(int, match[1].split("."))) < (13, 3):
            raise ValueError("CompileIQ requires ptxas 13.3 or later")
        self.request["search_space"].setdefault("version", match[1])
        if self.request["search_space"]["version"] != match[1]:
            raise ValueError("search-space version must match the actual ptxas version")
        self.update(status="baseline", compiler={"version": version.strip(), "sha256": digest(Path(self.compiler).read_bytes())}, search_space=self.request["search_space"])
        if self.validation_seed and self.record['compiler']['sha256'] != self.validation_seed['compiler_sha256']:
            raise ValueError('The compiler changed since this candidate was generated; start a new search')
        originals = [base64.b64decode(c["item"]["cubins"][0], validate=True) for c in self.request["cases"]]
        self.reference = await self.measure(originals, establish=True)
        self.update(baseline=self.reference)
        default, log = await self.compile(None, "default")
        default_rows = await self.measure([default] * len(originals))
        self.update(default_compile={"cubin_sha256": digest(default), "measurements": default_rows, "log": log})
        if self.validation_seed:
            seed = self.validation_seed
            for suffix in ('acf', 'cubin'):
                await self.keep('validation.' + suffix, seed[suffix])
            self.update(best=dict(seed['best'], acf_file='validation.acf', cubin_file='validation.cubin'),
                        validation_parent=seed['campaign_id'], search_metadata=seed['search_metadata'])
        else:
            # Keep part of the remaining time for independent validation.
            try:
                async with asyncio.timeout(max(0.01, (deadline - time.monotonic()) * 0.7)):
                    await self.search()
            except asyncio.TimeoutError:
                self.update(search_stop_reason="Search time allocation exhausted; validating the best completed candidate")
        best = self.record["best"]
        if best is None:
            self.update(status="completed", outcome="no_valid_candidate")
            return self.record
        self.update(status="validating")
        candidate = (self.validation_seed["cubin"] if self.validation_seed
                     else await self.artifact(best["cubin_file"]))
        pairs_by_case = [[] for _ in originals]
        holdout_evidence = []
        for round_idx in range(self.request["budget"]["holdout_rounds"]):
            arms = await self.measure_pair(originals, candidate, reverse=bool(round_idx % 2))
            for i in range(len(originals)):
                pairs_by_case[i].append((arms["a"][i]["median_us"], arms["b"][i]["median_us"]))
            holdout_evidence.append(arms)
            self.update(validation_progress={"completed": round_idx + 1, "total": self.request["budget"]["holdout_rounds"]})
        validations = [holdout_summary(p, self.request["budget"]["min_speedup"]) for p in pairs_by_case]
        validation = {"cases": validations, "validated": all(v["validated"] for v in validations), "pairs_us": pairs_by_case, "measurements": holdout_evidence}
        bw = self.request.get("bandwidth")
        if bw:
            v = validations[0]
            validation["bandwidth"] = {**bw, "kind": "estimated_effective_bandwidth",
                "baseline_gbps": bw["bytes_per_launch"] / v["baseline_us"] / 1000,
                "candidate_gbps": bw["bytes_per_launch"] / v["candidate_us"] / 1000,
                "candidate_pct_peak": bw["bytes_per_launch"] / v["candidate_us"] / 10 / bw["peak_gbps"]}
        self.update(status="completed", validation=validation, outcome="validated_improvement" if validation["validated"] else "no_validated_improvement")
        return self.record

    async def measure_pair(self, originals, candidate, *, reverse=False):
        # One dispatch puts both arms on one worker; baseline outputs are rechecked every round.
        ordered = [(originals, "a"), ([candidate] * len(originals), "b")]
        if reverse:
            ordered.reverse()
        items, coords = [], []
        for cubins, side in ordered:
            for i, (case, cubin) in enumerate(zip(self.request["cases"], cubins)):
                item = copy.deepcopy(case["item"])
                item["cubins"] = [base64.b64encode(cubin).decode()]
                # this server knows the key: the arms never share a context their state
                # outlives, or a candidate could read what the baseline left
                item["own_session"] = True
                items.append(item)
                coords.append((side, i, cubin))
        envelope = await self.dispatch(items)
        results = envelope.get("results", [])
        if len(results) != len(items):
            raise ValueError("paired evaluation returned an incomplete batch")
        from .remote_run import shared_session
        if shared_session(results) is not None:
            raise ValueError("paired evaluation ran its arms in a shared session")
        arms = {"a": [None] * len(originals), "b": [None] * len(originals)}
        for result, (side, i, cubin) in zip(results, coords):
            row = checked_result(result, self.request["cases"][i], cubin)
            if row["hashes"] != self.reference[i]["hashes"]:
                raise ValueError(f"paired correctness mismatch in case {i}")
            same_l2_prep(row, self.reference[i], f"paired case {i}")
            arms[side][i] = row
        for a, b in zip(arms["a"], arms["b"]):
            aid, bid = (a.get("gpu") or {}).get("uuid"), (b.get("gpu") or {}).get("uuid")
            if not aid or aid != bid:
                raise ValueError("paired evaluation must attest the same GPU UUID for both arms")
        return arms

    async def search(self):
        self.update(status="searching")
        config = self.work / "search.json"
        config.write_text(json.dumps(self.request["search_space"]))
        # Not on a Modal Volume: result-spill reloads need every file there closed.
        log = tempfile.TemporaryFile()
        proc = await asyncio.create_subprocess_exec(sys.executable, "-m", "kernelbox.compileiq_worker", str(config),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
            start_new_session=True, limit=4 * 1024 * 1024)
        try:
            while len(self.record["trials"]) < self.request["budget"]["trials"]:
                line = await proc.stdout.readline()
                if not line:
                    await proc.wait()
                    if proc.returncode:
                        log.seek(0)
                        raise ValueError("CompileIQ search failed: " + log.read().decode(errors="replace")[-4000:])
                    break
                msg = json.loads(line)
                if msg.get("type") == "metadata":
                    self.update(search_metadata=msg["value"])
                    continue
                if msg.get("type") != "candidate":
                    raise ValueError("invalid CompileIQ worker message")
                acf = base64.b64decode(msg["acf_b64"], validate=True)
                if not acf or len(acf) > 1024 * 1024:
                    raise ValueError("invalid CompileIQ control file size")
                idx = len(self.record["trials"]) + 1
                stem = f"trial-{idx:04d}"
                row = {"index": idx, "acf_sha256": digest(acf), "acf_file": stem + ".acf", "cubin_file": stem + ".cubin"}
                score = None
                self.update(current_trial=idx, phase="compiling")
                try:
                    cubin, compiler_log = await self.compile(acf, stem)
                    row.update(cubin_sha256=digest(cubin), compiler_log=compiler_log)
                    self.update(phase="measuring")
                    originals = [base64.b64decode(c["item"]["cubins"][0], validate=True) for c in self.request["cases"]]
                    arms = await self.measure_pair(originals, cubin, reverse=bool(idx % 2))
                    score = math.exp(statistics.mean(math.log(m["median_us"] / ref["median_us"]) for m, ref in zip(arms["b"], arms["a"])))
                    row.update(status="valid", score=score, speedup=1 / score, measurements=arms["b"], paired_baseline=arms["a"])
                    if self.record["best"] is None or score < self.record["best"]["score"]:
                        self.record["best"] = copy.deepcopy(row)
                except (ValueError, TimeoutError) as exc:
                    row.update(status="rejected", reason=str(exc)[:4000])
                self.record["trials"].append(row)
                self.update(phase="searching")
                proc.stdin.write((json.dumps({"score": score}) + "\n").encode())
                await proc.stdin.drain()
        finally:
            await stop_process(proc)
            log.seek(0)
            await GATE.to_thread((self.directory / "search.log").write_bytes, log.read())
            log.close()
