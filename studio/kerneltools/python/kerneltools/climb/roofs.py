"""Measured speed-of-light roofs: the time a task's shape cannot beat.

``bench/sm120/sol.json`` (``kbox-bench-sol@1``, written by ``bench.py sol``) holds one GPU's cold
curves ``copy``, ``read`` and ``inplace`` (time against bytes from a full-clean L2), ``read_warm``
(bytes the previous launch left in L2, with ``resident_max_bytes``), ``read_dirty``
(KernelBench-Hard's full-dirty start) and peaks ``mma_*`` and ``ffma_fp32`` in TFLOP/s.

:func:`shape_sol` prices one shape. Without byte kinds: one cold curve at its bytes, or its flops
over the named peak when longer. With kinds the bytes split into ``streamed`` (DRAM every launch),
``resident`` (reads of lines that stay in L2, within the ``resident_args`` buffers,
:func:`check_split`) and ``written``. The bytes time is the longer of the DRAM term and the L2 term
(resident bytes on the warm curve: never free). Resident bytes count only when timed ``warm`` or
``none`` and up to ``resident_max_bytes``.

Under warm or none timing the bench relaunches on the same buffers, so any read can come from
L2: the gate (``gate_us``) takes the shorter of the SOL and that replay bound, so an honest
kernel keeping more in L2 than declared is never called faster than light. Near the launch floor
a kernel memoizing across identical launches would pass undetectably, so bench.py refuses warm
or none timing unless every gate stays two launch floors up (``warm_gate_problems``). The
residency budget assumes nothing else in L2: optimistic, never a false refusal."""
from __future__ import annotations

import hashlib
import json
import math
import os

# The ``peak_flops`` name of each measured peak, and its sol.json key.
PEAK_KEYS = {"fp8_tc": "mma_fp8", "bf16_tc": "mma_bf16", "fp4_tc": "mma_fp4",
             "int8_tc": "mma_int8", "fp32": "ffma_fp32"}
KINDS = ("streamed", "resident", "written")
# Timing L2 states in which a launch starts from its predecessor's L2.
WARM_STATES = ("warm", "none")
# Traffic whose writes are under this share is priced on the read curve.
READ_SHARE = 0.1
# A shape whose SOL is under this many launch floors is launch-bound.
LAUNCH_BOUND_FLOORS = 2.0


def _median(xs) -> float:
    xs = sorted(float(x) for x in xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def curve_us(sol: dict, curve: str, nbytes: float) -> float:
    """The measured time for ``nbytes`` on ``curve``: interpolated between measured medians,
    flat below the smallest, the fitted bandwidth above the largest. A curve, not a line: below
    a few hundred MB a kernel ends with writes still in L2."""
    fit = sol[curve]
    pts = [(float(t["bytes"]), _median(t["median_us"])) for t in fit["sizes"]]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if nbytes <= xs[0]:
        return ys[0]
    if nbytes > xs[-1]:
        return ys[-1] + (nbytes - xs[-1]) / (float(fit["gbps"]) * 1e3)
    for i in range(1, len(xs)):
        if nbytes <= xs[i]:
            f = (nbytes - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]                                           # pragma: no cover


def launch_floor_us(sol: dict) -> float:
    """The launch floor: the cold read curve at its smallest size."""
    return _median(sol["read"]["sizes"][0]["median_us"])


def resident_budget(sol: dict) -> int:
    """Bytes that can stay in L2 across launches (``read_warm``'s
    ``resident_max_bytes``, else 0)."""
    w = sol.get("read_warm")
    if not isinstance(w, dict):
        return 0
    v = w.get("resident_max_bytes")
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0


def peak_tflops(sol: dict, name) -> float | None:
    """The measured peak ``peak_flops`` names (None: no such row)."""
    key = PEAK_KEYS.get(name) if isinstance(name, str) else None
    row = sol.get(key) if key else None
    if not isinstance(row, dict) or not row.get("tflops"):
        return None
    return float(row["tflops"])


def dram_curve(dram_bytes: float, written: float) -> str:
    """read, or copy once writes are READ_SHARE of the traffic or more."""
    return "read" if written < READ_SHARE * dram_bytes else "copy"


def _bytes_time(sol: dict, dram: float, written: float, l2: float) -> tuple:
    """(time, curve): the longer of DRAM traffic on its cold curve and
    resident traffic on the warm one."""
    t_d, c = (curve_us(sol, dram_curve(dram, written), dram), dram_curve(dram, written)) \
        if dram > 0 else (0.0, dram_curve(dram, written))
    t_l = curve_us(sol, "read_warm", l2) if l2 > 0 else 0.0
    if t_d == 0.0 and t_l == 0.0:
        return launch_floor_us(sol), c
    return (t_d, c) if t_d >= t_l else (t_l, "read_warm")


def shape_sol(sol: dict, *, total: float, flops: float = 0.0, peak=None,
              split: dict | None = None, curve: str | None = None,
              outputs: float = 0.0, inplace: float = 0.0,
              l2: str = "full-clean") -> dict:
    """The speed of light of one shape.

    ``total`` is ``[sol] bytes``; ``split`` the evaluated kinds (None: ``curve`` at ``total``);
    ``outputs`` the output bytes (reads vs writes for the replay bound); ``flops`` and ``peak``
    the flop floor; ``inplace`` the in-out bytes among ``resident_args``; ``l2`` the start
    state. Returns ``sol_us``, ``curve``, ``t_bytes_us``, ``t_flop_us``, ``dram_bytes``,
    ``resident_bytes``, ``launch_bound`` and ``gate_us``."""
    budget = resident_budget(sol)
    warm = l2 in WARM_STATES
    if split is None:
        if curve is None:
            raise ValueError("shape_sol: a legacy shape needs its curve")
        t_bytes, cname = curve_us(sol, curve, total), curve
        dram, resident, kept = float(total), 0.0, 0.0
        written = min(float(outputs), float(total))
        reads = float(total) - written
    else:
        s, r, written = (float(split.get(k, 0) or 0) for k in KINDS)
        resident = min(r, float(budget)) if warm else 0.0
        # The rewrite of resident in-out lines stays in L2, in the
        # share of resident reads that fit.
        kept = min(written, float(inplace)) * (resident / r) if r > 0 else 0.0
        dram = s + (r - resident) + (written - kept)
        t_bytes, cname = _bytes_time(sol, dram, written - kept, resident + kept)
        resident += kept
        reads = s + r
    pk = peak_tflops(sol, peak) if peak else None
    t_flop = float(flops) / (pk * 1e6) if pk and flops else None
    sol_us, lim = (t_flop, peak) if t_flop is not None and t_flop > t_bytes else (t_bytes, cname)
    gate_bytes = t_bytes
    if warm and budget > 0:
        hits = min(float(budget), reads)
        replay, _ = _bytes_time(sol, reads - hits + written - kept, written - kept,
                                hits + kept)
        gate_bytes = min(t_bytes, replay)
    gate = max(gate_bytes, t_flop or 0.0)
    return {"sol_us": sol_us, "curve": lim, "t_bytes_us": t_bytes, "t_flop_us": t_flop,
            "dram_bytes": dram, "resident_bytes": resident, "l2": l2,
            "launch_bound": sol_us < LAUNCH_BOUND_FLOORS * launch_floor_us(sol),
            "gate_us": gate}


def legacy_curve(inout: bool, out_bytes: float, total: float) -> str:
    """A shape without byte kinds: ``inplace`` with in-out outputs, ``read`` when outputs are
    under READ_SHARE of its bytes, else ``copy``."""
    if inout:
        return "inplace"
    return "read" if out_bytes < READ_SHARE * total else "copy"


def task_sol(sol: dict, counts: dict, *, peak=None, out_bytes: float = 0.0,
             inout: bool = False, resident_inplace: float = 0.0,
             l2: str = "full-clean") -> dict:
    """:func:`shape_sol` from a task shape's ``[task.sol]`` counts; bench.py's ``shape_roof``
    and ``kbox climb``'s score both price here."""
    total = float(counts["bytes"])
    split = ({k: float(counts.get(k, 0) or 0) for k in KINDS}
             if any(k in counts for k in KINDS) else None)
    return shape_sol(sol, total=total, flops=float(counts.get("flops", 0) or 0),
                     peak=peak, split=split,
                     curve=None if split else legacy_curve(inout, out_bytes, total),
                     outputs=out_bytes, inplace=resident_inplace, l2=l2)


def check_split(split: dict, total: float, args: dict, resident_args) -> list:
    """Why a shape's byte kinds are invalid (empty: valid). ``args`` maps buffer names
    to (bytes, role). Kinds are non-negative and sum to ``[sol] bytes``; resident bytes
    need distinct input or in-out ``resident_args`` (a pure output is never read back)
    and cannot exceed their bytes; ``written`` covers every pure output and stays
    within output and in-out bytes."""
    probs = []
    vals = {k: split.get(k, 0) or 0 for k in KINDS}
    for k, v in vals.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            probs.append(f"{k} {v!r} is not a number")
        elif v < 0:
            probs.append(f"{k} {v} is negative")
    if probs:
        return probs
    if not math.isclose(sum(vals.values()), float(total), rel_tol=1e-9, abs_tol=0.5):
        probs.append(f"streamed + resident + written = {sum(vals.values()):.0f} does not "
                     f"sum to bytes {float(total):.0f}")
    outs = sum(n for n, role in args.values() if role == "output")
    both = sum(n for n, role in args.values() if role in ("output", "inout"))
    if not outs - 0.5 <= vals["written"] <= both + 0.5:
        probs.append(f"written {vals['written']:.0f} is outside [the pure outputs' "
                     f"{outs}, the output and in-out buffers' {both}] bytes")
    names = list(resident_args or [])
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        probs.append(f"resident_args names {dup} more than once")
        names = list(dict.fromkeys(names))
    if vals["resident"] > 0 and not names:
        probs.append("resident bytes need resident_args: the input buffers they live in")
    cap = 0
    for n in names:
        if n not in args:
            probs.append(f"resident_args {n!r} is not an arg (args: {sorted(args)})")
            continue
        nbytes, role = args[n]
        if role == "output":
            probs.append(f"resident_args {n!r} is a pure output: written every launch, "
                         "never read back from L2")
            continue
        cap += nbytes
    if names and not probs and vals["resident"] > cap:
        probs.append(f"resident {vals['resident']:.0f} exceeds the bytes of "
                     f"{names} ({cap}): resident bytes are reads of lines that stay")
    return probs


# The peak table. ``bench.py sol`` writes ``<dir>/<board>/sol.json``, and ``bench.py peaks``
# distills the newest one per board into the package's data/measured_gpu_peaks.json, which the
# table reads. The library never looks for the bench itself: KernelBox's climb.bench_sol does.
BENCH_DIR_ENV = "KBOX_BENCH_DIR"
MEASURED_FORMAT = "kernelbox-measured-gpu-peaks@1"
MEASURED_FILE = "measured_gpu_peaks.json"


def read_sol(path: str):
    """The ``kbox-bench-sol@1`` document at ``path``, or None (unreadable or foreign)."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("format") == "kbox-bench-sol@1" else None


def has_sol(d: str) -> bool:
    """Does ``d`` hold a readable ``<board>/sol.json``?"""
    try:
        names = os.listdir(d)
    except OSError:
        return False
    return any(read_sol(os.path.join(d, x, "sol.json")) is not None for x in names)


_CURVES = (("read", "dram_read_gbps"), ("copy", "copy_gbps"))


def sol_files(base: str) -> list:
    """Every ``<base>/<dir>/sol.json`` as ``(path, doc)``, skipping unreadable or foreign files."""
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for d in names:
        path = os.path.join(base, d, "sol.json")
        doc = read_sol(path)
        if doc is not None:
            out.append((path, doc))
    return out


def _board(doc: dict) -> str:
    return str(((doc.get("gpu") or {}).get("device_name")) or "").strip().lower()


def newest_sol(sols: list, board: str | None):
    """``(path, doc)`` of the newest of ``sols`` measured on ``board``, or ``(None, None)``."""
    if not board:
        return None, None
    mine = [(p, d) for p, d in sols if _board(d) == board.strip().lower()]
    mine.sort(key=lambda pd: str(pd[1].get("when") or ""))
    return mine[-1] if mine else (None, None)


def _measured_block(path: str, doc: dict, base: str) -> dict:
    """What one sol.json adds to its board's ``measured`` block: the TFLOP/s peaks, the fitted
    curves' GB/s, the L2 size and SM clocks the board reported and where they came from (``path`` relative to the bench's parent)."""
    meas = {}
    tf = {}
    for name, key in PEAK_KEYS.items():
        v = (doc.get(key) or {}).get("tflops")
        if isinstance(v, (int, float)) and v > 0:
            tf[name] = float(v)
    if tf:
        meas["tflops"] = tf
    for key, name in _CURVES:
        v = (doc.get(key) or {}).get("gbps")
        if isinstance(v, (int, float)) and v > 0:
            meas.setdefault("curves_gbps", {})[name] = float(v)
    gpu = doc.get("gpu") or {}
    l2 = gpu.get("l2_bytes")
    if isinstance(l2, int) and not isinstance(l2, bool) and l2 > 0:
        meas["l2_bytes"] = l2
    # The SM clock the peaks ran at and the board's max: a run at another clock scales them.
    # The clock read during the compute items' timed launches (bench.py sol's
    # ``timed_sm_clock_mhz``) is the one they ran at. An older file has only NVML's snapshot after
    # the last batch, which proves nothing of the timed clock; within LEGACY_CLOCK_SHARE of the
    # board's max clock the error is bounded by the max, and anything else is refused rather than
    # stored, since a wrong clock would price every scaled peak too low or too high.
    clk = gpu.get("clocks_mhz") or {}
    top = (clk.get("max") or {}).get("sm") if isinstance(clk.get("max"), dict) else None
    at = doc.get("timed_sm_clock_mhz")
    if not _pos(at):
        at = (clk.get("current") or {}).get("sm") if isinstance(clk.get("current"), dict) else None
        if (_pos(at) or _pos(top)) and not (_pos(at) and _pos(top)
                                            and at >= LEGACY_CLOCK_SHARE * top):
            raise ValueError(f"{path}: no SM clock was read during the timed launches, and the "
                             f"one after the run ({at} MHz) is not within "
                             f"{1 - LEGACY_CLOCK_SHARE:.0%} of the board's max ({top} MHz): "
                             "measure again with bench.py sol")
    for name, v in (("sm_clock_mhz", at), ("sm_clock_max_mhz", top)):
        if _pos(v):
            meas[name] = v
    meas["sol_json"] = {"board_uuid": board_label(gpu.get("uuid")), "when": doc.get("when"),
                        "path": os.path.relpath(path, os.path.dirname(base))}
    return meas



def board_label(uuid):
    """The name a result file gives a GPU board: "board-" and 8 hex digits of a hash of its NVML UUID. bench.py's
    results and sol.json compare boards by it, and the UUID itself, which identifies one physical board, never lands
    in a file. A label passes through unchanged, and None stays None."""
    if not uuid or str(uuid).startswith("board-"):
        return uuid
    raw = str(uuid).strip().lower().removeprefix("gpu-")
    return "board-" + hashlib.sha256(f"kbox-bench board {raw}".encode()).hexdigest()[:8]


def _pos(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


# The least share of its max clock a sol.json's after-run SM clock may read and still stand for
# the clock its peaks ran at, in a file that recorded none during them.
LEGACY_CLOCK_SHARE = 0.95


def measured_peaks(sols: list, base: str, digests: dict | None = None) -> dict:
    """The ``measured_gpu_peaks.json`` document for ``sols`` (``sol_files(base)``): per board,
    the newest sol.json's measured block, keyed by its device name. ``digests`` maps a path to
    the sha256 of its bytes, which the producer records so a changed sol.json reads as stale."""
    boards = []
    for name in sorted({_board(d) for _p, d in sols if _board(d)}):
        path, doc = newest_sol(sols, name)
        entry = {"device_name": str(doc["gpu"]["device_name"]).strip(),
                 "measured": _measured_block(path, doc, base)}
        if digests is not None:
            entry["sol_json_sha256"] = digests[path]
        boards.append(entry)
    return {"format": MEASURED_FORMAT,
            "generated": ("by `python3 studio/kernelbox/bench/bench.py peaks` from the newest "
                          "bench/<board>/sol.json per board (kbox-bench-sol@1, bench.py sol); "
                          "never edited by hand"),
            "boards": boards}


def _check_measured(doc: dict) -> dict:
    """The measured blocks by lowercased device name; a malformed document refuses."""
    if doc.get("format") != MEASURED_FORMAT:
        raise ValueError(f"unsupported measured GPU peak format {doc.get('format')!r}, "
                         f"want {MEASURED_FORMAT!r}")
    boards = doc.get("boards")
    if not isinstance(boards, list):
        raise ValueError("measured GPU peaks need a 'boards' list")
    out = {}
    for b in boards:
        name = str(b.get("device_name") or "").strip().lower() if isinstance(b, dict) else ""
        if not name or not isinstance(b.get("measured"), dict) or name in out:
            raise ValueError(f"invalid or duplicate measured GPU board {b!r:.120}")
        out[name] = b["measured"]
    return out


def measured_by_board() -> tuple:
    """``({device name: measured block}, missing)``. With ``KBOX_BENCH_DIR`` set, the boards'
    sol.json files under it, read now; ``missing`` says why when it holds none. Otherwise the
    package's measured_gpu_peaks.json, which must exist."""
    env = os.environ.get("KBOX_BENCH_DIR")   # BENCH_DIR_ENV, spelled out so the env scan sees it
    if env:
        base = os.path.abspath(env)
        if not has_sol(base):
            return {}, f"{BENCH_DIR_ENV}={env} holds no readable <board>/sol.json"
        return _check_measured(measured_peaks(sol_files(base), base)), None
    from kerneltools.data_files import data_path
    return _check_measured(json.loads(data_path(MEASURED_FILE).read_text(encoding="utf-8"))), None


def _published_entries() -> list:
    """The authored physical-SKU table; malformed peaks refuse."""
    from kerneltools.data_files import data_path

    doc = json.loads(data_path("published_gpu_peaks.json").read_text(encoding="utf-8"))
    if doc.get("format") != "kernelbox-published-gpu-peaks@1":
        raise ValueError("unsupported published GPU peak format")
    entries = doc.get("gpus")
    if not isinstance(entries, list) or not entries:
        raise ValueError("published GPU peaks need physical GPU rows")
    labels, names = set(), set()
    for entry in entries:
        for key, seen in (("gpu_types", labels), ("device_names", names)):
            values = entry.get(key)
            if not isinstance(values, list) or not values:
                raise ValueError(f"published GPU peaks need {key}")
            for value in values:
                if not isinstance(value, str) or not value.strip() or value.lower() in seen:
                    raise ValueError(f"invalid or duplicate published GPU {key}: {value!r}")
                seen.add(value.lower())
        if entry.get("device_name") not in entry["device_names"]:
            raise ValueError("published GPU primary name must be an exact alias")
        block = entry.get("published") or {}
        tf = block.get("tflops") or {}
        if not isinstance(tf, dict) or "fp32" not in tf:
            raise ValueError("published GPU peaks need FP32 TFLOPS")
        for value in (block.get("dram_gbps"), *tf.values()):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError("published GPU peaks must be positive finite numbers")
        if not isinstance(block.get("bf16_supported"), bool):
            raise ValueError("published GPU peaks need explicit BF16 support")
        if not block["bf16_supported"] and "bf16_tc" in tf:
            raise ValueError("unsupported BF16 must not have a published peak")
        urls = block.get("source_urls")
        if not isinstance(urls, list) or not urls or any(
                not isinstance(u, str) or not u.startswith("https://") for u in urls):
            raise ValueError("published GPU peaks need source URLs")
        block["basis"] = doc["basis"]
    return entries


# The spec rows kernelbox.climb.score prices against and peak_table reports (score re-exports
# them), described in score's docstring. Per arch: bandwidth peaks in GB/s, flop peaks in
# flop/clock/SM.
PEAKS = {
    "sm_120a": {"bw": {"gddr7": 1597.6, "copy": 1501.0, "read": 1541.0},
                "flops": {"fp32": 256, "fp16_tc": 1024, "bf16_tc": 1024,
                          "fp8_tc": 2048, "int8_tc": 2048, "fp4_tc": 4096},
                "num_sms": 188, "sm_clock_mhz": 2430, "l2_bytes": 128 << 20},
}
# The board each row describes, as gpu.device_name names it.
BOARDS = {"sm_120a": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
# A row's bandwidth names and the GPU catalog facts that hold them.
CATALOG_BW = (("gddr7", "dram_peak_gbps"), ("copy", "copy_roof_gbps"), ("read", "dram_read_gbps"))


def _from_catalog() -> None:
    """Refresh the rows from the GPU catalog's facts (the numbers above stay otherwise)."""
    try:
        from kerneltools.gpu_catalog import device_facts, fact_value
    except ImportError:
        return
    for arch, board in BOARDS.items():
        try:
            facts = device_facts(device_name=board)
        except Exception:
            facts = None
        if not facts:
            continue
        row = PEAKS[arch]
        for name, fact in CATALOG_BW:
            v = fact_value(facts, fact)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                row["bw"][name] = float(v)
        v = fact_value(facts, "l2_bytes")
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            row["l2_bytes"] = v


_from_catalog()


def peak_table(gpu_type: str | None = None) -> list:
    """Per catalog GPU and board, its peaks with the vendor contract and observations kept apart:
    ``spec`` (datasheet DRAM, L2 and dense flops per clock per SM), ``spec_at_measured_clock``
    (that rate at the board's max measured clock), ``measured`` (catalog facts plus the board's
    sol.json peaks and fitted curves, from :func:`measured_by_board`) and ``published``
    (data/published_gpu_peaks.json; SKUs outside the catalog appear as ``published_only``
    rows). GPUs without peaks are left out; ``gpu_type`` narrows to one."""
    import copy

    from kerneltools import gpu_catalog as gc
    from kerneltools.gpu_arch import normalize_gpu_label
    gpu_type = normalize_gpu_label(gpu_type)     # an old "H100!" is "H100"
    published = _published_entries()
    by_label = {label.lower(): entry for entry in published for label in entry["gpu_types"]}
    cat = gc.load_catalog()
    # a self-hosted board (the RTX 5070) has peaks too, though no Modal label routes to it
    catalog = cat["gpus"] + cat.get("boards", [])
    measured, missing = measured_by_board()
    out = []
    for g in catalog:
        if gpu_type is not None and g["gpu_type"].lower() != str(gpu_type).lower():
            continue
        facts = g.get("facts") or {}
        board = gc.fact_value(facts, "device_name")
        row = {"gpu_type": g["gpu_type"], "sm_arch": g["sm_arch"],
               "device_name": board, "num_sms": g.get("num_sms")}
        spec = {"source": "the GPU catalog's spec facts (kerneltools/data/gpu_catalog.json)"}
        meas = {}
        for name, f in facts.items():
            if name == "device_name" or not isinstance(f, dict):
                continue
            key = {"dram_peak_gbps": "dram_gbps", "copy_roof_gbps": "copy_gbps"}.get(name, name)
            (spec if f.get("kind") == "spec" else meas)[key] = f.get("value")
        arch = PEAKS.get(g["sm_arch"])
        clk = (facts.get("sm_clock_mhz") or {}).get("value")
        clk = clk.get("max") if isinstance(clk, dict) else None
        derived = None
        if arch:
            spec["flops_per_clock_per_sm"] = dict(arch["flops"])
            if isinstance(g.get("num_sms"), int) and isinstance(clk, (int, float)):
                # The contract at a measured clock: neither block's.
                derived = {"tflops": {k: v * g["num_sms"] * clk * 1e6 / 1e12
                                      for k, v in arch["flops"].items()},
                           "basis": (f"spec flops_per_clock_per_sm x {g['num_sms']} SMs x "
                                     f"{clk} MHz, the max SM clock measured on the board")}
        # The board's newest measurement, not the first file.
        block = measured.get(str(board or "").strip().lower()) if board else None
        if block is not None:
            meas.update(copy.deepcopy(block))
        elif missing and board:
            # Said, never silently dropped.
            meas["missing"] = missing
        if len(spec) > 1:
            row["spec"] = spec
        if derived:
            row["spec_at_measured_clock"] = derived
        if meas:
            meas["source"] = ("measured on the named board: the GPU catalog's measured "
                              "facts and bench/<dir>/sol.json (bench.py sol)")
            row["measured"] = meas
        entry = by_label.get(g["gpu_type"].lower())
        if entry:
            row["device_name"] = board or entry["device_name"]
            row["device_names"] = list(entry["device_names"])
            row["published"] = entry["published"]
            if g["gpu_type"] in entry.get("request_ambiguous_labels", []):
                row["request_ambiguous"] = True
        if "spec" in row or "measured" in row or "published" in row:
            out.append(row)
    catalog_labels = {g["gpu_type"].lower() for g in catalog}
    for entry in published:
        for label in entry["gpu_types"]:
            if label.lower() in catalog_labels or (gpu_type is not None
                    and label.lower() != str(gpu_type).lower()):
                continue
            row = {"gpu_type": label, "device_name": entry["device_name"],
                   "device_names": list(entry["device_names"]),
                   "published": entry["published"], "published_only": True}
            if label in entry.get("request_ambiguous_labels", []):
                row["request_ambiguous"] = True
            out.append(row)
    return out
