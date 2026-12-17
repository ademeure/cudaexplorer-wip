"""Speed of light: what fraction of the GPU's peak a time reaches. A shape's ``sol`` bytes and
flops over a time give GB/s and TFLOP/s; ``peak_bw`` and ``peak_flops`` name a peak in the row
of the board the run ran on (:func:`roof`) or give a number.

A board's row is what ``bench.py sol`` measured on it (kerneltools/data/measured_gpu_peaks.json,
written by ``bench.py peaks``): ``copy`` and ``read`` GB/s (the fitted curves), its L2 size and
its TFLOP/s per ``peak_flops`` name. The GPU catalog's facts fill what that row lacks, each
labelled by its kind: ``gddr7``, the vendor's DRAM peak (1597.6 GB/s on the RTX PRO 6000, 672 on
the RTX 5070), and on a board never measured its catalog bandwidths and L2 size. One arch spans
boards of other bandwidths and SM counts, so a row is never another board's."""
from __future__ import annotations

# PEAKS is the arch's spec row a task's peak names are checked against; roofs keeps it beside
# peak_table, which reads it too. BOARDS names the board each PEAKS row describes.
from kerneltools.climb.roofs import BOARDS, PEAKS  # noqa: F401  (re-exported)

DEFAULTS = {"peak_bw": "gddr7", "peak_flops": "fp32"}


def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def roof(board: str | None, clock_mhz: float = 0.0) -> dict | None:
    """The peak row of ``board``, the board that ran (the results' ``gpu.device_name``):
    ``{bw: {name: GB/s}, flops: {name: TFLOP/s}, labels: {name: label}, l2_bytes, roof}``, where
    ``roof`` is ``measured`` when the board has a measured row and ``catalog`` when only the GPU
    catalog knows it. None when neither does: never another board's row, and never a guess. An
    unreadable catalog or peak file only loses what it held. The flop peaks scale from the SM
    clock they were measured at to ``clock_mhz``, the timed results' clock, or without one to the
    board's max clock, so a board clocked above the measurement is never priced too low."""
    from kerneltools.climb import roofs
    from kerneltools.gpu_catalog import GpuCatalogError, device_facts
    name = str(board or "").strip()
    if not name:
        return None
    try:
        meas = roofs.measured_by_board()[0].get(name.lower()) or {}
    except (OSError, ValueError):
        meas = {}
    try:
        facts = device_facts(device_name=name) or {}
    except GpuCatalogError:
        facts = {}
    curves = meas.get("curves_gbps") or {}
    row = {"bw": {k: float(curves[c]) for k, c in (("copy", "copy_gbps"), ("read", "dram_read_gbps"))
                  if _positive(curves.get(c))},
           "flops": {k: float(v) for k, v in (meas.get("tflops") or {}).items() if _positive(v)},
           "labels": {}, "roof": "measured" if meas else "catalog"}
    for key, fact in roofs.CATALOG_BW:
        f = facts.get(fact) or {}
        if key not in row["bw"] and _positive(f.get("value")):
            row["bw"][key] = float(f["value"])
            row["labels"][key] = f"{f.get('kind')} {f['value']:g} GB/s"
    # sol.cu's fp8 mma accumulates in f32, half rate on GeForce, where f16 accumulation runs at
    # the int8 rate: the int8 peak is the fp8 ceiling.
    if "fp8_tc" in row["flops"]:
        row["flops"]["fp8_tc"] = max(row["flops"]["fp8_tc"], row["flops"].get("int8_tc", 0.0))
    at = meas.get("sm_clock_mhz")
    run = clock_mhz if _positive(clock_mhz) else meas.get("sm_clock_max_mhz")
    if _positive(at) and _positive(run):
        for k in row["flops"]:
            row["flops"][k] *= run / at
            row["labels"][k] = f"{k}@{run:.0f}MHz"
    else:               # peaks at an unknown clock, or to an unknown one, could read too low
        row["flops"] = {}
    l2 = meas.get("l2_bytes") or (facts.get("l2_bytes") or {}).get("value")
    if isinstance(l2, int) and _positive(l2):
        row["l2_bytes"] = l2
    return row if row["bw"] or row["flops"] or "l2_bytes" in row else None


def peak(row: dict | None, key: str, value, where: str) -> tuple:
    """``(peak, label)``: GB/s for ``peak_bw``, TFLOP/s for ``peak_flops``. ``value`` is a
    positive number, which applies to whichever board runs, or a name in ``row`` (:func:`roof`'s,
    or a :data:`PEAKS` row to check a name); ``where`` names the arch or board a refusal is
    about."""
    kind = "bw" if key == "peak_bw" else "flops"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError(f"{key} must be positive")
        return float(value), f"{value:g} {'GB/s' if kind == 'bw' else 'TFLOP/s'}"
    if row is None or value not in row[kind]:
        names = sorted(row[kind]) if row else []
        raise ValueError(f"{key} {value!r}: not a known peak for {where} "
                         f"(names: {names}; or give a number)")
    return row[kind][value], row.get("labels", {}).get(value, value)


def measured(task, shape, board: str | None) -> dict:
    """The shape's speed of light from ``board``'s measured ``sol.json`` (the pricing bench.py
    judges with): ``{sol_us, sol_limit, launch_bound}``. Empty when no sol.json, no bytes, or an
    unmeasured ``peak_flops``: never guessed."""
    from rsi_core.l2_policy import l2_state
    from kernelbox.climb import bench_sol
    from kerneltools.climb import roofs
    if "bytes" not in shape.sol:
        return {}
    pf = task.sol.get("peak_flops")
    if pf is not None and float(shape.sol.get("flops", 0) or 0) > 0 \
            and pf not in roofs.PEAK_KEYS:
        return {}
    _path, doc = bench_sol.board_sol(board)
    if doc is None:
        return {}
    if pf is not None and float(shape.sol.get("flops", 0) or 0) > 0 \
            and roofs.peak_tflops(doc, pf) is None:
        return {}
    names = set(task.sol.get("resident_args") or ())
    try:
        r = roofs.task_sol(
            doc, shape.sol, peak=pf,
            out_bytes=float(sum(shape.args[o].nbytes for o in task.check.outputs)),
            inout=bool(task.check.inout),
            resident_inplace=float(sum(a.nbytes for a in shape.args
                                       if a.name in names and a.role == "inout")),
            l2=l2_state(task.timing))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return {}                 # a sol.json without the curve this needs
    return {"sol_us": float(r["sol_us"]), "sol_limit": r["curve"],
            "launch_bound": bool(r["launch_bound"])}


def sol(task, shape, time_us: float, board: str | None = None, clock_mhz: float = 0.0) -> dict:
    """``{gbps, pct_bw, bw_peak, tflops, pct_flops, flops_peak}`` for ``shape`` at ``time_us`` on
    ``board`` (keys absent without bytes or flops), with the ``board`` it was priced on and its
    ``roof``: ``measured``, ``catalog`` or ``none``. Without that board's peak the percent is absent
    and the label says which roof it lacks. With the board's ``sol.json`` also ``sol_us``,
    ``pct_sol``, ``sol_limit`` and ``launch_bound``. ``clock_mhz`` is the SM clock the timed
    results report, which scales the flop peak (:func:`roof`)."""
    out = {}
    if not time_us or time_us <= 0:
        return out
    m = measured(task, shape, board)
    if m:
        out.update(m, pct_sol=100.0 * m["sol_us"] / time_us)
    row = roof(board, clock_mhz)
    for count, key, rate, scale, pct, lab in (
            ("bytes", "peak_bw", "gbps", 1e9, "pct_bw", "bw_peak"),
            ("flops", "peak_flops", "tflops", 1e12, "pct_flops", "flops_peak")):
        if count not in shape.sol:
            continue
        out.update({rate: float(shape.sol[count]) / (time_us * 1e-6) / scale, "board": board,
                    "roof": "none" if row is None else row["roof"]})
        value = task.sol.get(key, DEFAULTS[key])
        try:
            pk, label = peak(row, key, value, board)
        except ValueError:      # task load checked the name, so this board has no such roof
            out[lab] = (f"no roof for {board or 'an unnamed board'}" if row is None
                        else f"no {value} roof for {board}")
        else:
            out.update({pct: 100.0 * out[rate] / pk, lab: label})
    return out
