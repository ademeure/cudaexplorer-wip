"""``kbox climb`` (``python -m kernelbox.climb``): the hill-climb harness.

    kbox climb init TASK_DIR --workdir W     baseline -> incumbent
    kbox climb try CAND.cu --note "idea" -w W  gates, A/B, keep if faster
    kbox climb status | log | best | show ID | why | variants  -w W
    kbox climb validate [--unsafe] [--max-trust] -w W   once, on the kept incumbent

Exit codes. ``try``: 0 accepted (new incumbent), 1 correct but not faster
(PARITY, SLOWER, INCONCLUSIVE, DUPLICATE), 2 refused by a gate (build,
schedule, signature, correctness, poison, determinism, timing, reverify), 3 the
command could not run (the boundary, a busy workdir). ``init``: 0, 2 the
task or its baseline is broken, 3.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

from kernelbox import remote_run as rr
from kernelbox.climb import build as bd
from kernelbox.climb import core
from kernelbox.climb import validate as cvalidate
from kernelbox.climb.journal import Workdir, WorkdirError
from kernelbox.climb.task import TaskError


def _fmt_us(us) -> str:
    if us is None:
        return "-"
    if us < 1000:
        return f"{us:.2f}us"
    return f"{us / 1000:.3f}ms"


def _x(v) -> str:
    return "-" if v is None else f"{v:.3f}x"


def _pct(row, key, label_key) -> str:
    return f"{row[key]:.1f}%" if key in row else "-"


def _sol(row) -> str:
    """The measured SOL share (``84.1%``, ``LB`` when launch-bound), or ``-``."""
    if "pct_sol" not in row:
        return "-"
    return f"{row['pct_sol']:.1f}%" + (" LB" if row.get("launch_bound") else "")


def _sol_note(shapes: dict) -> list:
    rows = [r for r in shapes.values() if "pct_sol" in r]
    if not rows:
        return []
    lims = sorted({str(r.get("sol_limit")) for r in rows})
    return ["  (%SOL: the board's measured speed of light (sol.json, set by "
            + ", ".join(lims) + ") over the time"
            + ("; LB: launch-bound, the launch and the timer set the time"
               if any(r.get("launch_bound") for r in rows) else "") + ")"]


def _trim(s: str, n: int = 240) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _gpu_line(gpu: dict, calls: list, wall) -> str:
    bits = []
    if gpu.get("uuid"):
        bits.append(f"gpu {gpu['uuid'][:8]} {gpu.get('device_name') or ''}".rstrip())
    if gpu.get("sm_mhz"):
        lo, hi = gpu["sm_mhz"]
        bits.append(f"sm {lo:g} MHz" if lo == hi else f"sm {lo:g}-{hi:g} MHz")
    n = sum(1 for c in calls if c.get("what") in core.CALLS)
    if calls:
        bits.append(f"{n} GPU call{'s' if n != 1 else ''}")
    if wall is not None:
        bits.append(f"{wall:.1f} s")
    return " · ".join(bits)


def _priced(shapes: dict, board) -> tuple:
    """``(shapes, lines)``: a row priced before the reported case names no board and was priced on its arch's
    row, the RTX PRO 6000's (score.BOARDS), so its SOL percents stand when ``board``, the board
    the record ran on, is that one; otherwise they are dropped and a line says so."""
    drop = ("pct_bw", "pct_flops", "pct_sol", "launch_bound")
    from kernelbox.climb.score import BOARDS
    old = [] if board in BOARDS.values() else [
        n for n, r in shapes.items() if "board" not in r and any(k in r for k in drop)]
    out = {n: {k: v for k, v in r.items() if k not in drop} if n in old else r
           for n, r in shapes.items()}
    return out, ([f"  (SOL of {', '.join(old)}: priced before #2184 against another board's "
                  f"roof than {board or 'the unknown board it ran on'})"] if old else [])


def render_shapes(shapes: dict, *, try_rec=True, board=None) -> list:
    if not shapes:
        return []
    shapes, unpriced = _priced(shapes, board)
    if try_rec:
        out = ["  %-10s %-10s %-10s %-8s %-12s %-8s %-7s %-9s %s" % (
            "shape", "cand", "incumbent", "speedup", "call", "vs base", "SOL bw", "SOL flops",
            "%SOL")]
        for name, r in shapes.items():
            out.append("  %-10s %-10s %-10s %-8s %-12s %-8s %-7s %-9s %s" % (
                name + ("*" if r.get("target") else ""), _fmt_us(r.get("cand_us")),
                _fmt_us(r.get("inc_us")), _x(r.get("speedup")), r.get("call", "-"),
                _x(r.get("vs_base")), _pct(r, "pct_bw", "bw_peak"),
                _pct(r, "pct_flops", "flops_peak"), _sol(r)))
        return (out + _split_line(shapes, "cand_kernel_us", "cand_gap_us") + _sol_note(shapes)
                + _roof_note(shapes) + unpriced)
    out = ["  %-10s %-10s %-9s %-8s %-7s %-9s %s" % ("shape", "time", "±ci95", "vs base",
                                                   "SOL bw", "SOL flops", "%SOL")]
    for name, r in shapes.items():
        out.append("  %-10s %-10s %-9s %-8s %-7s %-9s %s" % (
            name, _fmt_us(r.get("us", r.get("cand_us"))),
            _fmt_us(r.get("ci95_us", r.get("cand_ci95_us"))), _x(r.get("vs_base")),
            _pct(r, "pct_bw", "bw_peak"), _pct(r, "pct_flops", "flops_peak"), _sol(r)))
    return (out + _split_line(shapes, "kernel_us", "gap_us") + _sol_note(shapes)
            + _roof_note(shapes) + unpriced)


def _roof_note(shapes: dict) -> list:
    """A line naming each SOL column's roof when it is not a peak measured on the board (a bare
    name): a catalog figure such as the vendor's DRAM spec, a number the task gave, or no roof,
    when the column shows "-"."""
    bits = []
    for col, key in (("SOL bw", "bw_peak"), ("SOL flops", "flops_peak")):
        labels = sorted({str(r[key]) for r in shapes.values() if " " in str(r.get(key, ""))})
        if labels:
            bits.append(f"{col}: {', '.join(labels)}")
    return ["  (" + "; ".join(bits) + ")"] if bits else []


def _split_line(shapes: dict, kernel_key: str, gap_key: str) -> list:
    """A line under a shape table whose times carry a null twin's split: times per launch, SOL
    columns for the kernel alone."""
    rows = [(n, r) for n, r in shapes.items() if r.get(gap_key) is not None]
    if not rows:
        return []
    return ["  (times per launch; SOL on the kernel alone: " + ", ".join(
        "%s %s + %s launch" % (n, _fmt_us(r.get(kernel_key)), _fmt_us(r.get(gap_key)))
        for n, r in rows) + ")"]


def _kinds(u: dict) -> str:
    return ", ".join(u.get("kinds") or [str(u.get("kind"))])


def record_json(rec: dict) -> str:
    """A record as one JSON line, its ``warning`` (two builds of different math) first;
    the journal keeps its keys sorted."""
    return json.dumps({"warning": rec["warning"], **rec} if rec.get("warning") else rec,
                      default=str)


def render_record(rec: dict, *, verbose: bool = False) -> list:
    kind = rec.get("kind")
    head = f"#{rec.get('id')}"
    if rec.get("note"):
        head += f" \"{rec['note']}\""
    v = rec.get("verdict", "?")
    if v == "REFUSED":
        head += f": REFUSED by {rec.get('refused_by')}"
    elif v == "DUPLICATE":
        head += (f": DUPLICATE of #{rec.get('duplicate_of')} (same cubin and launch; not "
                 "rerun: `try --again` times it again)")
    elif v == "ERROR":
        head += f": ERROR: {rec.get('error')}"
    elif kind == "init":
        head += ": baseline verified and timed; it is the incumbent" if rec.get("accepted") \
            else f": {v}"
    else:
        head += f": {v}, " + ("ACCEPTED as the new incumbent" if rec.get("accepted")
                              else f"#{rec.get('incumbent_after')} stays the incumbent")
    unsched = rec.get("unverified_schedule")
    if unsched and v != "REFUSED":
        head += f" [UNVERIFIED schedule: {_kinds(unsched)}]"
    # a warning (two builds of different math) leads, before the verdict
    out = ([f"WARNING: {rec['warning']}"] if rec.get("warning") else []) + [head]
    for g in rec.get("gates") or []:
        det = g.get("detail") or ""
        if g.get("ok") and not verbose and g["gate"] in ("poison", "determinism"):
            det = ""
        mark = ("yes" if g.get("ok") else "no") if g["gate"] == "update" else (
            "ok" if g.get("ok") else "FAIL")
        out.append(("  %-12s %-4s %s" % (g["gate"], mark,
                                         _trim(det, 2000 if verbose else 300))).rstrip())
        if g["gate"] == "schedule" and unsched:
            # Rows the schedule was not verified on, with fixes.
            for row in bd.marker_rows(unsched, None if verbose else 3):
                if row.startswith("(+") and row.endswith(" more)"):
                    row = row[:-1] + f": kbox climb show {rec.get('id')})"
                out.append(f"  {'row':<12} {_trim(row, 2000 if verbose else 300)}")
    unv = rec.get("unverified") or []
    lacks = [u.split(":", 1)[0][len("server lacks "):] for u in unv
             if u.startswith("server lacks ")]
    if lacks and not verbose:
        # The capabilities this verdict went without.
        out.append(f"  unverified   the server lacks {', '.join(lacks)} "
                   f"(`kbox climb show {rec.get('id')}` says what each would check)")
    for u in unv:
        if verbose or not u.startswith("server lacks "):
            out.append(f"  unverified   {_trim(u, 2000 if verbose else 300)}")
    for n in rec.get("notes") or []:
        out.append(f"  note: {_trim(n, 2000 if verbose else 300)}")
    if rec.get("suspicious"):
        s = rec["suspicious"]
        out.append(f"  note: {s['speedup']:.2f}x is above the {s['threshold']:g}x "
                   "suspicion threshold: it was re-verified on fresh hidden inputs")
    out += render_shapes(rec.get("shapes") or {}, try_rec=kind == "try",
                         board=(rec.get("gpu") or {}).get("device_name"))
    for name, r in (rec.get("shapes") or {}).items():
        if r.get("why"):
            out.append(f"  {name}: {r['why']}")
    out.append("  " + _gpu_line(rec.get("gpu") or {}, rec.get("calls") or [], rec.get("wall_s")))
    return out


def _state(a):
    wd = Workdir(a.workdir)
    return wd, wd.load()


def _rows(wd, st, c: dict) -> dict:
    """The candidate's per-shape numbers in task order, with the speedup over init's baseline."""
    order = []
    try:
        from kernelbox.climb.task import FROZEN, load_task
        order = [s.name for s in load_task(wd.p("task"),
                                           frozen=wd.p(FROZEN)).shapes]
    except Exception:
        pass
    shapes = c.get("shapes") or {}
    names = [n for n in order if n in shapes] + [n for n in shapes if n not in order]
    # init's times from another L2 prep do not compare: keep only
    # a vs_base this call measured.
    stale = _prep_mismatch(st, c)
    base = {} if stale else st.get("baseline_times") or {}
    rows = {}
    for name in names:
        row = dict(shapes[name])
        if stale and row.get("base_from") != "this call":
            row.pop("vs_base", None)
            row.pop("base_us", None)
        us = row.get("cand_us", row.get("us"))
        if base.get(name) and us:
            row["vs_base"] = base[name]["mean_us"] / us
        rows[name] = row
    return rows


def _ran_on(wd, cid) -> str | None:
    """The board try ``cid`` ran on, as its record names it."""
    return next(((r.get("gpu") or {}).get("device_name") for r in reversed(wd.records())
                 if r.get("kind") in ("init", "try") and r.get("id") == cid), None)


def _prep_mismatch(st, c: dict) -> str | None:
    from rsi_core.l2_policy import l2_prep_mismatch
    return l2_prep_mismatch(core.base_l2_prep(st), core.cand_l2_prep(c))


def _base_stale(st, c: dict) -> str | None:
    """One line when vs_base is left out because candidate and baseline times came from
    different L2 preps, else None."""
    why = _prep_mismatch(st, c)
    if not why or all(s.get("base_from") == "this call"
                      for s in (c.get("shapes") or {}).values()):
        return None
    return f"  vs_base left out: the baseline's init times were {why}"


def cmd_status(a) -> int:
    wd, st = _state(a)
    recs = [r for r in wd.records() if r.get("kind") in ("init", "try")]
    tries = [r for r in recs if r.get("kind") == "try"]
    inc = st.get("incumbent")
    counts = {}
    for r in tries:
        k = r.get("verdict", "?") if r.get("verdict") != "REFUSED" else "refused"
        counts[k] = counts.get(k, 0) + 1
    t = st["task"]
    if a.json:
        print(json.dumps({"task": t, "incumbent": inc, "counts": counts,
                          "cand": st["cands"].get(str(inc)) if inc is not None else None},
                         default=str))
        return 0 if inc is not None else 1
    print(f"climb {t['name']} ({t['arch']}, entry {t['entry']}) in {wd.path}")
    if inc is None:
        print("init has not finished: kbox climb init <task-dir> --workdir W --force")
        return 1
    c = st["cands"][str(inc)]
    res = c.get("resources") or {}
    print(f"incumbent #{inc} \"{c.get('note', '')}\" ({c.get('kind')}"
          + (f", {res['regs']} regs" if "regs" in res else "") + ")"
          + (f", launch {c['launch']}" if c.get("launch") else "")
          + f"; {len(tries)} tries: " + (", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
                                         or "none yet"))
    if c.get("unverified_schedule"):
        print("  " + _unverified_line(c["unverified_schedule"]))
    vline = cvalidate.line(c.get("validation"), c.get("unverified_schedule"))
    if vline:
        print("  " + vline)
    for line in render_shapes(_rows(wd, st, c), try_rec=False, board=_ran_on(wd, inc)):
        print(line)
    if _base_stale(st, c):
        print(_base_stale(st, c))
    if tries:
        lines = render_record(tries[-1])
        warned = bool(tries[-1].get("warning"))
        print("last: " + lines[int(warned)])
        if warned:
            print("  " + lines[0])
    try:
        from kernelbox.climb.task import FROZEN, load_task
        base_arm = load_task(wd.p("task"), frozen=wd.p(FROZEN)).timing["baseline_arm"]
    except Exception:
        base_arm = True             # unknown: name the baseline too
    marked = core.marked_cands(st, [inc] + ([0] if inc != 0 and base_arm else []))
    print(f"next: kbox climb try <candidate.cu> --note \"idea\" -w {wd.path}"
          + (f" {core.ALLOW_UNVERIFIED} ({marked})" if marked else ""))
    return 0


def _log_line(r: dict) -> str:
    if r.get("kind") == "validate":
        ev = r.get("validation") or {}
        return "#%-3s = VALIDATE %-13s %s" % (r.get("id"), r.get("verdict") or "?",
                                              _trim(ev.get("label") or r.get("error") or "", 200))
    v = r.get("verdict", "?")
    if v == "REFUSED":
        v = f"REFUSED:{r.get('refused_by')}"
    star = "*" if r.get("accepted") else " "
    if r.get("unverified") and v in ("FASTER", "BASELINE", "PARITY", "SLOWER",
                                     "INCONCLUSIVE"):
        v += "?"  # the server could not fully check this verdict
    u = r.get("unverified_schedule")
    if u:
        # Refused by the schedule gate, or run with --allow-unverified.
        v += (f"({_kinds(u)})" if r.get("refused_by") == "schedule"
              else f" UNVERIFIED({_kinds(u)})")
    note = (r.get("note") or "")[:28]
    bits = []
    for name, s in (r.get("shapes") or {}).items():
        if "speedup" in s:
            bits.append(f"{name} {s['speedup']:.3f}x")
        elif "us" in s:
            bits.append(f"{name} {_fmt_us(s['us'])}")
    return "#%-3s %s %-22s %-30s %s" % (r.get("id"), star, v, f'"{note}"', " ".join(bits))


def cmd_log(a) -> int:
    wd = Workdir(a.workdir)
    wd.load()
    recs = [r for r in wd.records() if r.get("kind") in ("init", "try", "validate")]
    recs = recs[-a.n:] if a.n else recs
    if a.json:
        for r in recs:
            print(record_json(r))
        return 0
    for r in recs:
        print(_log_line(r))
    return 0


def cmd_best(a) -> int:
    if a.launch_for and not a.launch:
        print("kbox climb best: error: --for names the tool --launch's flags are for, so it "
              "needs --launch SHAPE", file=sys.stderr)
        return 2
    wd, st = _state(a)
    inc = st.get("incumbent")
    if inc is None:
        print("no incumbent yet")
        return 1
    c = st["cands"][str(inc)]
    d = wd.cand_dir(inc)
    src = os.path.join(d, "source.cu")
    if a.launch:
        print(launch_flags(wd, st, inc, a.launch, gpu_flag=_GPU_FLAG[a.launch_for or "run"]))
        if c.get("unverified_schedule"):
            # stdout feeds $(...): the mark goes to stderr.
            print(f"kbox climb: #{inc}: " + _unverified_line(c["unverified_schedule"]),
                  file=sys.stderr)
        return 0
    if a.json:
        print(json.dumps({"id": inc, **c, "dir": d,
                          "source": src if os.path.isfile(src) else None}, default=str))
        return 0
    print(f"incumbent #{inc} \"{c.get('note', '')}\": {c.get('kind')} {c['sha256'][:12]}"
          + (f", launch {c['launch']}" if c.get("launch") else ""))
    if c.get("unverified_schedule"):
        print("  " + _unverified_line(c["unverified_schedule"]))
        for row in bd.marker_rows(c["unverified_schedule"], 3):
            print(f"    {_trim(row)}")
    vline = cvalidate.line(c.get("validation"), c.get("unverified_schedule"))
    if vline:
        print("  " + vline)
    print(f"  cubin  {os.path.join(d, 'kernel.cubin')}")
    if os.path.isfile(src):
        print(f"  source {src}")
    for line in render_shapes(_rows(wd, st, c), try_rec=False, board=_ran_on(wd, inc)):
        print(line)
    if _base_stale(st, c):
        print(_base_stale(st, c))
    if a.source and os.path.isfile(src):
        with open(src) as f:
            print(f.read())
    return 0


def _unverified_line(u: dict, how: str = "kept") -> str:
    """A verified candidate's mark (``status``, ``best``, ``why``)."""
    return (f"UNVERIFIED schedule ({_kinds(u)}), {how} under {core.ALLOW_UNVERIFIED}: "
            f"not guaranteed. {_trim(u.get('reason') or '', 200)}")


# How each tool that takes ``best --launch``'s flags names the GPU: kbox run and kbox sass ab
# --remote say --gpu-type, kbox compileiq start says --gpu.
_GPU_FLAG = {"run": "--gpu-type", "compileiq": "--gpu"}


def launch_flags(wd, st: dict, cid: int, shape_name: str, gpu_flag: str = "--gpu-type") -> str:
    """``kbox run``'s launch flags for candidate ``cid`` on one shape, the args saved to
    ``launch/NNNN-<shape>/args.json``: one launch for ``kbox run``, ``kbox sass ab --remote``
    and ``kbox compileiq start``. A pinned climb's flags name its GPU with ``gpu_flag``, since
    its grid is sized for that GPU's count."""
    from kernelbox.climb import why
    from kernelbox.climb.task import launch_of
    task = core.Climber(wd.path)._snapshot_task(st)
    shape = task.shape(shape_name)
    ln = launch_of(shape, st["cands"][str(cid)].get("launch") or {}, task.num_sms)
    path = why.args_file(shape, wd.p("launch", f"{cid:04d}-{shape.name}"))
    flags = ["--kernel", task.entry, "--grid", ",".join(map(str, ln["grid"])),
             "--block", ",".join(map(str, ln["block"]))]
    if ln["smem"]:
        flags += ["--smem", str(ln["smem"])]
    if shape.cooperative:
        flags.append("--cooperative")
    flags += ["--args", "@" + path]
    if task.gpu_type:
        flags += [gpu_flag, task.gpu_type]
    return " ".join(shlex.quote(f) for f in flags)


def _launches(task, launch) -> dict | None:
    """A candidate's own ``launch`` resolved on every shape of ``task``, the one the command
    loaded, ``{shape: {grid, block, smem}}``; None when it has none (the task's launch holds) or
    it does not resolve (its try was refused for it)."""
    from kernelbox.climb.task import launch_of
    if not launch or task is None:
        return None
    try:
        return {s.name: launch_of(s, launch, task.num_sms) for s in task.shapes}
    except TaskError:
        return None


def _shown_task(wd, st: dict, *, strict: bool):
    """The task show reads its launches, its pin and its --gpu-type check from, loaded once. Only
    a record with its own launch needs it to load: otherwise a task that does not load shows no
    pin (None)."""
    try:
        return core.Climber(wd.path)._snapshot_task(st)
    except (core.ClimbError, OSError):
        if strict:
            raise
        return None


def cmd_show(a) -> int:
    wd = Workdir(a.workdir)
    st = wd.load()
    recs = [r for r in wd.records() if r.get("kind") in ("init", "try") and r.get("id") == a.id]
    if not recs:
        print(f"no record #{a.id}", file=sys.stderr)
        return 2
    r = recs[-1]
    c, kept = r.get("candidate") or {}, st["cands"].get(str(a.id)) or {}
    launch = c.get("launch", kept.get("launch"))
    task = _shown_task(wd, st, strict=bool(a.json and launch)) if a.json or a.gpu_type else None
    # --gpu-type refuses another GPU than a pinned climb's, as try does (KernelScope's climb load)
    _pinned_gpu_type(getattr(task, "gpu_type", None), getattr(task, "num_sms", None), a.gpu_type)
    if a.json:
        # with the nvcc flags it built with, so a build elsewhere (KernelScope's climb load) makes
        # the same bytes (the baseline's and an older journal's tries' are in climb.json only),
        # and its own launch on each shape, as KernelScope's run and ktime take it
        flags = c.get("nvcc_flags", kept.get("nvcc_flags"))
        launches = _launches(task, launch)
        print(record_json(dict(r, **({"nvcc_flags": flags} if flags is not None else {}),
                               **({"launches": launches} if launches else {}),
                               **_pin_field(task))))
    else:
        print("\n".join(render_record(r, verbose=True)))
        if r.get("candidate"):
            print(f"  candidate {r['candidate']}")
        if r.get("path"):
            print(f"  from {r['path']}; kept in {wd.cand_dir(r['id'])}")
    return 0


def cmd_variants(a) -> int:
    wd, st = _state(a)
    from kernelbox.climb.task import FROZEN, load_task
    task = load_task(wd.p("task"), frozen=wd.p(FROZEN))
    print("hidden input variants (each float input redrawn with a secret seed):")
    for i, v in enumerate(task.check.input_variants, 1):
        vs = task.check.spec(v)
        how = []
        if vs.get("variant") and vs["variant"] != v:
            how.append(vs["variant"])
        if vs.get("inputs"):
            how.append("on " + ", ".join(vs["inputs"]))
        if vs.get("args"):
            how.append("rebinds " + ", ".join(
                sorted({task.shapes[0].args[int(k)].name
                        for sh in task.shapes
                        for k in (sh.variant_args.get(v) or {})})))
        if vs.get("build"):
            how.append(f"built by {vs['build']}() on the host")
        print(f"  {i}: {v}" + (f" ({'; '.join(how)})" if how else ""))
    wd.append({"kind": "reveal", "id": None, "note": "hidden variants shown"})
    return 0


def _same_gpu(x: str, y: str) -> bool:
    from kerneltools.gpu_catalog import normalize_gpu_label
    return normalize_gpu_label(x).lower() == normalize_gpu_label(y).lower()


def _pinned_gpu_type(pinned: str | None, frozen_n, flag: str | None) -> str | None:
    """The gpu_type a climb command sends. A climb whose task was sized for one GPU at init,
    ``pinned`` (an arch whose GPUs differ in SM count, Task.gpu_type), with its ``frozen_n``
    SMs, runs on that GPU: no --gpu-type means it, and another is refused, since the frozen
    launches would run on another SM count. The refusal states facts only."""
    if not pinned:
        return flag
    if flag and not _same_gpu(flag, pinned):
        raise core.ClimbError(
            f"this climb is pinned to the {pinned}, frozen for {frozen_n} SMs, and was asked "
            f"for --gpu-type {flag} instead", exit_code=core.EXIT_REFUSED)
    return pinned


def _pin_field(task) -> dict:
    """``{"gpu_type": ..., "num_sms": ...}`` for a pinned climb's JSON: its GPU and the SM count
    its task is frozen for, from the task whose launches it prints, so a caller checks a
    boundary against the count kbox climb checks."""
    pinned = getattr(task, "gpu_type", None)
    return {"gpu_type": pinned, "num_sms": task.num_sms} if pinned else {}


def _pin_gpu_type(a) -> None:
    """Refuse a --gpu-type the climb is not pinned to before any work, from the workdir's frozen
    reply. Only this early refusal reads the pin there: a command runs on the GPU of the task it
    loaded (_climber), so a forced init in between replaces the whole task, never half of it."""
    from kernelbox.climb.task import frozen_pin
    _pinned_gpu_type(*frozen_pin(a.workdir), a.gpu_type)


def _check_served_count(task, remote) -> None:
    """A pinned climb's frozen count must be the count the boundary serves for that GPU: a local
    board is served under the catalog label of its arch with its own count (a local L40S as the
    L4, with 142 SMs), and launches frozen for 58 SMs must not run on it. The pin and the count
    are the loaded ``task``'s."""
    pinned, frozen_n = getattr(task, "gpu_type", None), getattr(task, "num_sms", None)
    if not pinned:
        return
    rows = (remote.served_catalog() or {}).get("gpus") or []
    row = next((g for g in rows if isinstance(g, dict)
                and isinstance(g.get("gpu_type"), str) and _same_gpu(g["gpu_type"], pinned)), None)
    served = (row or {}).get("num_sms")
    if served != frozen_n:
        raise core.ClimbError(
            f"this climb's task is sized for the {pinned}'s {frozen_n} SMs, and this boundary "
            + (f"serves the {pinned} with {served} SMs" if served else
               f"gives no SM count for the {pinned}")
            + " (a local board is served under its arch's catalog label, with its own count): "
              "refused rather than run launches sized for another SM count",
            exit_code=core.EXIT_REFUSED)


def _remote_factory(a, loaded=lambda: None):
    """What makes a climb command's Remote on its first GPU call: on the GPU of the task the
    command loaded (``loaded()``, its Climber.loaded_task), checked against that task's count,
    and naming that GPU on the wire only when it is not the boundary's default with that count.
    The pin and the count come from one frozen task, and the workdir is not read again for
    either, so a forced init in between replaces the whole task, never mixes two."""
    def make():
        task = loaded()
        if task is None and getattr(a, "workdir", None):
            # fail closed: a GPU call before the command loaded its task would skip its pin
            from kernelbox.climb.task import frozen_gpu_type
            pinned = frozen_gpu_type(a.workdir)
            if pinned:
                raise core.ClimbError(
                    f"this climb is pinned to the {pinned}, and a GPU call came before the "
                    "command loaded its task, so neither the GPU nor its count is checked: "
                    "refused", exit_code=core.EXIT_REFUSED)
        remote = rr.Remote(a.boundary, priority=a.priority,
                           gpu_type=_pinned_gpu_type(getattr(task, "gpu_type", None),
                                                     getattr(task, "num_sms", None), a.gpu_type),
                           timeout_s=a.call_timeout_s, prog="kbox climb",
                           check_served_count=False)
        try:
            _check_served_count(task, remote)
            if getattr(task, "gpu_type", None):
                # A pinned climb names its GPU on the wire only where a request naming none
                # would land elsewhere: a standard token is refused any gpu_type not opened to
                # it, the default's own name included (mcp/help/traps.md), so the boundary's
                # default GPU with the frozen count goes unnamed, as a request for it does.
                from kerneltools.gpu_catalog import omitted_gpu_type_serves
                if omitted_gpu_type_serves(remote.served_catalog(), task.arch, task.num_sms):
                    remote.gpu_type = None
        except BaseException:
            remote.close()
            raise
        return remote
    return make


def _climber(a) -> core.Climber:
    """The command's Climber, whose Remote takes the task the command loaded."""
    cl = core.Climber(a.workdir, remote_factory=_remote_factory(a, lambda: cl.loaded_task),
                      power=getattr(a, "power", True))
    return cl


def _launch_override(a) -> dict:
    out = {}
    for k in ("grid", "block", "smem"):
        v = getattr(a, k, None)
        if v is not None:
            out[k] = int(v) if v.isdigit() else v
    return out


def _task_dir_of(path: str) -> str:
    """``init`` takes a task directory, or its ``task.toml``."""
    if os.path.isfile(path):
        if os.path.basename(path) != "task.toml":
            raise TaskError(f"{path}: a task's plan is the task.toml of its "
                            "own directory (with baseline.cu and ref.py)")
        return os.path.dirname(os.path.abspath(path))
    return path


def cmd_init(a) -> int:
    cl = _climber(a)
    rec = cl.init(_task_dir_of(a.task_dir), force=a.force,
                  allow_unverified=a.allow_unverified, arch=a.arch,
                  gpu_type=getattr(a, "gpu_type", None))
    if a.json:
        print(record_json(rec))
    else:
        print("\n".join(render_record(rec)))
    return core.EXIT_ACCEPTED if rec.get("accepted") else core.EXIT_REFUSED


def cmd_try(a) -> int:
    _pin_gpu_type(a)
    cl = _climber(a)
    rec = cl.try_(a.candidate, note=a.note or "", launch=_launch_override(a),
                  flags=a.nvcc_flag or (), reveal=a.reveal, again=a.again,
                  allow_unverified=a.allow_unverified)
    if a.json:
        # with its own launch on each shape, as show --json gives it, and the GPU, both from the
        # task the try loaded under its lock
        launches = _launches(cl.loaded_task, (rec.get("candidate") or {}).get("launch"))
        print(record_json(dict(rec, **({"launches": launches} if launches else {}),
                               **_pin_field(cl.loaded_task))))
    else:
        print("\n".join(render_record(rec)))
    if rec.get("accepted"):
        return core.EXIT_ACCEPTED
    return core.EXIT_REFUSED if rec.get("verdict") == "REFUSED" else core.EXIT_NOT_FASTER


def render_validate(rec: dict) -> list:
    """A validation record: the label, then per shape what ran."""
    ev = rec.get("validation") or {}
    out = [f"#{rec.get('id')} VALIDATE {rec.get('verdict')}: {ev.get('label', '')}"]
    if ev.get("why"):
        out.append(f"  why          {_trim(ev['why'], 600)}")
    out.append("  %-9s %-10s %-8s %-9s %-6s %-8s %s" % (
        "shape", "warps/SMSP", "CTAs/SM", "launches", "wrong", "unstable", "proven"))
    for name, s in (ev.get("shapes") or {}).items():
        out.append("  %-9s %-10s %-8s %-9s %-6s %-8s %s" % (
            name, s.get("warps_per_smsp", "-"), s.get("ctas_per_sm", "-"),
            s.get("launches", "-"), s.get("wrong", "-"), s.get("unstable", "-"),
            s.get("proven_launches") if s.get("proven_launches") is not None else "-"))
    for p in ev.get("pairs") or []:
        out.append(f"  pair         {p.get('form')} {'/'.join(p.get('classes') or [])} at "
                   f"{p.get('observed')} (contract {p.get('contract')}, {p.get('sites')} site(s))")
    gpu = ev.get("gpu") or {}
    # Calls on several GPUs: no single uuid.
    gid = gpu.get("uuid") or ",".join(str(u)[:8] for u in gpu.get("uuids") or []) or None
    out.append(f"  evidence     gpu {gid} driver {gpu.get('driver')}; law "
               f"{ev.get('law_digest')}; cubin {str(ev.get('cubin_sha256'))[:16]}; "
               f"reference {str(ev.get('reference_sha256'))[:16]} = {ev.get('reference_posture')}")
    cost = ev.get("cost") or {}
    out.append(f"  cost         {cost.get('gpu_s')} GPU s, {cost.get('wall_s')} s wall, "
               f"{cost.get('calls')} calls")
    if ev.get("unproven"):
        out.append(f"  UNPROVEN     {ev['unproven']}")
    if ev.get("kind") == "below_contract":
        out.append("  label        below_contract, guaranteed: false (a clean validation "
                   "never clears it; a new timing law or driver needs a new one)")
    return out


def cmd_validate(a) -> int:
    _pin_gpu_type(a)
    cl = _climber(a)
    rec = cvalidate.run(cl, unsafe=a.unsafe, max_trust=a.max_trust, launches=a.launches,
                        force=a.force, shape=a.shape)
    if a.json:
        print(record_json(rec))
    else:
        print("\n".join(render_validate(rec)))
    v = rec.get("verdict")
    return 0 if v == "clean" else 1 if v == "FAILED" else core.EXIT_REFUSED


def cmd_why(a) -> int:
    from kernelbox.climb import why
    _pin_gpu_type(a)
    cl = _climber(a)
    st = cl.wd.load()
    task = cl._snapshot_task(st)
    shape = task.shape(a.shape) if a.shape else task.shape(task.targets[0])
    if a.candidate and os.path.isfile(a.candidate):
        # An untried file builds here with its own climb-launch in its own directory (why takes no
        # lock, and a shared dir could swap bytes between the gate and ktime).
        import tempfile
        os.makedirs(cl.wd.p("why"), exist_ok=True)
        cdir = tempfile.mkdtemp(prefix="build-", dir=cl.wd.p("why"))
        try:
            b = bd.build_candidate(a.candidate, cdir, task, toolchain=cl.tc)
        except bd.BuildError as e:
            print(f"build: {e}", file=sys.stderr)
            return 2
        marker = b.unverified_schedule
        if marker:
            u = marker
            if not a.allow_unverified:
                print(f"schedule: {bd.marker_summary(u)}. Not run: pass "
                      f"{core.ALLOW_UNVERIFIED} to run it, marked UNVERIFIED", file=sys.stderr)
                for row in bd.marker_rows(u, 3):
                    print(f"  {_trim(row)}", file=sys.stderr)
                return 2
            print(f"note: {bd.marker_summary(u)} (run under {core.ALLOW_UNVERIFIED})")
        cand, label = core.Cand(-1, b.cubin, b.launch, b.kind), os.path.basename(a.candidate)
        tag = "file-" + b.sha256[:10]
        if b.math:
            from kernelbox._remote_report import math_line
            print(math_line(b.math))
    else:
        cid = st["incumbent"] if a.candidate in (None, "incumbent") else (
            0 if a.candidate == "baseline" else int(a.candidate.lstrip("#")))
        if str(cid) not in st["cands"]:
            # a refused try keeps its id, so say what became of it (round 2 of the agent UX pass)
            was = next((r for r in cl.wd.records()
                        if r.get("kind") == "try" and r.get("id") == cid), None)
            src = os.path.join(cl.wd.cand_dir(cid), "source.cu")
            head = (_trim(next(x for x in render_record(was) if x.startswith("#")), 200)
                    if was else f"#{cid} is no try in this workdir")
            dup = (was or {}).get("duplicate_of")
            print(f"{head}: not a verified candidate (verified: "
                  f"{', '.join('#' + k for k in sorted(st['cands'], key=int))}); "
                  + (f"it is #{dup}'s cubin and launch: why --candidate {dup}" if dup is not None
                     else f"pass its source, {src}, to look at it anyway" if was and
                     os.path.isfile(src) else "or pass a .cu/.cubin path"), file=sys.stderr)
            return 2
        cand, label, tag = cl._cand(st, cid), f"#{cid}", "%04d" % cid
        cdir = cl.wd.cand_dir(cid)
        u = marker = st["cands"][str(cid)].get("unverified_schedule")
        if u:
            if not a.allow_unverified:
                print(f"#{cid}: {bd.marker_summary(u)}. Not run: pass "
                      f"{core.ALLOW_UNVERIFIED} to run it, marked UNVERIFIED", file=sys.stderr)
                return 2
            print(f"note: #{cid}: " + _unverified_line(u, "run"))
    out_dir = cl.wd.p("why", f"{tag}-{shape.name}")
    rc_ = 0
    try:
        if task.gpu_type:
            # A pinned climb: ktime and NCU run on the GPU of the task why loaded, and that GPU
            # must serve the task's count, as for try (the Remote's factory checks it) before
            # anything runs.
            try:
                cl.remote()
            except rr.RemoteRunError as e:
                raise core.ClimbError(f"[{e.stage}] {e}") from None
        print(f"why {label} on shape {shape.name} (args as written)", flush=True)
        if not a.ncu_only:
            # a pinned climb's ktime goes to the GPU and the boundary its check asked; an
            # unpinned one's names neither, so it runs where the environment points
            rc_, text = why.ktime(task, shape, cand, cdir, out_dir, classes=a.classes,
                                  gpu_type=task.gpu_type,
                                  boundary=a.boundary if task.gpu_type else None)
            print(text)
            if rc_ and not a.ncu:
                # ktime cannot instrument every kernel; NCU needs no instrumentation.
                print(f"next: kbox climb why -w {a.workdir} --candidate "
                      f"{a.candidate or 'incumbent'} --shape {shape.name} --ncu-only", flush=True)
        if a.ncu or a.ncu_only:
            try:
                print(why.ncu(cl.remote(), task, shape, cand))
            except (ValueError, rr.RemoteRunError) as e:
                print(f"ncu: {e}", file=sys.stderr)
                rc_ = rc_ or 2
    finally:
        cl.close()
    rec = {"kind": "why", "id": cand.id if cand.id >= 0 else None, "file": tag,
           "shape": shape.name, "ncu": bool(a.ncu or a.ncu_only), "rc": rc_, "out": out_dir}
    if marker:
        rec.update(unverified_schedule=marker, allow_unverified=True)
    cl.wd.append(rec)
    return rc_


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kbox climb",
        description="Hill-climb a kernel: every candidate is built, checked on "
                    "hidden inputs against the task's numpy reference, and timed "
                    "against the incumbent in interleaved rounds; it is kept only "
                    "when it is faster. See the climb topic in KernelScope MCP help.",
        epilog="try exits 0 accepted, 1 correct but not faster, 2 refused by a "
               "gate, 3 could not run.")
    sub = p.add_subparsers(dest="cmd", required=True)
    allow_help = ("run a candidate whose schedule nobody verified against the floors (a "
                  "forced or exact-audited __sass__ build, raw words, a missing report, "
                  "any .cubin), marked UNVERIFIED (not guaranteed) in the journal, "
                  "status and best; without it such a candidate is refused before the GPU")

    def common(sp, *, gpu=False, required=False):
        sp.add_argument("-w", "--workdir", required=required, default=None if required else ".",
                        help="the climb's directory (default: the current one)")
        sp.add_argument("--json", action="store_true", help="print JSON")
        if gpu:
            rr.add_boundary_args(sp)
            sp.add_argument("--no-power", dest="power", action="store_false", default=True,
                            help="do not sample the GPU's power during the timed rounds "
                                 "(benchmark.power false; by default a server with it "
                                 "reports each arm's power in the journal)")

    sp = sub.add_parser("init", help="copy a task, verify and time its baseline")
    sp.add_argument("task_dir", help="a task directory (task.toml, baseline.cu, ref.py), "
                                     "or its task.toml")
    sp.add_argument("--force", action="store_true",
                    help="start over in a workdir that already holds a climb")
    sp.add_argument("--allow-unverified", action="store_true", help=allow_help)
    sp.add_argument("--arch", default=None,
                    help="build the task for a GPU of this arch (e.g. sm_100a for a B200), not "
                         "its [task] arch; the workdir keeps it")
    common(sp, gpu=True, required=True)
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("try", help="gate, A/B and maybe accept one candidate")
    sp.add_argument("candidate", help="a .cu (nvcc; __sass__ blocks: lineinfo-split "
                                      "inline-sass) or a .cubin (whose schedule climb "
                                      "cannot read: --allow-unverified)")
    sp.add_argument("--note", default="", help="the idea, in a few words (journaled)")
    sp.add_argument("--grid", default=None, help="this candidate's grid: an expression "
                                                 "of the shape's params (e.g. 'cdiv(n, 1024)')")
    sp.add_argument("--block", default=None, help="this candidate's block (e.g. 256)")
    sp.add_argument("--smem", default=None, help="dynamic shared memory bytes (expression)")
    sp.add_argument("--nvcc-flag", action="append", default=None, metavar="FLAG",
                    help="one more nvcc flag (repeatable), e.g. --nvcc-flag=-maxrregcount=64; "
                         "a .cu builds with --use_fast_math unless --nvcc-flag=--no-fast-math; "
                         "an explicit --ftz=/--prec-div=/--prec-sqrt=/--fmad= overrides only "
                         "its own setting")
    sp.add_argument("--reveal", action="store_true",
                    help="name the hidden input variants in failure messages")
    sp.add_argument("--again", action="store_true",
                    help="run a candidate already tried (same cubin and launch) through "
                         "every gate again, e.g. after a noisy PARITY; journaled as such")
    sp.add_argument("--allow-unverified", action="store_true", help=allow_help)
    common(sp, gpu=True)
    sp.set_defaults(fn=cmd_try)

    sp = sub.add_parser("status", help="the incumbent, its numbers, the counts")
    common(sp)
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("log", help="one line per try")
    sp.add_argument("-n", type=int, default=0, help="the last N only")
    common(sp)
    sp.set_defaults(fn=cmd_log)

    sp = sub.add_parser("best", help="the incumbent: files, launch, numbers")
    sp.add_argument("--source", action="store_true", help="also print its source")
    sp.add_argument("--launch", default=None, metavar="SHAPE",
                    help="print only kbox run's launch flags for SHAPE (--kernel, --grid, "
                         "--block, --args @file, and a pinned climb's GPU), for kbox run and "
                         "kbox sass ab --remote, or with --for compileiq for kbox compileiq start")
    sp.add_argument("--for", dest="launch_for", choices=sorted(_GPU_FLAG), default=None,
                    help="with --launch: the tool the flags are for, which decides how a pinned "
                         "climb's GPU is spelled (run: --gpu-type, for kbox run and kbox sass ab "
                         "--remote; compileiq: --gpu). Default run")
    common(sp)
    sp.set_defaults(fn=cmd_best)

    sp = sub.add_parser("show", help="one try's full record")
    sp.add_argument("id", type=lambda s: int(s.lstrip("#")))
    sp.add_argument("--gpu-type", dest="gpu_type", default=None,
                    help="refuse, as try does, when the climb is pinned to another GPU (an arch "
                         "whose GPUs differ in SM count); runs nothing")
    common(sp)
    sp.set_defaults(fn=cmd_show)

    sp = sub.add_parser("why", help="ktime --quick (and --ncu) on the incumbent or a candidate")
    sp.add_argument("--candidate", default=None,
                    help="incumbent (default), baseline, a verified candidate's id, "
                         "or a .cu/.cubin file (built here, not tried)")
    sp.add_argument("--shape", default=None, help="default: the first target shape")
    sp.add_argument("--classes", default=None,
                    help="ktime --classes (e.g. global-load,barsync)")
    sp.add_argument("--ncu", action="store_true", help="also a profile_cubin_batch summary")
    sp.add_argument("--ncu-only", action="store_true", help="the NCU summary without ktime")
    sp.add_argument("--allow-unverified", action="store_true", help=allow_help)
    common(sp, gpu=True)
    sp.set_defaults(fn=cmd_why)

    sp = sub.add_parser("validate", help="stress-validate the kept incumbent once, after "
                                         "iterating (never per try): 5 occupancy shapes, "
                                         "bitwise against an ultrasafe reference")
    sp.add_argument("--unsafe", action="store_true",
                    help="validate an incumbent whose schedule nobody verified "
                         "(below_contract, exact audit findings, forced); its label stays")
    sp.add_argument("--max-trust", action="store_true",
                    help=f"{cvalidate.MAX_TRUST_LAUNCHES:,} launches per shape (final "
                         f"releases) instead of {cvalidate.DEFAULT_LAUNCHES:,}")
    sp.add_argument("--launches", type=int, default=None, help="launches per shape")
    sp.add_argument("--shape", default=None,
                    help="the task shape to launch (default: the target shape with the "
                         "most CTAs: full occupancy needs the grid)")
    sp.add_argument("--force", action="store_true",
                    help="run on a task with deterministic = false, labelled unproven")
    common(sp, gpu=True)
    sp.set_defaults(fn=cmd_validate)

    sp = sub.add_parser("variants", help="reveal the hidden input variants (journaled)")
    common(sp)
    sp.set_defaults(fn=cmd_variants)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (core.ClimbError, WorkdirError, TaskError) as e:
        if getattr(a, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}))
        else:
            print(f"kbox climb: {e}", file=sys.stderr)
        return getattr(e, "exit_code",
                       core.EXIT_REFUSED if isinstance(e, TaskError) else core.EXIT_ERROR)
    except rr.RemoteRunError as e:
        print(f"kbox climb: [{e.stage}] {e}", file=sys.stderr)
        return core.EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
