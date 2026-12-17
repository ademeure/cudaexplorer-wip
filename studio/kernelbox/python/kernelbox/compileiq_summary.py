"""The compact reading of a CompileIQ campaign for agents (``kernelbox/compileiq-summary@1``):
baseline, untuned and best timings, the validation interval, each trial's registers and spills
from ptxas ``-v``, and the commands that rebuild the winner, out of a record of tens of KB per
trial. :func:`sass_summary`, :func:`sass_profile`, :func:`trial_table` and :func:`render_tsv`
read SASS changes with the caller's nvdisasm. A CompileIQ 1.0 ACF is an opaque blob only ptxas
reads, so the SASS change is the readable effect (docs/COMPILEIQ.md)."""
from __future__ import annotations

import collections
import difflib
import hashlib
import re
import shlex
import statistics

from rsi_core.mathmode import math_mode

SCHEMA = "kernelbox/compileiq-summary@1"
CONTROLS_NOTE = ("opaque: a CompileIQ 1.0 ACF is a binary blob only ptxas reads; "
                 "no tool names the controls it sets, so read the SASS change")

_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_PROPS = re.compile(r"Function properties for (\S+)")
_REGS = re.compile(r"Used (\d+) registers")
_FRAME = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")


def resources(log: str | None) -> dict:
    """``{kernel: {registers, stack, spill_stores, spill_loads}}`` from a ptxas ``-v`` log."""
    out, current = {}, None
    for line in (log or "").splitlines():
        m = _ENTRY.search(line)
        if m:
            current = out.setdefault(m.group(1), {})
            continue
        m = _PROPS.search(line)
        if m:
            # A non-inlined device function's frame is its own.
            current = out.get(m.group(1))
            continue
        if current is None:
            continue
        m = _FRAME.search(line)
        if m:
            current.update(stack=int(m.group(1)), spill_stores=int(m.group(2)),
                           spill_loads=int(m.group(3)))
        m = _REGS.search(line)
        if m:
            current["registers"] = int(m.group(1))
    return out


def _kernel_resources(log, kernel):
    per = resources(log)
    if kernel in per:
        return per[kernel]
    return next(iter(per.values()), {}) if len(per) == 1 else {}


def _median_us(rows):
    vals = [r.get("median_us") for r in rows or () if isinstance(r, dict)]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return vals[0] if len(vals) == 1 else (statistics.median(vals) if vals else None)


def _short_version(text):
    m = re.search(r"release (\d+\.\d+), V([0-9.]+)", text or "")
    return f"ptxas V{m.group(2)}" if m else None


def apply_commands(arch: str, flags, *, nvcc_flags=None, ptx="kernel.ptx", acf="winner.acf",
                   out="tuned.cubin", source="k.cu") -> dict:
    """The commands applying a winner's controls in a normal build: ``ptxas`` rebuilds the
    campaign's PTX exactly; ``nvcc`` matches only for byte-identical PTX, so it takes the math
    switches of ``nvcc_flags``, the PTX's build when the record's provenance names it (None:
    unknown, a PTX the caller built, so no guess: the line is the caller's to complete). Every
    ptxas flag, -O included, goes through ``-Xptxas``: nvcc's own ``-O`` does not reach ptxas."""
    flags = list(flags or ())
    math = (math_mode(nvcc_flags) or {}).get("flags", []) if nvcc_flags is not None else []
    xptxas = " ".join(f"-Xptxas {shlex.quote(f)}" for f in flags)
    ptxas = " ".join(["ptxas", f"-arch={arch}", "-lineinfo", *map(shlex.quote, flags),
                      "--apply-controls", shlex.quote(acf), shlex.quote(ptx), "-o", shlex.quote(out)])
    nvcc = " ".join(x for x in ["nvcc", f"-arch={arch}", "-cubin", "-lineinfo", *math, xptxas,
                                f"-Xptxas --apply-controls={shlex.quote(acf)}",
                                shlex.quote(source), "-o", shlex.quote(out)] if x)
    return {"ptxas": ptxas, "nvcc": nvcc}


def _began(record: dict):
    """When a campaign began running: ``started_at``, else ``created_at``."""
    started = record.get("started_at")
    return started if isinstance(started, (int, float)) else record.get("created_at")


def summarize(record: dict, *, top: int = 5) -> dict:
    """The compact summary of a campaign record (status or result)."""
    request_cases = ((record.get("request") or {}).get("cases")) or []
    kernel = None
    if request_cases:
        kernel = ((request_cases[0].get("item") or {}).get("func_names") or [None])[0]
    trials = record.get("trials") or []
    valid = [t for t in trials if t.get("status") == "valid" and isinstance(t.get("speedup"), (int, float))]
    rejected = collections.Counter((t.get("reason") or "rejected").split(":")[0][:80]
                                   for t in trials if t.get("status") == "rejected")
    default = record.get("default_compile") or {}
    default_res = _kernel_resources(default.get("log"), kernel)
    rows = []
    for t in sorted(valid, key=lambda t: -t["speedup"])[:top]:
        rows.append({"index": t.get("index"), "speedup": round(t["speedup"], 4),
                     **_kernel_resources(t.get("compiler_log"), kernel)})
    speeds = sorted(t["speedup"] for t in valid)
    best = record.get("best") or {}
    validation = record.get("validation") or {}
    gpu = None
    for row in record.get("baseline") or ():
        g = row.get("gpu") or {}
        if g.get("uuid"):
            gpu = {"device": g.get("device_name") or g.get("name"), "uuid": g.get("uuid")}
            break
    out = {
        "schema": SCHEMA,
        "campaign_id": record.get("campaign_id"),
        "label": record.get("label"),
        "status": record.get("status"),
        "outcome": record.get("outcome"),
        "error": record.get("error"),
        "arch": record.get("arch"),
        "kernel": kernel,
        "ptxas_flags": record.get("ptxas_flags") or [],
        "compiler": _short_version((record.get("compiler") or {}).get("version")),
        "gpu": gpu,
        # A queued campaign's wait is not its run time.
        "elapsed_s": (round(record["updated_at"] - _began(record), 1)
                      if isinstance(record.get("updated_at"), (int, float))
                      and isinstance(_began(record), (int, float)) else None),
        "rate_limited": record.get("rate_limited"),
        "baseline_us": _median_us(record.get("baseline")),
        "default_us": _median_us(default.get("measurements")),
        "default_resources": default_res,
        # compileiq_status pages the trials; its trial_count is the total
        "trials": {"count": record.get("trial_count", len(trials)), "valid": len(valid),
                   "rejected": dict(rejected),
                   # a status page: the counts below cover these trials only
                   "read": len(trials),
                   "budget": (record.get("budget") or {}).get("trials"),
                   "speedup": ({"min": round(speeds[0], 4),
                                "median": round(statistics.median(speeds), 4),
                                "max": round(speeds[-1], 4)} if speeds else None)},
        "top": rows,
        "best": ({"index": best.get("index"),
                  "speedup_search": round(best["speedup"], 4) if isinstance(best.get("speedup"), (int, float)) else None,
                  **_kernel_resources(best.get("compiler_log"), kernel)} if best else None),
        "validation": ({"validated": validation.get("validated"),
                        "rounds": ((validation.get("cases") or [{}])[0]).get("rounds"),
                        "cases": [{"baseline_us": round(c["baseline_us"], 3),
                                   "candidate_us": round(c["candidate_us"], 3),
                                   "speedup": round(c["speedup"], 4),
                                   "ci99": [round(x, 4) for x in c["speedup_ci99"]]}
                                  for c in validation.get("cases") or ()]}
                       if validation else None),
        "controls": CONTROLS_NOTE,
        # Place in line (null once it runs).
        "queue": ({"position": record["queue_position"], "length": record.get("queue_length"),
                   "waiting_for": record.get("waiting_for")}
                  if record.get("queue_position") else None),
    }
    winner = record.get("winner")
    if winner:
        out["winner"] = {"acf_sha256": winner.get("acf_sha256"),
                         "cubin_sha256": winner.get("cubin_sha256"),
                         "apply": apply_commands(
                             record.get("arch") or "sm_XX", record.get("ptxas_flags"),
                             nvcc_flags=(record.get("provenance") or {}).get("nvcc_flags"))}
    return out


def _us(v):
    return "?" if v is None else f"{v:.3f} µs"


def _res(r):
    if not r:
        return ""
    spill = r.get("spill_stores", 0) + r.get("spill_loads", 0)
    return f"{r.get('registers', '?')} regs" + (f", {r.get('spill_stores')}/{r.get('spill_loads')} B spill st/ld" if spill else "")


def queue_text(q: dict) -> str:
    """``2 of 3 in line · waiting for ...``: a queued campaign's place."""
    return (f"{q.get('position')} of {q.get('length') or '?'} in line"
            + (f" · waiting for {q['waiting_for']}" if q.get("waiting_for") else ""))


def render(s: dict) -> list[str]:
    """The summary as a few lines of text."""
    lines = [f"{s.get('campaign_id')}  {s.get('status')}"
             + (f" · {s['outcome'].replace('_', ' ')}" if s.get("outcome") else "")
             + (f" · {s['elapsed_s']:.0f} s" if s.get("elapsed_s") is not None else "")]
    if s.get("label"):
        lines.append(f"  {s['label']}")
    if s.get("queue"):
        # Nothing ran yet: its place is all there is to say.
        return lines + [f"  queued: {queue_text(s['queue'])}"]
    where = " · ".join(x for x in (s.get("arch"), s.get("compiler"),
                                   (s.get("gpu") or {}).get("device"),
                                   (s.get("gpu") or {}).get("uuid")) if x)
    if where:
        lines.append(f"  {where}")
    if s.get("error"):
        lines.append(f"  error: {s['error']}")
    rl = s.get("rate_limited")
    if rl:
        lines.append(f"  throttled by the GPU rate limit {rl.get('waits')} times ({rl.get('seconds')} s)")
    lines.append(f"  baseline (your cubin) {_us(s.get('baseline_us'))} · untuned ptxas "
                 f"{_us(s.get('default_us'))} {_res(s.get('default_resources'))} (one unpaired run each)")
    t = s.get("trials") or {}
    sp = t.get("speedup")
    partial = t.get("read") is not None and t.get("count") is not None and t["read"] < t["count"]
    lines.append(f"  trials {t.get('count')}/{t.get('budget')}"
                 + (f" (the {t['read']} read here)" if partial else "") + f": {t.get('valid')} valid"
                 + (f", {sum(t['rejected'].values())} rejected ({'; '.join(f'{k} x{v}' for k, v in t['rejected'].items())})" if t.get("rejected") else "")
                 + (f" · search speedup min {sp['min']:.3f}× median {sp['median']:.3f}× max {sp['max']:.3f}×" if sp else ""))
    if s.get("top"):
        lines.append("  top: " + " · ".join(f"#{r['index']} {r['speedup']:.3f}× {_res(r)}".rstrip()
                                             for r in s["top"]))
    v = s.get("validation")
    if v:
        for c in v.get("cases") or ():
            lines.append(f"  validation ({v.get('rounds')} paired rounds): {c['baseline_us']:.3f} → "
                         f"{c['candidate_us']:.3f} µs · {c['speedup']:.3f}× · 99% CI "
                         f"{c['ci99'][0]:.3f}–{c['ci99'][1]:.3f}×"
                         + (" · VALIDATED" if v.get("validated") else " · not validated"))
    lines.append(f"  controls: {s.get('controls')}")
    w = s.get("winner")
    if w:
        lines.append(f"  apply: {w['apply']['ptxas']}")
        lines.append(f"     or: {w['apply']['nvcc']}  (same SASS only from the same PTX)")
    return lines



def _rows(cubin_path: str, kernel: str | None):
    """[(opcode, text, stall, yield, 16-byte encoding)] of one kernel,
    from nvdisasm and the cubin."""
    from kerneltools import sassedit as _se_api
    data = open(cubin_path, "rb").read()
    text = _se_api.disasm_text(cubin_path, kernel)
    if not text:
        raise ValueError("the SASS summary needs nvdisasm (CUDA 13.5, the ISA oracle) on PATH or NVDISASM")
    by_idx = _se_api.disasm_by_idx(text)
    rows = []
    for idx, _off, enc in _se_api.CubinText(data).instructions(kernel):
        ins = by_idx.get(idx, "")
        body = _se_api.strip_pred(ins).strip()
        op = body.split()[0].rstrip(";") if body else "?"
        ctrl = _se_api.decode_control(enc)
        rows.append((op, ins, ctrl["stall"], ctrl["yield"], enc))
    # NOPs after the trailing self-``BRA`` are padding.
    while rows and rows[-1][0] == "NOP":
        rows.pop()
    if len(rows) > 1 and rows[-1][0] == "BRA" and rows[-2][0] == "EXIT":
        rows.pop()
    return rows


def _mix(rows):
    """The base-opcode counts (modifiers dropped) of ``_rows``' rows."""
    return collections.Counter(r[0].split(".")[0] for r in rows)


def opcode_delta(mix_a, mix_b) -> dict:
    """``{opcode: count in b - count in a}`` for changed opcodes, largest first."""
    delta = {op: mix_b[op] - mix_a[op] for op in sorted(set(mix_a) | set(mix_b))
             if mix_b[op] != mix_a[op]}
    return dict(sorted(delta.items(), key=lambda kv: (-abs(kv[1]), kv[0])))


def sass_profile(cubin_path: str, kernel: str | None = None) -> dict:
    """One build's SASS for the trial table: instruction count, static stall cycles, base-opcode
    mix, a digest of the instruction words (equal digest, same SASS) and an address-free listing
    for ``diff -u``. Needs nvdisasm."""
    from kerneltools import sassedit as _se_api
    rows = _rows(cubin_path, kernel)
    return {"instructions": len(rows), "stall_cycles": sum(r[2] for r in rows),
            "mix": _mix(rows),
            "words_sha256": hashlib.sha256(b"".join(r[4] for r in rows)).hexdigest(),
            "listing": "".join(f"{r[1]:<64} {_se_api.control_str(r[4])}\n" for r in rows)}


def delta_text(delta: dict, most: int = 8) -> str:
    """``LDS-8 FFMA+4 ...``: the largest opcode-count changes, compactly."""
    items = list(delta.items())
    text = " ".join(f"{op}{v:+d}" for op, v in items[:most])
    return text + (f" (+{len(items) - most} more)" if len(items) > most else "")


# The untuned build's row, then one per trial.
TRIAL_COLUMNS = ("trial", "status", "speedup", "registers", "spill_st", "spill_ld",
                 "instructions", "d_instructions", "stall_cycles", "d_stall_cycles",
                 "same_sass_as", "opcode_delta", "reason")


def trial_table(record: dict, indices, profiles: dict, *, kernel: str | None = None) -> list[dict]:
    """trials.tsv's rows: the untuned build, then each exported trial. ``profiles`` maps
    "default" and indices to :func:`sass_profile` (None: SASS unread). ``same_sass_as`` names an
    earlier build with the same words: equal SASS at different speedups is noise."""
    by_index = {t.get("index"): t for t in record.get("trials") or ()}
    base = profiles.get("default")

    def sass_cols(p):
        if not p:
            return {}
        cols = {"instructions": p["instructions"], "stall_cycles": p["stall_cycles"]}
        if base and p is not base:
            cols.update(d_instructions=p["instructions"] - base["instructions"],
                        d_stall_cycles=p["stall_cycles"] - base["stall_cycles"],
                        opcode_delta=delta_text(opcode_delta(base["mix"], p["mix"])))
        return cols

    def res_cols(log):
        r = _kernel_resources(log, kernel)
        return {"registers": r.get("registers"), "spill_st": r.get("spill_stores"),
                "spill_ld": r.get("spill_loads")}
    rows = [{"trial": "default", "status": "untuned",
             **res_cols((record.get("default_compile") or {}).get("log")), **sass_cols(base)}]
    seen = {base["words_sha256"]: "default"} if base else {}
    for idx in sorted(indices):
        t = by_index.get(idx) or {}
        p = profiles.get(idx)
        row = {"trial": idx, "status": t.get("status"),
               "speedup": round(t["speedup"], 4) if isinstance(t.get("speedup"), (int, float)) else None,
               **res_cols(t.get("compiler_log")), **sass_cols(p)}
        if p:
            row["same_sass_as"] = seen.setdefault(p["words_sha256"], f"#{idx}")
            if row["same_sass_as"] == f"#{idx}":
                row["same_sass_as"] = None
        if t.get("status") != "valid" and t.get("reason"):
            row["reason"] = " ".join(str(t["reason"]).split())[:160]
        rows.append(row)
    return rows


def render_tsv(rows) -> str:
    """trials.tsv: a header, then one tab-separated line per row."""
    def cell(v):
        return "" if v is None else " ".join(str(v).split())
    return "".join("\t".join(cell(r.get(c)) for c in TRIAL_COLUMNS) + "\n"
                   for r in [dict(zip(TRIAL_COLUMNS, TRIAL_COLUMNS)), *rows])


def sass_summary(cubin_a: str, cubin_b: str, *, kernel: str | None = None,
                 log_a: str | None = None, log_b: str | None = None) -> dict:
    """What changed between two builds of one kernel: instruction count,
    base-opcode mix, static stall cycles and how much opcode order survived;
    ``log_a``/``log_b`` add registers and spills."""
    ra, rb = _rows(cubin_a, kernel), _rows(cubin_b, kernel)

    seq = difflib.SequenceMatcher(a=[r[0] for r in ra], b=[r[0] for r in rb], autojunk=False)
    same = sum(bl.size for bl in seq.get_matching_blocks())
    out = {"instructions": [len(ra), len(rb)],
           "stall_cycles": [sum(r[2] for r in ra), sum(r[2] for r in rb)],
           "opcode_delta": opcode_delta(_mix(ra), _mix(rb)),
           "same_order_rows": same,
           # Control words included: nvdisasm prints no stall.
           "identical": [r[4] for r in ra] == [r[4] for r in rb]}
    if log_a is not None or log_b is not None:
        out["resources"] = [_kernel_resources(log_a, kernel), _kernel_resources(log_b, kernel)]
    return out


def render_sass(d: dict, names=("untuned", "winner")) -> list[str]:
    a, b = names
    if d.get("identical"):
        return [f"  SASS {a} → {b}: identical instructions"]
    n = d["instructions"]
    st = d["stall_cycles"]
    lines = [f"  SASS {a} → {b}: {n[0]} → {n[1]} instructions ({n[1] - n[0]:+d}) · static stall "
             f"cycles {st[0]} → {st[1]} ({st[1] - st[0]:+d}) · {d['same_order_rows']} rows keep "
             "their opcode order"]
    res = d.get("resources")
    if res and all(res):
        lines.append(f"  resources: {_res(res[0]) or '?'} → {_res(res[1]) or '?'}")
    if d["opcode_delta"]:
        lines.append("  opcode mix: " + " ".join(f"{op} {v:+d}" for op, v in list(d["opcode_delta"].items())[:16]))
    return lines
