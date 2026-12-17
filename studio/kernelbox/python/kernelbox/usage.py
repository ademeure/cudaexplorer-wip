"""Print the cost log's tables: what each Modal GPU operation cost, by hour, by GPU type and kind,
and beside Modal's own bill (docs/USAGE_LOG.md; the log is written by mcp/usage_log.py).

    python -m kernelbox.usage --modal [--env main] [--day 2026-12-06 | --days 7] [--ops] [--bill modal]
    python -m kernelbox.usage --dir DIR [...] [--bill report.json]

``--modal`` reads the Volume kbox-usage of the Modal workspace your Modal login points at (ours, or
your own KernelBox's). ``--dir`` reads files copied out of it (``modal volume get kbox-usage / DIR``).
``--bill modal`` runs ``modal billing report`` for the same days, and ``--bill FILE`` reads that
command's saved ``--json --show-resources -r h`` output.

What the log measures and what this report estimates:

- measured, per operation: its wall, its two queues, its setup, its kernels' own time (kernel
  execution plus launch latency), the seconds each GPU container worked on it, whether it paid a
  container's start and how long that took, and the container's CPU-seconds and memory;
- measured, per router: its wall, CPU-seconds and memory, and what Modal bills for them;
- estimated here: each operation's idle tail, the billed seconds after it until the next operation
  on the same container, or, after a container's last one, its idle window plus Modal's stop lag;
  the GPU seconds of an operation whose results carry no container stamps (a harness run), from
  its wall; and every USD figure, from Modal's prices below and the GPU catalog's.

So the USD figures are estimates, and ``--bill`` shows how far they are from what Modal billed. What
Modal billed that no operation and no router line explains is the last line of that table."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

#: Modal's published CPU and memory prices (docs/modal/STUDIO.md, recorded on 2026-10-01).
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
#: A non-preemptible container pays this times the CPU and memory price.
NONPREEMPTIBLE_FACTOR = 3.0
#: A container pinned to a broad region (us, eu, ...) pays 1.15 times, and one pinned to a narrow
#: one (us-east, us-east-1, ...) 1.75 times. The router's "us" matched 1.15 on the 2026-12-05 bill
#: (its CPU and memory came to 0.125 cores and 2 GiB x 3 x 1.15).
BROAD_REGION_FACTOR, NARROW_REGION_FACTOR = 1.15, 1.75
#: The GPU classes request no CPU or memory, so Modal bills them at least its defaults.
GPU_CLASS_CPU = 0.125
GPU_CLASS_MEM_GIB = 0.125
#: How long a container stays up, and is billed, after its last call. A warm TrustedGpu waits its
#: window (KBOX_TRUSTED_GPU_IDLE_S, 5 s in the deploy) and then for Modal to stop it, which the GPU
#: catalog's idle-tail cost line counts too (gpu_catalog.IDLE_STOP_DELAY_S, 8.5 s). Modal's bill
#: agrees: on 2026-12-06 from 12Z to 20Z it matched the log with 6.8 s past the window after each of
#: 273 B200 containers' last calls and 9.7 s after each of 28 RTX-PRO-6000 ones, where the spend
#: cap's _gpu_warm.STOP_LAG_S (35 s, kept there as a safe upper bound) billed the GPUs 95 % too
#: much. A single-use container ends after its one call; how long its stop takes is not
#: measured, and this is a guess the bill comparison checks.
WARM_WINDOW_S = 5.0
SINGLE_USE_TAIL_S = 2.0
#: KernelBox's two apps in Modal's bill, in our deploy and in a person's own
#: (page_install/install_cell.py).
ROUTER_APP, GPU_APP = "kernelbox", "kernelbox-gpu"


def _days(day: str | None, n: int) -> list[str]:
    last = dt.date.fromisoformat(day) if day else dt.datetime.now(dt.timezone.utc).date()
    return [(last - dt.timedelta(days=i)).isoformat() for i in range(n - 1, -1, -1)]


def _records(lines) -> list[dict]:
    """The lines of one file, each once: a write the log had to retry can leave a line twice,
    with the same ``seq`` (mcp/usage_log.py, UsageLog._append)."""
    out, seen = [], set()
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except ValueError:
            continue                    # a line a failed write or a router's stop cut short
        if not (isinstance(rec, dict) and rec.get("v") == 1 and isinstance(rec.get("at"), str)):
            continue
        seq = rec.get("seq")
        if isinstance(seq, int):
            if seq in seen:
                continue
            seen.add(seq)
        out.append(rec)
    return out


def read_dir(directory: str, days: list[str]) -> list[dict]:
    recs = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".jsonl") and name[:10] in days:
            with open(os.path.join(directory, name), encoding="utf-8") as f:
                recs += _records(f)
    return recs


def read_modal(env: str | None, days: list[str]) -> list[dict]:
    import modal
    vol = modal.Volume.from_name("kbox-usage", environment_name=env)
    recs = []
    for entry in vol.listdir("/"):
        name = entry.path.lstrip("/")
        if name.endswith(".jsonl") and name[:10] in days:
            recs += _records(b"".join(vol.read_file(entry.path)).decode("utf-8").splitlines())
    return recs


def _gpu_price_s(gpu_type) -> float:
    """USD per second of ONE GPU of this type, from the catalog (0 when it prices none). A
    ``:N`` count is left out here, because each dispatch names its own count."""
    from kerneltools.gpu_catalog import gpu_price_per_hour
    return (gpu_price_per_hour(str(gpu_type or "").partition(":")[0]) or 0.0) / 3600


def _gpu_count(gpu_type) -> int:
    count = str(gpu_type or "").partition(":")[2]
    return int(count) if count.isdigit() else 1


def region_factor(region) -> float:
    if not region:
        return 1.0
    return NARROW_REGION_FACTOR if "-" in str(region) else BROAD_REGION_FACTOR


def _tail_s(pool) -> float:
    from kerneltools.gpu_catalog import IDLE_STOP_DELAY_S
    return WARM_WINDOW_S + IDLE_STOP_DELAY_S if pool == "warm" else SINGLE_USE_TAIL_S


def _estimated_dispatch(rec: dict) -> dict | None:
    """For an operation that finished but whose results carry no container stamps (a harness
    run, an older GPU app), one dispatch whose GPU time is its wall less its two queues. An
    operation that raised has no results (no ``items``), so how much of its wall held a GPU is
    unknown, and its cost stays in the bill's "billed to no operation" line, not guessed."""
    if rec.get("outcome") not in ("ok", "failed", "timeout") or "items" not in rec \
            or "end_s" not in rec:
        return None
    held = rec["end_s"] - rec.get("kbox_queue_s", 0.0) - rec.get("modal_queue_s", 0.0)
    return {"container": None, "gpu_s": max(0.0, held), "estimated": True}


def attribute(recs: list[dict]) -> None:
    """Give every dispatch its idle tail (idle_s), and every operation its billed GPU seconds
    (_boot, _held, _idle), their USD at its GPU type's price (_usd_boot, _usd_held, _usd_idle), and
    its containers' CPU and memory USD (_usd_box), each at least the class's request (in place)."""
    routers = [r for r in recs if r.get("kind") == "router"]
    gpu_region = next((r.get("gpu_region") for r in reversed(routers) if "gpu_region" in r), None)
    factor = region_factor(gpu_region)
    runs = defaultdict(list)                    # container -> its dispatches, with their pool
    for rec in recs:
        if rec.get("kind") == "router":
            continue
        ds = rec.get("dispatches") or []
        if not ds:
            guess = _estimated_dispatch(rec)
            ds = rec["_dispatches"] = [guess] if guess else []
        for d in ds:
            # a warm container's tail is the gap to its next call, which an estimate cannot place
            warm_guess = d.get("estimated") and rec.get("pool") == "warm"
            d["idle_s"] = 0.0 if warm_guess else _tail_s(rec.get("pool"))
            if d.get("container") and "c_start_s" in d and "c_end_s" in d:
                runs[d["container"]].append(d)
    for items in runs.values():
        items.sort(key=lambda d: d["c_start_s"])
        for d, nxt in zip(items, items[1:]):    # the container stayed up for the next call
            d["idle_s"] = round(max(0.0, nxt["c_start_s"] - d["c_end_s"]), 3)
    for rec in recs:
        if rec.get("kind") == "router":
            continue
        price = _gpu_price_s(rec.get("gpu_type")) * factor
        rec["_boot"] = rec["_held"] = rec["_idle"] = 0.0
        rec["_usd_boot"] = rec["_usd_held"] = rec["_usd_idle"] = rec["_usd_box"] = 0.0
        for d in rec.get("dispatches") or rec.get("_dispatches") or ():
            gpus = d.get("gpus") or _gpu_count(rec.get("gpu_type"))
            boot, held, idle = d.get("boot_s", 0.0), d["gpu_s"], d["idle_s"]
            up = boot + held + idle
            # GPU-seconds: a container's seconds times the GPUs it holds
            rec["_boot"], rec["_held"], rec["_idle"] = (
                rec["_boot"] + boot * gpus, rec["_held"] + held * gpus, rec["_idle"] + idle * gpus)
            rec["_usd_boot"] += boot * gpus * price
            rec["_usd_held"] += held * gpus * price
            rec["_usd_idle"] += idle * gpus * price
            cpu = max(d.get("cpu_s", 0.0), GPU_CLASS_CPU * up)
            mem = max(d.get("mem_gib", 0.0), GPU_CLASS_MEM_GIB) * up
            rec["_usd_box"] += (cpu * CPU_USD_PER_CORE_S + mem * MEM_USD_PER_GIB_S) * factor
        rec["_estimated"] = bool(rec.get("_dispatches"))
        rec["_usd_gpu"] = rec["_usd_boot"] + rec["_usd_held"] + rec["_usd_idle"]
        rec["_usd"] = rec["_usd_gpu"] + rec["_usd_box"]


def router_cost(rec: dict) -> tuple[float, float]:
    """(CPU USD, memory USD) of one router line, from what it counted Modal bills: each 30 s
    sample at the larger of the request and the use."""
    factor = region_factor(rec.get("region")) * (
        NONPREEMPTIBLE_FACTOR if rec.get("nonpreemptible") else 1.0)
    cpu = rec.get("cpu_billed_s", rec.get("cpu_req", 0.0) * rec.get("wall_s", 0.0))
    mem = rec.get("mem_billed_gib_s", rec.get("mem_req_gib", 0.0) * rec.get("wall_s", 0.0))
    return cpu * CPU_USD_PER_CORE_S * factor, mem * MEM_USD_PER_GIB_S * factor


def _table(title: str, headers: list[str], rows: list[list]) -> str:
    def cell(v):
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
        return "" if v is None else str(v)
    body = [[cell(v) for v in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in body)) if body else len(h)
              for i, h in enumerate(headers)]
    fmt = "  ".join("{:<%d}" % w if i == 0 else "{:>%d}" % w for i, w in enumerate(widths))
    return "\n".join([title, fmt.format(*headers), *(fmt.format(*r) for r in body), ""])


def report(recs: list[dict], *, ops: bool = False, bill: list[dict] | None = None,
           env: str | None = None) -> str:
    attribute(recs)
    oprecs = [r for r in recs if r.get("kind") != "router"]
    routers = [r for r in recs if r.get("kind") == "router"]
    out = []

    # the summary: where the money went
    def total(key):
        return sum(r[key] for r in oprecs)
    r_cpu = sum(router_cost(r)[0] for r in routers)
    r_mem = sum(router_cost(r)[1] for r in routers)
    wall = sum(r.get("wall_s", 0.0) for r in routers)
    mem_mean = sum(r.get("mem_gib_s", 0.0) for r in routers) / wall if wall else 0.0
    mem_max = max((r.get("mem_gib_max", 0.0) for r in routers), default=0.0)
    rows = [
        ["GPU working on operations", total("_held"), total("_usd_held")],
        ["  of which the kernels themselves", sum(r.get("kernel_s", 0.0) for r in oprecs), None],
        ["GPU starting containers (cold starts)", total("_boot"), total("_usd_boot")],
        ["GPU idle after operations (estimated)", total("_idle"), total("_usd_idle")],
        ["GPU containers' CPU and memory", None, total("_usd_box")],
        ["Router CPU", sum(r.get("cpu_s", 0.0) for r in routers), r_cpu],
        [f"Router memory (mean {mem_mean:.2f} GiB, max {mem_max:.2f})", None, r_mem],
        ["Total (estimate)", None, total("_usd") + r_cpu + r_mem],
    ]
    cold = sum(1 for r in oprecs if r.get("cold"))
    guessed = sum(1 for r in oprecs if r["_estimated"])
    unread = sum(r.get("unread_s", 0.0) for r in routers)
    out.append(_table(
        f"{len(oprecs)} operations ({cold} paid a cold start; {guessed} without container stamps, "
        f"their GPU time estimated from their wall), {wall / 3600:.1f} router hours"
        + (f" ({unread / 3600:.1f} of them unread, billed at the request)" if unread else ""),
        ["what", "seconds", "USD"], rows))

    # by hour
    hours = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0, 0.0])
    for r in oprecs:
        h = hours[r["at"][:13]]
        h[0] += 1
        h[1] += bool(r.get("cold"))
        h[2] += r["_boot"] + r["_held"] + r["_idle"]
        h[3] += r.get("kernel_s", 0.0)
        h[4] += r["_usd"]
    for r in routers:
        hours[r["at"][:13]][5] += sum(router_cost(r))
    out.append(_table("By hour (UTC)", ["hour", "ops", "cold", "GPU s", "kernel s", "ops USD",
                                        "router USD", "USD"],
                      [[k + "Z", *v[:5], v[5], v[4] + v[5]] for k, v in sorted(hours.items())]))

    # by GPU type and kind
    groups = defaultdict(list)
    for r in oprecs:
        groups[(r.get("gpu_type") or "?", r.get("kind", "?"))].append(r)
    rows = []
    for (gpu, kind), rs in sorted(groups.items()):
        usd = sum(r["_usd"] for r in rs)
        rows.append([gpu, kind, len(rs), sum(1 for r in rs if r.get("cold")),
                     sum(r.get("kbox_queue_s", 0.0) + r.get("modal_queue_s", 0.0) for r in rs),
                     sum(r.get("setup_s", 0.0) for r in rs),
                     sum(r["_boot"] + r["_held"] + r["_idle"] for r in rs),
                     sum(r.get("kernel_s", 0.0) for r in rs), usd, usd / len(rs)])
    out.append(_table("By GPU type and kind", ["GPU", "kind", "ops", "cold", "queue s",
                                               "setup s", "GPU s", "kernel s", "USD",
                                               "USD/op"], rows))

    if ops:
        out.append(_table("Operations (* = GPU time estimated from the wall)", [
            "at", "kind", "GPU", "outcome", "wall s", "queue s", "setup s", "kernel s",
            "held s", "boot s", "idle s", "CPU s", "USD"], [
            [r["at"], r.get("kind"), r.get("gpu_type"),
             r.get("outcome", "") + ("*" if r["_estimated"] else ""), r.get("end_s"),
             r.get("kbox_queue_s", 0.0) + r.get("modal_queue_s", 0.0), r.get("setup_s"),
             r.get("kernel_s"), r["_held"], r["_boot"], r["_idle"], r.get("cpu_s"), r["_usd"]]
            for r in sorted(oprecs, key=lambda r: r["at"])]))

    if bill is not None:
        out.append(bill_table(bill, oprecs, routers, env=env))
    return "\n".join(out)


def bill_table(bill: list[dict], oprecs: list[dict], routers: list[dict], *,
               env: str | None = None) -> str:
    """Modal's bill per app and resource beside the log's estimate, and what Modal billed that no
    operation and no router line explains. Modal's bill is the whole workspace's, so with ``env``
    only that environment's rows count; without it, every environment's KernelBox counts, and a
    last line names them when there is more than one."""
    est = defaultdict(float)
    for r in oprecs:          # the bill names a GPU type without its count ("H100", not "H100:4")
        est[(GPU_APP, (r.get("gpu_type") or "?").partition(":")[0])] += r["_usd_gpu"]
        est[(GPU_APP, "CPU and Memory")] += r["_usd_box"]
    for r in routers:
        cpu, mem = router_cost(r)
        est[(ROUTER_APP, "CPU")] += cpu
        est[(ROUTER_APP, "Memory")] += mem
    billed, other_apps, envs = defaultdict(float), 0.0, set()
    for row in bill:
        if env and row.get("environment") not in (None, env):
            continue
        cost = float(row.get("cost") or 0.0)
        app, resource = row.get("description"), row.get("resource")
        if app not in (ROUTER_APP, GPU_APP):
            other_apps += cost
            continue
        envs.add(row.get("environment"))
        if app == GPU_APP and resource in ("CPU", "Memory"):
            resource = "CPU and Memory"         # the log prices a GPU container's two together
        billed[(app, resource)] += cost
    rows, total_b, total_e = [], 0.0, 0.0
    for key in sorted(set(billed) | set(est)):
        b, e = billed.get(key, 0.0), est.get(key, 0.0)
        total_b, total_e = total_b + b, total_e + e
        diff = f"{(e - b) / b * 100:+.0f} %" if b else ""
        rows.append([key[0], key[1], b, e, diff])
    rows.append(["all", "", total_b, total_e,
                 f"{(total_e - total_b) / total_b * 100:+.0f} %" if total_b else ""])
    rows.append(["billed to no operation", "", max(0.0, total_b - total_e), None, ""])
    rows.append(["other apps (not KernelBox)", "", other_apps, None, ""])
    if len(envs) > 1:
        rows.append([f"environments in the bill: {', '.join(sorted(map(str, envs)))} "
                     "(pass --env)", "", None, None, ""])
    return _table("Modal's bill and the log", ["app", "resource", "billed USD", "log USD",
                                               "log vs bill"], rows)


def modal_bill(days: list[str]) -> list[dict]:
    """``modal billing report`` for ``days``, hourly and by resource."""
    exe = shutil.which("modal")
    if exe is None:
        raise SystemExit("--bill modal needs the modal command on PATH")
    end = (dt.date.fromisoformat(days[-1]) + dt.timedelta(days=1)).isoformat()
    out = subprocess.run([exe, "billing", "report", "--start", days[0], "--end", end, "-r", "h",
                          "--show-resources", "--json"], check=True, capture_output=True,
                         text=True, timeout=120).stdout
    return json.loads(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m kernelbox.usage", description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--modal", action="store_true", help="read the Volume kbox-usage on Modal")
    src.add_argument("--dir", help="read the .jsonl files in this folder")
    p.add_argument("--env", help="the Modal environment (default: your profile's); it also "
                                 "selects that environment's rows of the bill")
    p.add_argument("--day", help="the last UTC day, YYYY-MM-DD (default: today)")
    p.add_argument("--days", type=int, default=1, help="how many days up to --day (default 1)")
    p.add_argument("--ops", action="store_true", help="also print one row per operation")
    p.add_argument("--bill", help="'modal' to read Modal's bill for the same days, or a saved "
                                  "`modal billing report --json --show-resources -r h` file")
    a = p.parse_args(argv)
    days = _days(a.day, max(1, a.days))
    recs = read_modal(a.env, days) if a.modal else read_dir(a.dir, days)
    bill = None
    if a.bill == "modal":
        bill = modal_bill(days)
    elif a.bill:
        with open(a.bill, encoding="utf-8") as f:
            bill = [row for row in json.load(f) if str(row.get("interval_start", ""))[:10] in days]
    print(f"Cost log for {days[0]}" + (f" to {days[-1]}" if len(days) > 1 else "") + " (UTC)\n")
    print(report(recs, ops=a.ops, bill=bill, env=a.env))
    return 0


if __name__ == "__main__":
    sys.exit(main())
