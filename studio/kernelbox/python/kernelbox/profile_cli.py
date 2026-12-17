"""``kbox profile``: one Nsight Compute profile of a cubin across the MCP boundary, from the
launch ``kbox run`` takes (``--args @args.json`` with ``--grid``/``--block``, or
``--plan-file``). It becomes one ``profile_cubin_batch`` item
(:func:`kernelbox.remote_run.profile_item`), each buffer seeded as ``kbox run`` seeds it, so NCU
profiles the launch ``kbox run`` times. Exit 0 profiled, 2 refused or failed."""
from __future__ import annotations

import argparse
import json
import sys

from kernelbox import remote_run as rr

# kernelbox.ncu_run.NCU_PROFILE_MODES, spelled out: that module imports the worker side.
PROFILE_MODES = ("metrics", "sol", "kbox", "basic", "detailed", "full", "full_no_pm", "roofline")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kbox profile",
        description="Profile one cubin with Nsight Compute on a GPU across the "
                    "KernelBox MCP boundary: one profile_cubin_batch item, on "
                    "the background line by default.",
        epilog="Launch: --plan-file K.toml [--shape NAME] --source K.cu, or "
               "--grid/--block with --args @args.json (the run_cubin@1 "
               "args_spec kbox run takes). Exit: 0 profiled, 2 refused or "
               "failed. See KernelBox help on profile_cubin.")
    p.add_argument("target", help="the .cubin to profile")
    p.add_argument("--kernel", default=None,
                   help="kernel name (default: the cubin's only kernel, or the plan's)")
    p.add_argument("--grid", default=None, help="X or X,Y,Z (or the plan's)")
    p.add_argument("--block", default=None, help="X or X,Y,Z (or the plan's)")
    p.add_argument("--smem", type=int, default=None,
                   help="dynamic shared memory bytes (default 0, or the plan's)")
    p.add_argument("--args", default="",
                   help="@args.json or a JSON args_spec list (kbox run's)")
    from kernelbox import plan_args as pa
    pa.add_flags(p)
    p.add_argument("--metrics", action="append", default=None, metavar="M[,M]",
                   help="raw ncu metric names (repeatable or comma-separated; "
                        "default: the tool's SpeedOfLight set)")
    p.add_argument("--section", dest="sections", action="append", default=None,
                   metavar="NAME", help="an ncu section to collect (repeatable)")
    p.add_argument("--profile", dest="profile_mode", choices=PROFILE_MODES,
                   default=None, help="the profile mode (default: the tool's, "
                                      "metrics)")
    p.add_argument("--clock-control", dest="clock_control",
                   choices=("base", "boost", "none"), default=None,
                   help="the SM clock NCU pins (default: the tool's, base)")
    p.add_argument("--cache-control", dest="cache_control", choices=("all", "none"),
                   default=None,
                   help="flush the caches before every replay pass (all, the "
                        "default) or not (none)")
    p.add_argument("--timeout", dest="timeout_s", type=float, default=None,
                   help="the profile's own timeout in seconds (the tool's default)")
    rr.add_boundary_args(p)
    p.add_argument("--json", action="store_true",
                   help="print {item, result}: the request item (cubin elided) "
                        "and the tool's reply")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="print the profile_cubin_batch request (cubin bytes "
                        "elided) and exit without calling the boundary")
    return p


def build_item(a, served=None) -> dict:
    """The profile_cubin item the flags describe; ``served`` is plan_args.resolve's: the server's
    gpu_catalog reply or a function that reads it, or CATALOG_DEFAULT for a dry run."""
    try:
        with open(a.target, "rb") as f:
            data = f.read()
    except OSError as e:
        raise rr.RemoteRunError("target", f"cannot read {a.target}: {e}") from None
    if data[:4] != b"\x7fELF":
        raise rr.RemoteRunError("target", f"{a.target} is not a cubin (ELF): "
                                "profile_cubin profiles a built cubin; build it "
                                "first (nvcc -cubin, or lineinfo-split inline-sass)")
    pl = rr.plan_launch(a, a.target, served=served)
    if pl is not None:
        if pl.get("exec"):
            raise rr.RemoteRunError("plan", "the plan's [exec] runs on one locality domain's SMs, "
                                    "and profile_cubin profiles on the whole GPU for now: take "
                                    "[exec] out to profile, or time it with kbox run")
        rr.print_plan_notes(pl)
        if any(sh.get("expected_names") for sh in pl["doc"]["shapes"]):
            print("plan: its [expected] is not used by this verb (kbox run checks it)", file=sys.stderr)
        spec, grid, block, smem = pl["args_spec"], pl["grid"], pl["block"], pl["smem"]
    else:
        if a.grid is None or a.block is None:
            raise rr.RemoteRunError("spec", "--grid and --block are required (or "
                                    "--plan-file K.toml, whose launch gives them)")
        if not rr.is_args_spec(a.args):
            raise rr.RemoteRunError("spec", "--args takes an args_spec (@args.json "
                                    "or a JSON list), or give --plan-file")
        spec = rr.load_args_spec(a.args.strip())
        grid, block, smem = a.grid, a.block, a.smem or 0
    _fields, kernel = rr.target_fields(data, kernel=(pl or {}).get("symbol") or a.kernel,
                                       label=a.target)
    item = rr.profile_item(data, kernel, spec, grid=grid, block=block, smem=smem,
                           cooperative=bool(pl and pl["cooperative"]))
    if a.metrics:
        item["metrics"] = [m.strip() for arg in a.metrics for m in arg.split(",")
                           if m.strip()]
    if a.sections:
        item["sections"] = list(a.sections)
    for k in ("profile_mode", "clock_control", "cache_control", "timeout_s"):
        v = getattr(a, k)
        if v is not None:
            item["profile" if k == "profile_mode" else k] = v
    return item


def render(r: dict) -> str:
    """The reply as ``climb why --ncu`` prints it."""
    head = r.get("summary_header") or ""
    summ = r.get("summary")
    body = (json.dumps(summ, indent=None, separators=(", ", ": "))
            if isinstance(summ, (dict, list)) else str(summ or ""))
    return rr.redact(f"{head}\n{body}".strip())


def run(a) -> tuple:
    """``(exit code, item, reply result or None)``."""
    # The Remote is made after the item, as it always was, or while building it only when a plan's
    # symbolic grid needs the GPU this server runs an omitted gpu_type on (an arch whose GPUs differ
    # in SM count: plan_args.implicit_num_sms). A dry run sizes such a grid by the catalog's
    # default and asks no server.
    from kernelbox import plan_args as pa
    made = []

    def remote_now():
        if not made:
            made.append(rr.Remote(a.boundary, priority=a.priority, gpu_type=a.gpu_type,
                                  timeout_s=a.call_timeout_s, prog="kbox profile",
                                  whole_step=a.whole_step))
        return made[0]
    try:
        item = build_item(a, served=pa.CATALOG_DEFAULT if a.dry_run
                          else lambda: remote_now().served_catalog())
        if a.dry_run:
            return 0, item, None
        remote = remote_now()
        remote.check_cubins_load([item])
        rr.check_profile_capability([item], remote)
        args = {"items": [item]}
        if a.gpu_type:
            args["gpu_type"] = a.gpu_type
        if remote.priority_sent:
            args["priority"] = "background"
        # profile_cubin_batch takes no whole_step.
        res = remote.call("profile_cubin_batch", args)
    finally:
        if made:
            made[0].close()
    results = res.get("results") if isinstance(res, dict) else None
    if not isinstance(results, list) or len(results) != 1 \
            or not isinstance(results[0], dict):
        raise rr.RemoteRunError("echo", "profile_cubin_batch answered without "
                                "one result for the one item sent")
    r = results[0]
    from kernelbox.ncu_run import cooperative_echo_gate  # lazily: see PROFILE_MODES
    cooperative_echo_gate(r, item)
    if r.get("ok") is not True or r.get("error"):
        # Only an explicit success counts.
        raise rr.RemoteRunError("run", f"profile_cubin failed: "
                                f"{r.get('error') or 'the result is not ok: true'}")
    if not isinstance(r.get("summary"), dict) or not r.get("summary_header"):
        raise rr.RemoteRunError("echo", "profile_cubin answered ok without its "
                                "summary_header and summary")
    return 0, item, r


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        rc, item, r = run(a)
    except rr.RemoteRunError as e:
        if a.json:
            print(json.dumps({"item": None, "result": e.to_payload()}))
        else:
            print(f"error [{e.stage}]: {e}", file=sys.stderr)
            if e.hint:
                print(f"hint: {e.hint}", file=sys.stderr)
        return 2
    if a.dry_run:
        req = {"items": [item], **({"gpu_type": a.gpu_type} if a.gpu_type else {})}
        print(json.dumps(rr.elide(req), separators=(",", ":")))
    elif a.json:
        print(json.dumps(rr.redact_tree({"item": rr.elide(item), "result": r}),
                         default=str))
    else:
        print(render(r))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
