"""Thin MCP client for ``kbox compileiq``; no compiler, GPU or CompileIQ needed locally. Tokens
are read by path, sent only to the server they belong to and never printed (docs/COMPILEIQ.md)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def _env(name):
    return (os.environ.get(name) or "").strip()


def _token_from_file(path, agent, where):
    """The bearer token in ``path``: a raw token file, or a tokens.json read for ``agent`` (else
    its one standard-tier agent, else its only one). Never printed."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"{where}: token file {path} not found")
    raw = path.read_text().strip()
    if not raw:
        raise ValueError(f"{where}: token file {path} is empty")
    if not raw.startswith("{"):
        return raw
    agents = json.loads(raw).get("agents") or {}
    if not agent:
        standard = [k for k, v in agents.items() if isinstance(v, dict) and v.get("tier") == "standard"]
        choices = standard if len(standard) == 1 else list(agents)
        if len(choices) == 1:
            agent = choices[0]
    entry = agents.get(agent) if agent else None
    token = entry.get("token") if isinstance(entry, dict) else entry
    if not isinstance(token, str) or not token.strip():
        raise ValueError(f"{where}: select --agent from {path} (agents: {sorted(agents)})")
    return token.strip()


def _refuse_cpu_only() -> None:
    """This client opens its own connection, so it asks the cpu-only gate itself
    (KG_CPU_ONLY, rsi_core.serve_mode): such a machine calls no KernelBox server."""
    from rsi_core import mcp
    mcp.refuse_cpu_only()


def _client_header() -> dict:
    """``X-Kbox-Client``, the sub-client id keying fair share and rate buckets (MCP_AUTH.md)."""
    from rsi_core import mcp
    return {mcp.CLIENT_HEADER: mcp.client_identity()[0]}

def _bearer(token):
    return {"Authorization": "Bearer " + token} if token else {}


def _url_token(url, token_file, agent):
    """The credential paired with an explicit ``url`` (``--url`` or ``KBOX_MCP_URL``): the
    command line's ``--token-file``, else the environment's when ``KBOX_MCP_URL`` is that URL,
    else none. Never a registry or config-dir one."""
    if token_file:
        return _token_from_file(token_file, agent, "--token-file")
    if not (_env("KBOX_MCP_TOKEN") or _env("KBOX_MCP_TOKEN_FILE")):
        return None
    env_url = _env("KBOX_MCP_URL")
    if env_url != url:
        raise ValueError("KBOX_MCP_TOKEN / KBOX_MCP_TOKEN_FILE belong to "
                         + (f"KBOX_MCP_URL ({env_url})" if env_url else "no URL")
                         + f", not to --url {url}: pass --token-file for that server, "
                         "or export KBOX_MCP_URL with the token")
    return _env("KBOX_MCP_TOKEN") or _token_from_file(
        _env("KBOX_MCP_TOKEN_FILE"), agent, "KBOX_MCP_TOKEN_FILE")


def connection(args):
    """``(url, headers, chosen_by)``. ``--url`` names the server outright; otherwise
    rsi_core.mcp picks it as every kbox client does (``--boundary``, then whatever this thread,
    the process or ``KBOX_MCP_BOUNDARY`` selected, ``KBOX_MCP_URL``, the registry's default,
    the config dir). ``chosen_by`` is None when nothing chose it (the registry's default, the
    config dir's url): :func:`run` then lets rsi_core.mcp refuse a billed server before any
    CompileIQ tool goes out. A credential only goes to its own server (docs/COMPILEIQ.md): a
    named boundary uses only its own, an explicit URL only ``--token-file`` or the environment's
    credential for that URL, and the config dir's url ``--token-file``, the environment's or
    that dir's tokens.json."""
    from rsi_core import mcp
    if args.boundary and args.url:
        raise ValueError("--url and --boundary name two servers: pass one")
    mcp.refuse_offline()
    agent = args.agent or _env("KBOX_MCP_AGENT")
    if args.url:
        return args.url, _bearer(_url_token(args.url, args.token_file, agent)), "--url"
    # --boundary selects for this lookup only. Without it the caller's own selection stands,
    # as it does when run() asks rsi_core.mcp whether anything chose the server.
    with mcp.using(args.boundary) if args.boundary else contextlib.nullcontext():
        chosen_by = mcp.boundary_chosen_by()
        specs, _default = mcp.load_boundaries()   # a bad registry, or an override naming no file
        if mcp.selected_boundary() is not None or mcp.is_named_boundary():
            name = mcp.current_boundary_name()
            spec = specs.get(name) if name else None
            if spec is None:
                mcp.resolve_boundary()            # raises why: a name the registry lacks
                raise ValueError(f"boundary {name!r} changed while it was read: run again")
            if args.token_file:
                raise ValueError(f"--token-file cannot go with boundary {name!r}: a named "
                                 "boundary uses its own credential (its token or token_file in "
                                 "boundaries.json); pass the server's --url with --token-file "
                                 "instead")
            # the credential comes from the spec read above, never from the config dir
            token = str(spec.get("token") or "").strip()
            if not token:
                if not spec.get("token_file"):
                    raise ValueError(f"boundary {name!r} names no credential: give it a "
                                     f"token_file (or a token) in {mcp.boundaries_path()}")
                want = (args.agent or str(spec.get("agent") or "")).strip() or None
                token = _token_from_file(spec["token_file"], want, f"boundary {name!r}")
            return spec["url"], _bearer(token), chosen_by
        url = mcp.endpoint_url()
        if not url:
            mcp.resolve_boundary()                # raises why: a placeholder, no address
            raise ValueError("no MCP server: pass --boundary or --url, set KBOX_MCP_URL, or "
                             f"configure {mcp.config_dir()}/boundaries.json")
        if url == _env("KBOX_MCP_URL"):
            return url, _bearer(_url_token(url, args.token_file, agent)), chosen_by
        token_file = mcp.token_file_path()
    # the config dir's own url (the single-server layout)
    if args.token_file:
        token = _token_from_file(args.token_file, agent, "--token-file")
    elif _env("KBOX_MCP_TOKEN"):
        token = _env("KBOX_MCP_TOKEN")
    elif token_file:
        token = _token_from_file(token_file, agent, token_file)
    else:
        token = None
    return url, _bearer(token), chosen_by

def parser():
    p = argparse.ArgumentParser(prog="kbox compileiq", description="Tune PTXAS heuristics against real GPU measurements through KernelBox MCP (including Modal).")
    common = argparse.ArgumentParser(add_help=False)
    for flag in ("url", "boundary", "agent", "token-file"):
        common.add_argument("--" + flag)
    common.add_argument("--json", action="store_true", help="machine-readable JSON output (a campaign: the compact summary; add --full for the whole record)")
    common.add_argument("--full", action="store_true", help="with --json: the whole campaign record (every trial's GPU evidence and ptxas log)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", parents=[common], help="check CompileIQ on the selected MCP server")
    sub.add_parser("list", parents=[common], help="recent campaigns")
    start = sub.add_parser("start", parents=[common], help="start a GPU feedback campaign",
                           epilog="The launch is either --case files (run_cubin tool inputs) or the "
                                  "kbox run spelling: --kernel/--grid/--block/--args @args.json, or "
                                  "--plan-file K.toml [--shape NAME] --source K.cu (a KernelScope "
                                  "launch plan), with --cubin (the baseline; default: this host's "
                                  "ptxas build of --ptx with the same flags, i.e. the untuned "
                                  "build). See KernelBox help on compileiq.")
    start.add_argument("--request", type=Path, help="complete campaign JSON, e.g. exported from KernelScope")
    start.add_argument("--ptx", type=Path)
    start.add_argument("--arch", help="default: the PTX's .target")
    start.add_argument("--case", type=Path, action="append", help="run_cubin@1 launch JSON; repeat for multiple cases")
    start.add_argument("--compare-output", type=int, action="append", help="full output buffer index to compare; repeatable")
    launch = start.add_argument_group("launch (the kbox run spelling; one case)")
    launch.add_argument("--cubin", type=Path, help="the baseline cubin (default: ptxas of --ptx here, with --ptxas-flag)")
    launch.add_argument("--kernel", help="kernel name (default: the cubin's only kernel)")
    launch.add_argument("--grid", help="X or X,Y,Z")
    launch.add_argument("--block", help="X or X,Y,Z")
    launch.add_argument("--smem", type=int, help="dynamic shared memory bytes (default 0)")
    launch.add_argument("--args", default="", help="@args.json or a JSON args_spec list (kbox run's); or a comma list with --buf")
    launch.add_argument("--buf", action="append", default=[], metavar="NAME:DWORDS", help="a zeroed int32 buffer (repeatable)")
    launch.add_argument("--cooperative", action="store_true", help="a cooperative grid launch")
    from kernelbox import plan_args as _pa
    _pa.add_flags(launch)     # --plan-file K.toml [--shape NAME] --source K.cu
    launch.add_argument("--compare", help="output indices compared byte for byte, e.g. 2,3 (default: every buffer)")
    launch.add_argument("--benchtime", type=float, help="timed seconds per arm per trial, 0.01..1 (server default 0.1)")
    launch.add_argument("--l2-mode", choices=("memset_read", "read", "none", "memset"), help="L2 preparation before each timed launch (default memset_read)")
    start.add_argument("--ptxas-flag", action="append", dest="ptxas_flags", metavar="FLAG",
                       help="a ptxas flag every candidate compiles with, written --ptxas-flag=-O3 (-O0..3, --maxrregcount=N, --fmad=, --allow-expensive-optimizations=); repeatable")
    start.add_argument("--label")
    start.add_argument("--gpu", dest="gpu_type", help="GPU on the selected MCP backend, e.g. B200")
    start.add_argument("--trials", type=_budget_trials, help="the trial budget (export trials with --export-trials)")
    start.add_argument("--seconds", type=float)
    start.add_argument("--holdout-rounds", type=int, help="fresh paired validation rounds, 4..30 (default 6)")
    start.add_argument("--min-speedup", type=float, help="the 99%% CI lower bound a winner must beat (default 1.01)")
    start.add_argument("--pool-size", type=int)
    start.add_argument("--generations", type=int)
    start.add_argument("--search-space-tag")
    start.add_argument("--mutate-rate", type=float, help="mutation probability, 0.001..0.999")
    start.add_argument("--initial-exploration", type=float, help="percent initially sampled from full catalog ranges, 0..100")
    start.add_argument("--save-request", type=Path, help="write the campaign request JSON here (with --dry-run: and start nothing)")
    start.add_argument("--dry-run", action="store_true", help="build and check the request locally; call no server")
    start.add_argument("--wait", action="store_true", help="follow progress until validation finishes")
    start.add_argument("--out", type=Path, help="wait, then export request, evidence, summary and validated artifacts to a new directory")
    _trial_flags(start, start=True)
    status = sub.add_parser("status", parents=[common], help="inspect or follow a campaign")
    status.add_argument("campaign_id")
    status.add_argument("--watch", action="store_true")
    cancel = sub.add_parser("cancel", parents=[common], help="stop a campaign and drain GPU work")
    cancel.add_argument("campaign_id")
    result = sub.add_parser("result", parents=[common], help="the campaign summary, full evidence and a validated winner")
    result.add_argument("campaign_id")
    result.add_argument("--out", type=Path, help="write request.json, kernel.ptx, evidence.json, summary.json and a validated winner.acf/cubin + apply.sh to a new directory")
    _trial_flags(result)
    validate = sub.add_parser('validate', parents=[common], help='fresh GPU validation of a retained candidate, including interrupted searches')
    validate.add_argument('campaign_id')
    validate.add_argument('--rounds', type=int, default=12)
    validate.add_argument('--seconds', type=float, default=600)
    validate.add_argument('--min-speedup', type=float, default=1.01)
    validate.add_argument('--wait', action='store_true')
    validate.add_argument('--out', type=Path, help='wait and export the new validation campaign')
    _trial_flags(validate, parent=True)
    return p


def _budget_trials(text):
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a trial count: start's --trials is the budget; "
            "--export-trials exports trials") from None


def _trial_flags(sub, *, start=False, parent=False):
    # start's --trials is its budget, so there the export flag is --export-trials.
    sub.add_argument(*(() if start else ("--trials",)), "--export-trials", dest="export_trials",
                     metavar="all|N,M|top:K",
                     help="with --out: also export these trials' ACF and cubin to DIR/trials, with "
                          "trials.tsv (one row per trial against the untuned build)"
                          + (" (the trials of the search this validates)" if parent else ""))
    sub.add_argument("--sass-top", type=int, default=3, metavar="K",
                     help="with --trials: SASS summaries of the K fastest exported trials against "
                          "the untuned build in DIR/trials/top.txt (default 3; 0 for none)")


_LAUNCH_FLAGS = ("cubin", "kernel", "grid", "block", "smem", "args", "buf", "cooperative",
                 "plan_file", "shape", "source")


def _ptx_arch(ptx: str):
    m = re.search(r"^\s*\.target\s+(sm_[0-9]+[af]?)", ptx, re.M)
    return m.group(1) if m else None


def _local_ptxas():
    from rsi_core import toolkit

    def ambient():
        path = os.environ.get("KBOX_PTXAS") or shutil.which("ptxas")
        return shutil.which(path) or path if path and os.sep not in path else path  # bare: PATH's
    path = toolkit.resolve("ptxas", ambient, override="KBOX_PTXAS")   # under an epoch the root's
    if not path:
        raise ValueError("no ptxas here (KBOX_PTXAS or PATH): pass the baseline with --cubin")
    return path


def local_ptxas_build(ptx_path, arch, flags, out_path, *, acf=None):
    """``ptxas`` of ``ptx_path`` here, as the campaign compiles (``-lineinfo -v`` plus
    flags); returns the ``-v`` log."""
    argv = [_local_ptxas(), f"-arch={arch}", "-lineinfo", "-v", *flags]
    if acf is not None:
        argv += ["--apply-controls", str(acf)]
    argv += [str(ptx_path), "-o", str(out_path)]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise ValueError(f"ptxas exited {r.returncode}: {(r.stderr or r.stdout)[-2000:]}")
    return (r.stdout or "") + (r.stderr or "")


def local_ptxas_version():
    try:
        r = subprocess.run([_local_ptxas(), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    m = re.search(r"release \d+\.\d+, V([0-9.]+)", r.stdout or "")
    return f"ptxas V{m.group(1)}" if m else None


def _compare_list(text):
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"--compare {text!r}: expected output indices like 2,3") from None


def launch_case(args, ptx_path, arch, flags):
    """One campaign case from the ``kbox run`` flags: the baseline cubin (``--cubin`` or a local
    build) and every buffer or ``--compare``, checked byte for byte."""
    from kernelbox import remote_run as rr
    from kernelbox import plan_args as pa
    plan = getattr(args, "plan_file", None)
    if not plan and (not args.grid or not args.block or not (args.args or args.buf)):
        raise ValueError("a launch needs --grid, --block and --args (or --buf), or "
                         "--plan-file K.toml --source K.cu")
    if plan and not getattr(args, "source", None):
        raise ValueError("--plan-file binds the kernel's parameters by name, and a cubin "
                         "carries no names: pass --source K.cu (the .cu the PTX came from)")
    with tempfile.TemporaryDirectory(prefix="kbox-ciq-") as tmp:
        cubin = args.cubin
        if cubin is None:
            if ptx_path is None:
                raise ValueError("--cubin or --ptx names the baseline")
            cubin = Path(tmp) / "baseline.cubin"
            local_ptxas_build(ptx_path, arch, flags, cubin)
        try:
            # a symbolic grid on an arch whose GPUs differ in SM count: a dry run sizes it by the
            # catalog's default GPU, and a start, which cannot know the GPU, is refused
            pl = rr.plan_launch(args, str(cubin), arch=arch, served=pa.CATALOG_DEFAULT
                                if getattr(args, "dry_run", False) else None, gpu_flag="--gpu")
            if pl is not None:
                rr.print_plan_notes(pl)
                if any(sh.get("expected_names") for sh in pl["doc"]["shapes"]):
                    print("plan: its [expected] is not used by this verb (kbox run checks it)", file=sys.stderr)
            fields, kernel = rr.read_target(
                str(cubin), kernel=(pl or {}).get("symbol") or args.kernel)
            if "cubins" not in fields:
                raise ValueError(f"{cubin} is not a cubin (ELF)")
            if pl is not None:
                launch = rr.launch_from_plan(pl)
            else:
                launch = rr.launch_from_cli(args.buf, args.args, grid=args.grid,
                                            block=args.block, smem=args.smem or 0)
        except rr.RemoteRunError as exc:
            raise ValueError(str(exc)) from None
    n_off = rr.tma_offset_maps(launch)
    if n_off:
        # CompileIQ reads no tma_offset_maps echo, so an older worker would miss the map.
        raise ValueError(f"{n_off} tensor map(s) start at an offset into their "
                         "buffer, which kbox compileiq cannot confirm the worker "
                         "honoured: give each map a [buffers] tensor of its own, "
                         "or tune through KernelScope")
    rr.output_returns(launch, head=0)
    bench = {"benchtime": 0.1 if args.benchtime is None else args.benchtime, "warmup": 10}
    if args.l2_mode:
        bench["l2_mode"] = args.l2_mode
    item = rr.make_item(fields, launch, benchmark=bench,
                        cooperative=pl["cooperative"] if pl else args.cooperative)
    if args.compare:
        compare = _compare_list(args.compare)
    else:
        compare = args.compare_output or list(range(len(item["outputs"])))
    return {"name": kernel, "item": item, "compare_outputs": compare,
            **rr.exec_host_kw(launch)}


def build_request(args):
    """The campaign request from ``--request``, ``--ptx``/``--case`` or the launch flags,
    with every override applied."""
    request = json.loads(args.request.read_text()) if args.request else {}
    if args.ptx:
        request["ptx"] = args.ptx.read_text()
    if args.arch:
        request["arch"] = args.arch
    elif request.get("ptx") and not request.get("arch"):
        arch = _ptx_arch(request["ptx"])
        if arch:
            request["arch"] = arch
    if args.ptxas_flags:
        request["ptxas_flags"] = list(args.ptxas_flags)
    if args.label:
        request["label"] = args.label
    launch_given = [f for f in _LAUNCH_FLAGS if getattr(args, f, None) not in (None, False, "", [])]
    if args.case:
        if launch_given:
            raise ValueError(f"--case files carry their own launch: drop --{launch_given[0].replace('_', '-')}")
        request["cases"] = [{"item": json.loads(path.read_text()), "compare_outputs": args.compare_output or []} for path in args.case]
        if args.compare:
            raise ValueError("with --case, name the compared outputs with --compare-output")
    elif args.compare and not launch_given:
        # --compare alone re-selects the outputs of a --request's cases
        compare = _compare_list(args.compare)
        for case in request.get("cases") or ():
            if isinstance(case, dict):
                case["compare_outputs"] = list(compare)
    elif launch_given:
        if not request.get("arch"):
            raise ValueError("--arch (or a PTX with .target) names the architecture")
        ptx_path = args.ptx
        with tempfile.TemporaryDirectory(prefix="kbox-ciq-ptx-") as tmp:
            if ptx_path is None and request.get("ptx") and args.cubin is None:
                ptx_path = Path(tmp) / "kernel.ptx"
                ptx_path.write_text(request["ptx"])
            request["cases"] = [launch_case(args, ptx_path, request["arch"], request.get("ptxas_flags") or [])]
    # the timing of every case, whichever way the cases came
    for case in request.get("cases") or ():
        item = case.get("item") if isinstance(case, dict) else None
        if isinstance(item, dict) and (args.benchtime is not None or args.l2_mode):
            bench = item.setdefault("benchmark", {"benchtime": 0.1, "warmup": 10})
            if args.benchtime is not None:
                bench["benchtime"] = args.benchtime
            if args.l2_mode:
                bench["l2_mode"] = args.l2_mode
    for k in ("trials", "seconds"):
        if getattr(args, k) is not None:
            request.setdefault("budget", {})[k] = getattr(args, k)
    if args.holdout_rounds is not None:
        request.setdefault("budget", {})["holdout_rounds"] = args.holdout_rounds
    if args.min_speedup is not None:
        request.setdefault("budget", {})["min_speedup"] = args.min_speedup
    for arg, key in (("pool_size", "pool_size"), ("generations", "generations"), ("search_space_tag", "tag"), ("mutate_rate", "mutate_rate")):
        if getattr(args, arg) is not None:
            request.setdefault("search_space", {})[key] = getattr(args, arg)
    if args.initial_exploration is not None:
        request.setdefault("search_space", {})["init_with_true_random_threshold"] = 1 - args.initial_exploration / 100
    return request


def export_result(record, directory):
    """Export the campaign into a new directory, every winner byte SHA-checked first
    so nothing partial is left."""
    from kernelbox import compileiq_summary as summary
    winner = record.get("winner")
    artifacts = []
    if winner:
        for key, filename in (("acf", "winner.acf"), ("cubin", "winner.cubin")):
            raw = base64.b64decode(winner[key + "_b64"], validate=True)
            if hashlib.sha256(raw).hexdigest() != winner[key + "_sha256"]:
                raise ValueError(f"{key} artifact SHA256 mismatch")
            artifacts.append((filename, raw))
    brief = summary.summarize(record)
    directory.mkdir(parents=True, exist_ok=False)
    evidence = {k: v for k, v in record.items() if k != "request"}
    (directory / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    request = record.get("request")
    if request:
        (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        if isinstance(request.get("ptx"), str):
            (directory / "kernel.ptx").write_text(request["ptx"])
    for filename, raw in artifacts:
        (directory / filename).write_bytes(raw)
    (directory / "summary.json").write_text(json.dumps(brief, indent=2) + "\n")
    if winner:
        cmds = brief["winner"]["apply"]
        (directory / "apply.sh").write_text(
            "#!/bin/sh\n# Rebuild the CompileIQ winner from this directory. Use the ptxas the\n"
            f"# campaign used ({brief.get('compiler') or 'see evidence.json compiler'}); another build\n"
            "# may apply the controls differently: compare the SASS with winner.cubin.\n"
            "set -e\ncd \"$(dirname \"$0\")\"\n"
            + cmds["ptxas"].replace("-o tuned.cubin", "-o rebuilt.cubin") + "\n"
            "# In an nvcc build of the same source (the same PTX), from its directory:\n"
            f"# {cmds['nvcc']}\n")
    return brief


def winner_sass(record, directory):
    """The winner's SASS change (``default.cubin`` against ``winner.cubin``) and whether this
    ptxas rebuilds it; None without a winner, a reason string without the tools."""
    from kernelbox import compileiq_summary as summary
    if not record.get("winner") or not (directory / "kernel.ptx").is_file():
        return None
    arch, flags = record.get("arch"), record.get("ptxas_flags") or []
    kernel = (((record.get("request") or {}).get("cases") or [{}])[0].get("item") or {}).get("func_names", [None])[0]
    try:
        log_a = local_ptxas_build(directory / "kernel.ptx", arch, flags, directory / "default.cubin")
        log_b = local_ptxas_build(directory / "kernel.ptx", arch, flags, directory / "rebuilt.cubin",
                                  acf=directory / "winner.acf")
        diff = summary.sass_summary(str(directory / "default.cubin"), str(directory / "winner.cubin"),
                                    kernel=kernel, log_a=log_a, log_b=(record.get("best") or {}).get("compiler_log") or log_b)
        again = summary.sass_summary(str(directory / "winner.cubin"), str(directory / "rebuilt.cubin"), kernel=kernel)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"not read here: {exc}"
    diff["local_ptxas"] = local_ptxas_version()
    diff["rebuilt_matches_winner"] = again["identical"]
    return diff


#: server_status capabilities key of a server whose compileiq_result takes ``trials``
TRIALS_CAPABILITY = "compileiq_result_trials"
TRIALS_OLD_SERVER = ("--trials / --export-trials: this MCP server does not export trial artifacts (server_status "
                     "capabilities." + TRIALS_CAPABILITY + " is absent: the server predates it). "
                     "Its campaign store keeps every trial's ACF and cubin until the operator "
                     "deploys a newer server. Drop the flag to export the campaign and a "
                     "validated winner now.")


async def read_status(session):
    """``(status, None)`` from server_status over this session, or ``(None, its text)`` when the
    server answered with an error."""
    reply = await session.call_tool("server_status", {})
    text = "\n".join(c.text for c in reply.content if hasattr(c, "text"))
    if reply.isError:
        return None, text
    status = getattr(reply, "structuredContent", None)
    return (json.loads(text or "{}") if status is None else status), None


#: the CompileIQ tool a command sends first, where it is not ``compileiq_<command>``
_FIRST_TOOL = {"doctor": "compileiq_capabilities", "validate": "compileiq_start"}


async def refuse_unchosen_billed(session, url, chosen_by, command):
    """The check rsi_core.mcp makes before every GPU call, made once for this session before
    it sends any CompileIQ tool: a server nothing chose (the registry's default, the config
    dir's url) is sent work only when its GPU backend is local. Once is enough, because a
    session talks to one server. ``chosen_by`` is the answer :func:`connection` got when it
    picked this server, so a selection made since cannot let the session through."""
    from rsi_core import mcp
    tool = _FIRST_TOOL.get(command, "compileiq_" + command)
    if chosen_by is not None or tool in mcp.UNCHECKED_TOOLS:
        return
    status, error = await read_status(session)

    def ask():
        if error is not None:
            raise mcp.KboxMcpError("boundary", error)
        return status
    mcp.refuse_billed(url, tool, ask)


async def refuse_served_count(session, gpu_type):
    """Refuse a start that names a GPU of an arch whose GPUs differ in SM count when this server
    serves it with another count than the catalog gives it (gpu_catalog.served_count_refusal), as
    kbox run's preflight does; the gpu_catalog read is made only for such a GPU."""
    from kerneltools.gpu_catalog import served_count_refusal, sm_count_row
    if not sm_count_row(gpu_type):
        return
    reply = await session.call_tool("gpu_catalog", {})
    text = "\n".join(c.text for c in reply.content if hasattr(c, "text"))
    if reply.isError:
        raise ValueError(f"--gpu {gpu_type}: gpu_catalog failed, so its SM count cannot be "
                         f"checked: {text}")
    cat = getattr(reply, "structuredContent", None)
    cat = json.loads(text or "{}") if cat is None else cat
    refusal = served_count_refusal(cat if isinstance(cat, dict) else {}, gpu_type, flag="--gpu")
    if refusal:
        raise ValueError(refusal)


async def require_trials(session):
    """Refuse ``--trials`` before any campaign on a server not advertising it."""
    status, error = await read_status(session)
    if error is not None:
        raise ValueError(f"--trials: server_status failed, so the trial export cannot be checked: {error}")
    caps = (status.get("capabilities") or {}).get(TRIALS_CAPABILITY)
    if not caps:
        raise ValueError(TRIALS_OLD_SERVER)
    return caps if isinstance(caps, dict) else {}


async def fetch_bundle(session, ref, *, limit, sleep=asyncio.sleep):
    """A spilled trial bundle paged home with fetch_blob and checked against size and SHA-256;
    storage rate limits are waited out a few times."""
    import zlib
    if not isinstance(ref, dict) or not str(ref.get("file") or "").startswith("returns/") \
            or type(ref.get("bytes")) is not int or not 0 <= ref["bytes"] <= limit:
        raise ValueError(f"the server named no trial bundle of at most {limit} bytes to fetch")
    chunks, offset, waits = [], 0, 0
    while True:
        reply = await session.call_tool("fetch_blob", {"path": ref["file"], "offset": offset,
                                                       "delete_after": True})
        text = "\n".join(c.text for c in reply.content if hasattr(c, "text"))
        if reply.isError:
            m = re.search(r"Storage rate limit exceeded.*?Retry after ([0-9.]+)", text)
            if m and waits < 5:            # a few waits per page, however many pages
                waits += 1
                await sleep(min(float(m.group(1)), 30.0) + 0.5)
                continue
            raise ValueError(f"fetching the trial bundle: {text}")
        page = getattr(reply, "structuredContent", None) or json.loads(text)
        if page.get("encoding") != "zlib+b64" or page.get("offset") != offset:
            raise ValueError("fetch_blob returned a page this client cannot read")
        if page.get("total_bytes") != ref.get("bytes"):
            raise ValueError("fetch_blob names a bundle of another size than the server's reply")
        # Never inflate past what the bundle can still hold.
        inflate = zlib.decompressobj()
        raw = inflate.decompress(base64.b64decode(page["data_b64"], validate=True), ref["bytes"] - offset + 1)
        if len(raw) != page.get("chunk_bytes") or offset + len(raw) > ref["bytes"] or inflate.unconsumed_tail:
            raise ValueError("fetch_blob page size mismatch")
        chunks.append(raw)
        offset += len(raw)
        waits = 0
        if page.get("eof"):
            break
        if not raw:
            raise ValueError("fetch_blob returned an empty page before the end")
    data = b"".join(chunks)
    if len(data) != ref.get("bytes") or hashlib.sha256(data).hexdigest() != ref.get("sha256"):
        raise ValueError("the trial bundle does not match its size and SHA-256")
    return data


def checked_trials(reply, bundle=None, *, requested=None):
    """``[(file name, bytes)]`` of a reply's trial artifacts, each checked against the reply's
    and the record's SHA-256 before anything is written."""
    from kernelbox import compileiq as ciq
    art = reply.get("trial_artifacts")
    if not isinstance(art, dict) or art.get("schema") != ciq.TRIALS_SCHEMA:
        raise ValueError("the server returned no trial artifacts (" + ciq.TRIALS_SCHEMA + ")")
    if requested is not None and art.get("selector") != requested:
        raise ValueError(f"the server answered selector {art.get('selector')!r}, not {requested!r}")
    rows = {t.get("index"): t for t in reply.get("trials") or ()}
    sent = [t.get("index") for t in art.get("trials") or ()]
    kind, arg = ciq.parse_trials(art.get("selector"))
    want = {"all": lambda: [t.get("index") for t in reply.get("trials") or ()],
            "list": lambda: arg,
            "top": lambda: [t.get("index") for t in ciq.select_trials(reply.get("trials") or [], art["selector"])]}
    if sent != want[kind]():
        raise ValueError(f"the server sent trials {sent} for {art.get('selector')!r}, not {want[kind]()}")
    if (reply.get("default_compile") or {}).get("cubin_sha256") and not art.get("default"):
        raise ValueError("default.cubin: the record has it and the server sent none")

    def raw_of(entry, name, recorded):
        if not isinstance(entry, dict) or entry.get("sha256") != recorded:
            raise ValueError(f"{name}: its SHA-256 is not the campaign record's")
        if "b64" in entry:
            raw = base64.b64decode(entry["b64"], validate=True)
        elif isinstance(entry.get("offset"), int) and bundle is not None:
            raw = bundle[entry["offset"]:entry["offset"] + entry.get("bytes", 0)]
        else:
            raise ValueError(f"{name}: neither inline bytes nor a place in a fetched bundle")
        if len(raw) != entry.get("bytes") or hashlib.sha256(raw).hexdigest() != recorded:
            raise ValueError(f"{name}: SHA-256 mismatch: the bytes are not the campaign's")
        return raw
    files = []
    if art.get("default"):
        files.append(("default.cubin", raw_of(art["default"].get("cubin"), "default.cubin",
                                             (reply.get("default_compile") or {}).get("cubin_sha256"))))
    for t in art.get("trials") or ():
        idx = t.get("index")
        row = rows.get(idx)
        if type(idx) is not int or row is None:
            raise ValueError(f"trial {idx!r}: not in the campaign record")
        for kind in ("acf", "cubin"):
            name = f"trial-{idx:04d}.{kind}"
            if t.get(kind) is None:
                if row.get(kind + "_sha256"):
                    raise ValueError(f"{name}: the record has it and the server sent none")
                continue
            files.append((name, raw_of(t[kind], name, row.get(kind + "_sha256"))))
    return files


def write_trials(reply, files, directory, *, top=3, kernel=None):
    """Write the checked artifacts, ``trials.tsv``, address-free ``NAME.sass`` listings and
    ``top.txt`` into a new ``directory`` -> the brief for summary.json."""
    from kernelbox import compileiq_summary as summary
    directory.mkdir(parents=True, exist_ok=False)
    for name, raw in files:
        (directory / name).write_bytes(raw)
    art = reply["trial_artifacts"]
    names = {name for name, _raw in files}
    exported = [t["index"] for t in art.get("trials") or ()]
    profiles, unread = {}, None
    for key, stem in [("default", "default"), *((i, f"trial-{i:04d}") for i in exported)]:
        if stem + ".cubin" not in names:
            continue
        try:
            profiles[key] = summary.sass_profile(str(directory / (stem + ".cubin")), kernel)
        except Exception as exc:       # noqa: BLE001 -- the bytes are written; reading is extra
            unread = f"{stem}.cubin: {exc}"
            if key == "default":       # no nvdisasm here: none will read
                break
            continue
        (directory / (stem + ".sass")).write_text(profiles[key]["listing"])
    rows = summary.trial_table(reply, exported, profiles, kernel=kernel)
    (directory / "trials.tsv").write_text(summary.render_tsv(rows))
    by_index = {t.get("index"): t for t in reply.get("trials") or ()}
    ranked = sorted((i for i in exported if i in profiles and isinstance(by_index[i].get("speedup"), (int, float))
                     and by_index[i].get("status") == "valid"),
                    key=lambda i: (-by_index[i]["speedup"], i))[:max(top, 0)]
    brief_top, text = [], []
    default_log = (reply.get("default_compile") or {}).get("log")
    for i in ranked if "default" in profiles else ():
        t = by_index[i]
        try:
            d = summary.sass_summary(str(directory / "default.cubin"), str(directory / f"trial-{i:04d}.cubin"),
                                     kernel=kernel, log_a=default_log, log_b=t.get("compiler_log"))
        except Exception as exc:       # noqa: BLE001 -- the files are written; the reading is extra
            unread = f"trial-{i:04d}.cubin: {exc}"
            continue
        brief_top.append({"index": i, "speedup": round(t["speedup"], 4), "instructions": d["instructions"],
                          "stall_cycles": d["stall_cycles"], "identical": d["identical"],
                          "opcode_delta": dict(list(d["opcode_delta"].items())[:8])})
        text += [f"#{i} search {t['speedup']:.3f}×", *summary.render_sass(d, ("untuned", f"#{i}")),
                 f"  rows: diff -u default.sass trial-{i:04d}.sass", ""]
    if text:
        (directory / "top.txt").write_text(
            f"{reply.get('campaign_id')}: the {len(brief_top)} fastest exported trials against the "
            "untuned build (default.cubin, the campaign's own ptxas).\nA search speedup is one "
            "paired round; only a validated winner is measured evidence.\n\n" + "\n".join(text))
    shas = [p["words_sha256"] for k, p in profiles.items() if k != "default"]
    return {"dir": directory.name, "selector": art.get("selector"), "trials": len(exported),
            "bytes": sum(len(raw) for _n, raw in files), "delivery": art.get("delivery"),
            "tsv": "trials.tsv", "top_txt": "top.txt" if text else None,
            "sass_read": len(shas), "distinct_sass": len(set(shas)) if shas else None,
            "same_as_untuned": (sum(1 for x in shas if x == profiles["default"]["words_sha256"])
                                if shas and "default" in profiles else None),
            "top": brief_top, "sass": f"not read here: {unread}" if unread else None}


def render_trials(b, out):
    """The trial export in a few lines: where, how much, the top trials' SASS change."""
    where = out / b["dir"]
    kb = b["bytes"] / 1024
    lines = [f"  trials: {b['trials']} ({b['selector']}) in {where}, {kb:.0f} KB"
             + (", fetched as one bundle" if b.get("delivery") == "bundle" else "")
             + f" · {b['tsv']}" + (f" · {b['top_txt']}" if b.get("top_txt") else "")]
    if b.get("distinct_sass") is not None:
        lines.append(f"  SASS: {b['distinct_sass']} distinct among {b['sass_read']} trials"
                     + (f", {b['same_as_untuned']} the same as untuned" if b.get("same_as_untuned") else ""))
    if b.get("sass"):
        lines.append(f"  SASS {b['sass']} (trials.tsv keeps the ptxas columns)")
    from kernelbox import compileiq_summary as summary
    for t in b.get("top") or ():
        n, st = t["instructions"], t["stall_cycles"]
        lines.append(f"  #{t['index']} {t['speedup']:.3f}×: " + ("identical SASS" if t["identical"] else
                     f"{n[0]} → {n[1]} instructions ({n[1] - n[0]:+d}) · stall {st[0]} → {st[1]}"
                     + (f" · {summary.delta_text(t['opcode_delta'], 6)}" if t["opcode_delta"] else "")))
    return lines


def progress(r):
    if r.get("status") == "queued" and r.get("queue_position"):
        from kernelbox import compileiq_summary as summary
        return f"{r.get('campaign_id', '')}  queued · " + summary.queue_text(
            {"position": r["queue_position"], "length": r.get("queue_length"),
             "waiting_for": r.get("waiting_for")})
    if "trials" not in r:
        # a start reply: the campaign is accepted, nothing has run
        return f"{r.get('campaign_id', '')}  {r.get('status', '')}"
    if r.get('mode') == 'validation':
        rounds = r.get('validation_progress') or {}
        return f"{r.get('campaign_id', '')}  {r.get('status', '')} · {rounds.get('completed', 0)}/{r.get('budget', {}).get('holdout_rounds', '?')} validation rounds"
    best = r.get("best")
    speed = f" · best {best['speedup']:.3f}× (search)" if best else ""
    rounds = r.get("validation_progress") if r.get("status") == "validating" else None
    tail = f" · validation {rounds.get('completed', 0)}/{rounds.get('total', '?')}" if rounds else ""
    return f"{r.get('campaign_id', '')}  {r.get('status', '')} · {r.get('trial_count', len(r.get('trials', [])))}/{r.get('budget', {}).get('trials', '?')} trials{speed}{tail}"


def trial_line(t, kernel=None):
    """One trial: its search speedup and ptxas resources."""
    from kernelbox import compileiq_summary as summary
    res = summary._res(summary._kernel_resources(t.get("compiler_log"), kernel))
    if t.get("status") == "valid" and isinstance(t.get("speedup"), (int, float)):
        return f"  trial {t.get('index')}: {t['speedup']:.3f}× (search)" + (f" · {res}" if res else "")
    return f"  trial {t.get('index')}: rejected: {(t.get('reason') or '')[:160]}"


_RATE_HINT = ("hint: this server charges every campaign dispatch to your GPU rate limit and "
              "predates the fix that waits it out. Restart with --benchtime 1 (about 3 s a "
              "trial, under 30 dispatches a minute), or `kbox compileiq validate {cid}` to "
              "validate the best completed candidate.")


async def run(args):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    from kernelbox import compileiq_summary as summary
    request = None
    trials = getattr(args, "export_trials", None)
    if trials is not None:
        # a typo fails here, not after a campaign
        if not getattr(args, "out", None):
            raise ValueError("--trials / --export-trials write files: add --out DIR")
        from kernelbox import compileiq as ciq
        ciq.parse_trials(trials)
    if args.command == "start":
        request = build_request(args)
        if args.dry_run or args.save_request:
            # the server's own check, before anything is written or sent
            from kernelbox import compileiq as ciq
            checked = ciq.validate_request(request)
        if args.save_request:
            args.save_request.write_text(json.dumps(request) + "\n")
        if args.dry_run:
            cases = [f"{(c['item'].get('func_names') or ['?'])[0]} grid {c['item']['plan']['steps'][0].get('grid')} "
                     f"block {c['item']['plan']['steps'][0].get('block')} compare {c['compare_outputs']}"
                     for c in checked["cases"]]
            out = {"ok": True, "dry_run": True, "arch": checked["arch"], "ptxas_flags": checked["ptxas_flags"],
                   "budget": checked["budget"], "cases": cases,
                   "saved": str(args.save_request) if args.save_request else None}
            print(json.dumps(out) if args.json else
                  f"request ok: {checked['arch']} · flags {checked['ptxas_flags'] or '(ptxas defaults)'} · "
                  f"budget {checked['budget']['trials']} trials, {checked['budget']['seconds']:g} s · "
                  + "; ".join(cases) + (f" · saved {args.save_request}" if args.save_request else ""))
            return 0
    _refuse_cpu_only()
    url, headers, chosen_by = connection(args)
    headers = {**headers, **_client_header()}
    async with streamablehttp_client(url, headers=headers, timeout=timedelta(seconds=120), sse_read_timeout=timedelta(seconds=120)) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            await refuse_unchosen_billed(session, url, chosen_by, args.command)
            if trials is not None:
                trial_caps = await require_trials(session)
            async def call(name, body):
                # This client posts directly: refuse what a Modal server cannot receive.
                from rsi_core import mcp as rsi_mcp
                too_big = rsi_mcp.request_size_problem(url, "compileiq_" + name, body)
                if too_big:
                    raise ValueError(too_big)
                reply = await session.call_tool("compileiq_" + name, body)
                structured = getattr(reply, "structuredContent", None)
                text = "\n".join(c.text for c in reply.content if hasattr(c, "text"))
                if reply.isError:
                    raise ValueError(text)
                return structured if structured is not None else json.loads(text)
            cmd = args.command
            if cmd in ("doctor", "list"):
                result = await call("capabilities" if cmd == "doctor" else "list", {})
            elif cmd == "start":
                await refuse_served_count(session, args.gpu_type)
                result = await call("start", {"request": request, "gpu_type": args.gpu_type})
                args.campaign_id = result["campaign_id"]
            elif cmd == 'validate':
                result = await call('start', {'validate_campaign_id': args.campaign_id,
                    'request': {'budget': {'seconds': args.seconds, 'holdout_rounds': args.rounds,
                                           'min_speedup': args.min_speedup}}})
                args.campaign_id = result['campaign_id']
            else:
                result = await call(cmd, {"campaign_id": args.campaign_id, **({"include_request": True} if cmd == "result" else {})})
                if cmd == "status" and not args.watch:
                    # compileiq_status pages 64 trials: read all.
                    while len(result.get("trials") or []) < (result.get("trial_count") or 0):
                        page = await call("status", {"campaign_id": args.campaign_id,
                                                     "after": len(result["trials"])})
                        if not page.get("trials"):
                            break
                        result["trials"] = result["trials"] + page["trials"]
            # The finished campaigns of this client's that the start removed to make room: said at
            # once, since --wait goes on to print the new campaign's result instead of this reply.
            removed = result.get("removed_campaigns") if cmd in ("start", "validate") else None
            if removed and not args.json:
                print(f"removed to make room: {', '.join(removed)} (this client's oldest finished "
                      "CompileIQ campaigns)", flush=True)
            if (cmd in ("start", "validate") and (args.wait or args.out)) or (cmd == "status" and args.watch):
                previous, cursor = None, 0
                kernel = None
                if request:
                    kernel = ((request.get("cases") or [{}])[0].get("item") or {}).get("func_names", [None])[0]
                while True:
                    # every poll's new trials, the last (terminal) poll's too
                    for t in result.get("trials") or ():
                        if not args.json:
                            print(trial_line(t, kernel), file=sys.stderr, flush=True)
                    cursor = result.get("next_cursor", cursor)
                    if result.get("terminal"):
                        break
                    line = progress(result)
                    if line != previous:
                        print(json.dumps({"campaign_id": result.get("campaign_id"), "status": result.get("status"),
                                          "trial_count": result.get("trial_count"),
                                          "best_speedup": (result.get("best") or {}).get("speedup"),
                                          "queue_position": result.get("queue_position")})
                              if args.json else line, file=sys.stderr, flush=True)
                        previous = line
                    await asyncio.sleep(1)
                    # Each poll carries only unseen trials.
                    result = await call("status", {"campaign_id": args.campaign_id, "after": cursor})
                result = await call("result", {"campaign_id": args.campaign_id, "include_request": True})
            brief = None
            if getattr(args, "out", None):
                if not result.get("terminal"):
                    raise ValueError("campaign is still running; use start --wait or result after completion")
                trial_files = source = None
                if trials is not None:
                    # A validation campaign runs no search: its trials are its parent's.
                    source_id = args.campaign_id
                    if result.get("mode") == "validation":
                        # set from the first publish, before the seed step can fail
                        source_id = (result.get("validation_parent")
                                     or (result.get("provenance") or {}).get("validation_parent"))
                        if not source_id:
                            raise ValueError("this validation campaign names no search it validates: "
                                             "no trials to export")
                    try:
                        source = await call("result", {"campaign_id": source_id, "trials": trials})
                        art = source.get("trial_artifacts") or {}
                        bundle = None
                        if art.get("delivery") == "bundle":
                            # Within the advertised cap and this client's own maximum.
                            limit = min(int(trial_caps.get("max_bytes") or ciq.TRIALS_MAX_BYTES),
                                        ciq.TRIALS_MAX_BYTES,
                                        art.get("bytes") if type(art.get("bytes")) is int else -1)
                            if limit < 0 or (art.get("bundle") or {}).get("bytes") != art.get("bytes"):
                                raise ValueError("the trial bundle's size is not the reply's")
                            bundle = await fetch_bundle(session, art.get("bundle"), limit=limit)
                        # every trial byte is checked before the export writes anything
                        trial_files = checked_trials(source, bundle, requested=trials)
                    except ValueError as exc:
                        if cmd == "result":
                            raise
                        raise ValueError(f"{exc}. Nothing was written; campaign {args.campaign_id} is "
                                         f"finished on the server: `kbox compileiq result "
                                         f"{args.campaign_id} --out DIR` exports it") from None
                brief = export_result(result, args.out)
                sass = winner_sass(result, args.out)
                if sass is not None:
                    brief["sass"] = sass
                if trial_files is not None:
                    # the kernel of the frozen request (a validation's is its parent's)
                    kernel = (((result.get("request") or {}).get("cases") or [{}])[0].get("item")
                              or {}).get("func_names", [None])[0]
                    brief["trial_export"] = write_trials(source, trial_files, args.out / "trials",
                                                         top=args.sass_top, kernel=kernel)
                    if source.get("campaign_id") != result.get("campaign_id"):
                        brief["trial_export"]["campaign_id"] = source.get("campaign_id")
                if sass is not None or trial_files is not None:
                    (args.out / "summary.json").write_text(json.dumps(brief, indent=2) + "\n")
            if brief is None and "trials" in result and (
                    cmd in ("status", "result") or (cmd in ("start", "validate") and result.get("terminal"))):
                brief = summary.summarize(result)
            if args.json:
                shown = result if (args.full or not brief) else brief
                if removed and "removed_campaigns" not in shown:
                    shown = dict(shown, removed_campaigns=removed)   # the start's, under --wait too
                print(json.dumps(shown))
            elif cmd == "doctor":
                where = args.boundary or (url if args.url else os.environ.get("KBOX_MCP_BOUNDARY")) or url
                if result.get("available") and result.get("artifact_store"):
                    print(f"CompileIQ {result.get('version')} ready on {where} · ptxas {result.get('ptxas')} · "
                          f"objectives {', '.join(result.get('objectives') or [])}")
                elif result.get("available"):
                    print(f"CompileIQ {result.get('version')} is installed on {where}, but the server has no "
                          "artifact store (--artifact-store): every campaign is refused")
                else:
                    print(result.get("reason", "unavailable"))
                if result.get("hint"):
                    print(result["hint"])
            elif cmd == "list":
                if not result["campaigns"]:
                    print("no campaigns visible to this client on this server (on a subclients token: "
                          "this session's; KBOX_MCP_CLIENT_ID=<the token's agent id> lists every session's)")
                for row in result["campaigns"]:
                    state = row["status"] + (f" #{row['queue_position']}" if row.get("queue_position") else "")
                    print(f"{row['campaign_id']}  {state:<12} {row.get('gpu_type') or '':<6} {(row.get('outcome') or '').replace('_', ' '):<25} {row.get('label', '')}")
            elif brief is not None:
                print("\n".join(summary.render(brief)))
                if isinstance(brief.get("sass"), dict):
                    print("\n".join(summary.render_sass(brief["sass"])))
                    s = brief["sass"]
                    print(f"  rebuilt here ({s.get('local_ptxas') or 'local ptxas'}; default.cubin too): "
                          + ("the same instruction words as winner.cubin" if s.get("rebuilt_matches_winner") else
                             "DIFFERENT words from winner.cubin: use the campaign's ptxas"))
                elif brief.get("sass"):
                    print(f"  SASS: {brief['sass']}")
                if brief.get("trial_export"):
                    print("\n".join(render_trials(brief["trial_export"], args.out)))
                if getattr(args, "out", None):
                    print(f"Saved {args.out}")
            else:
                print(progress(result))
                if result.get("status") == "queued" and result.get("queue_position"):
                    cid = result.get("campaign_id")
                    print(f"  it starts by itself: kbox compileiq status {cid} --watch follows it, "
                          f"kbox compileiq cancel {cid} removes it")
                if result.get("error"):
                    print(result["error"], file=sys.stderr)
            if "Rate limit exceeded" in str(result.get("error") or "") and not args.json:
                print(_RATE_HINT.format(cid=result.get("campaign_id", "ID")), file=sys.stderr)
            return 1 if result.get("status") in ("failed", "timed_out", "interrupted") or (cmd == "doctor" and not (result.get("available") and result.get("artifact_store"))) else 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Detached from campaign. Use kbox compileiq list/status to reconnect, or cancel to stop GPU work.", file=sys.stderr)
        return 130
    except Exception as exc:
        from rsi_core.mcp import KboxMcpError

        def describe(error):
            nested = getattr(error, "exceptions", None)
            if nested:
                return "; ".join(describe(e) for e in nested)
            # rsi_core's refusals say what to do in their hint (select a boundary, unset
            # KBOX_MCP_OFFLINE, wait for the deploy, ...)
            hint = error.hint if isinstance(error, KboxMcpError) else None
            return f"{error} ({hint})" if hint else str(error)
        message = describe(exc)
        if "unknown or inaccessible campaign_id" in message and _client_header():
            # A subclients token keys campaigns by session.
            message += ("; a campaign started from another session of this token is reached with "
                        "KBOX_MCP_CLIENT_ID=<the token's agent id> (see kbox compileiq list)")
        if "401" in message:
            # an explicit URL with no explicit credential goes out without one
            try:
                sent = bool(connection(args)[1])
            except Exception:
                sent = True
            if not sent:
                message += (" (no credential was sent: pass --token-file, or set KBOX_MCP_TOKEN / "
                            "KBOX_MCP_TOKEN_FILE for this URL, or use --boundary)")
        print(json.dumps({"ok": False, "error": message}) if args.json else f"CompileIQ: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
