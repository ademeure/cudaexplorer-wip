"""``kbox climb why``: where a candidate's warps wait, and an NCU summary. Runs ``lineinfo-split
ktime --quick`` on a candidate for one shape and prints its 1-3 KB lens; ``--ncu`` profiles the
same launch and prints its summary."""
from __future__ import annotations

import json
import os
import subprocess

from kernelbox import remote_run as rr
from kernelbox.climb.task import TaskError, launch_of, sm_echo_refusal
from kernelbox.ncu_run import cooperative_echo_gate

# ktime stdout bookkeeping, not the lens.
_NOISE = ("   stage wall ms:",)


def args_file(shape, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "args.json")
    with open(path, "w") as f:
        json.dump(shape.args_spec(), f)
    return path


def ktime(task, shape, cand, cand_dir: str, out_dir: str, *, classes=None,
          arch=None, gpu_type=None, boundary=None, timeout_s: float = 900.0) -> tuple:
    """``(exit code, lens text)`` of ``lineinfo-split ktime --quick``, on ``gpu_type`` when one is
    given (a pinned climb's GPU: ktime would otherwise take its arch's default GPU), through
    ``boundary`` when one is given (the boundary the climb's served-count check asked, which the
    inherited KBOX_MCP_BOUNDARY may not be)."""
    from kernelbox._kscope_cli import InlineSassError, run_kscope_cli
    ln = launch_of(shape, cand.launch, task.num_sms)
    cubin = os.path.join(cand_dir, "kernel.cubin")
    subargs = ["ktime", cubin, "--kernel", task.entry,
               "--grid", ",".join(map(str, ln["grid"])),
               "--block", ",".join(map(str, ln["block"])),
               "--args", "@" + args_file(shape, out_dir), "--quick",
               "--arch", arch or task.arch, "--out", out_dir]
    if ln["smem"]:
        subargs += ["--shmem", str(ln["smem"])]
    if shape.cooperative:
        subargs += ["--cooperative"]
    if classes:
        subargs += ["--classes", classes]
    if gpu_type:
        subargs += ["--gpu-type", gpu_type]
    src = os.path.join(cand_dir, "source.cu")
    try:
        p = run_kscope_cli(
            subargs, timeout_s=timeout_s,
            extra_env={"KBOX_MCP_BOUNDARY": boundary} if boundary else None)
    except InlineSassError as e:
        return 2, str(e)
    except subprocess.TimeoutExpired:
        return 3, f"ktime timed out after {timeout_s:.0f} s"
    lines = [ln_ for ln_ in (p.stdout or "").splitlines() if not ln_.startswith(_NOISE)]
    text = "\n".join(lines)
    if p.returncode != 0:
        text += "\n" + (p.stderr or "")[-2000:]
    if os.path.isfile(src):
        text += f"\nsource: {src}"
    return p.returncode, rr.redact(text.strip())


def ncu_item(task, shape, cand) -> dict:
    """One profile_cubin item for ``shape``'s launch, seeded as remote_run seeds it
    (:func:`kernelbox.remote_run.profile_item`, as ``kbox profile`` builds it)."""
    ln = launch_of(shape, cand.launch, task.num_sms)
    return rr.profile_item(cand.cubin, task.entry, shape.args_spec(),
                           grid=ln["grid"], block=ln["block"], smem=ln["smem"],
                           cooperative=bool(shape.cooperative))


def ncu(remote, task, shape, cand, *, timeout_s: float = 300.0) -> str:
    item = ncu_item(task, shape, cand)
    rr.check_profile_capability([item], remote)
    try:
        remote.check_cubins_load([item])
    except AttributeError:
        pass
    gpu_type = getattr(remote, "gpu_type", None)
    res = remote.call("profile_cubin_batch", {"items": [item], "priority": "background",
                                              **({"gpu_type": gpu_type} if gpu_type else {})})
    r = (res.get("results") or [{}])[0] if isinstance(res, dict) else {}
    refused = sm_echo_refusal(task, rr.gpu_of(r))
    if refused:
        raise TaskError(refused)
    cooperative_echo_gate(r, item)
    if not r.get("ok", True) and r.get("error"):
        return rr.redact(f"profile_cubin failed: {r.get('error')}")
    head = r.get("summary_header") or ""
    summ = r.get("summary")
    body = json.dumps(summ, indent=None, separators=(", ", ": ")) if isinstance(summ, (dict, list)) \
        else str(summ or "")
    return rr.redact(f"{head}\n{body}".strip())
