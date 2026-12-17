# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mcp==1.30.0"]
# ///
"""Check an installation with read-only requests. The worker router answers without launching a GPU."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from rsi_core import mcp
from rsi_core.release_records import PUBLISHED_RECORDS, git_tree, tree_digest

if __package__:
    from .clients import load
else:
    from clients import load


STARTERS = ("starter_saxpy_fma", "starter_gemm", "starter_complex_math",
            "starter_loopy", "starter_registers", "starter_scoreboards")
DEPLOY = "uv run deploy.py"


def installer_command(record, clients):
    """The installer writes its client file under <workspace>/<environment>/."""
    standalone = clients.keys() == {"kbox"}
    command = "uv run deploy.py" + (" --kernelbox-only" if standalone else "")
    environment = record.parent.name
    if (environment != ("cudaexplorer-kbox" if standalone else "cudaexplorer")
            and re.fullmatch(r"[a-z][a-z0-9-]{0,39}", environment)):
        command += " --env " + environment
    return command


def checkout(root, *, studio=True):
    """Read the expected release from the same Git commit that the installer packs."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)

    try:
        commit = git("rev-parse", "--verify", "HEAD").decode().strip()
        manifest = json.loads(git("show", f"{commit}:DISTRIBUTION.json"))
        if not studio:
            return manifest, commit, None
        folder = "studio/kernelscope/demos/inline_sass"
        paths = git("ls-tree", "-z", "--name-only", f"{commit}:{folder}").decode().split("\0")
    except (OSError, subprocess.CalledProcessError, ValueError):
        raise SystemExit("Run this check from the Git clone you used to deploy CUDA Explorer.") from None
    sources = {p[:-3] for p in paths if p.endswith(".cu")}
    plans = {p[:-5] for p in paths if p.endswith(".toml")}
    if not sources or sources != plans or not all(re.fullmatch(r"demo[0-9]+_[a-z0-9_]+", p) for p in sources):
        raise SystemExit("Expected a launch plan for every short example in the release.")
    return manifest, commit, ["example_" + p.split("_", 1)[1] for p in sorted(sources)]


def published_source(root, commit):
    """The source commit of the published release whose images HEAD installs, or None.

    Its images report that commit, which a squashed or shallow clone does not contain. The files
    are the release's when HEAD's tree digest is the records' (docs/releasing.md)."""
    try:
        records = [json.loads(subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=root,
                                                      stderr=subprocess.DEVNULL)) for rel in PUBLISHED_RECORDS]
        source, tree = records[0]["commit"], records[0]["tree_sha256"]
        if records[1]["commit"] != source or records[1]["tree_sha256"] != tree:
            return None
        return source if tree_digest(git_tree(root, commit)) == tree else None
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
        return None


def same_targets(actual, expected):
    return (isinstance(actual, list)
            and all(isinstance(arch, str) for arch in actual)
            and sorted(actual) == sorted(expected))


class CheckFailed(Exception):
    """A request or a release check failed without exposing any response data."""


def check_commit(service, stamp, expected):
    """``expected`` is HEAD, or (HEAD, the published release's source commit) for a release."""
    if expected is None:
        return
    head, source = expected if isinstance(expected, tuple) else (expected, None)
    stamp = stamp if isinstance(stamp, dict) else {}
    actual = stamp.get("commit")
    if (not isinstance(actual, str) or not re.fullmatch(r"[a-f0-9]{40}", actual)
            or stamp.get("dirty", False) is not False or (service == "studio" and stamp.get("stamped") is not True)):
        raise CheckFailed(f"The {service} did not report its commit. Redeploy with {DEPLOY} from your checkout.")
    if actual == source:
        print(f"The {service} is running the published release {source[:12]}, whose files commit "
              f"{head[:12]} has.", flush=True)
        return
    if actual != head:
        raise CheckFailed(f"The {service} is running a different commit ({actual[:12]}). "
                          f"To install {head[:12]}, run {DEPLOY}.")
    print(f"The {service} is running commit {head[:12]}.", flush=True)


async def check(clients, manifest, *, commit=None, examples=None):
    async def verify(role, validate, *params):
        phase = f"{role} connection"

        async def call(name, **args):
            nonlocal phase
            phase = name
            start = time.monotonic()
            data = await ask(name, args)
            if not isinstance(data, dict) or data.get("ok", True) is not True:
                raise CheckFailed(f"The installation could not answer {name}. Check the app logs in Modal.")
            print(f"{name} replied in {time.monotonic() - start:.2f} s.", flush=True)
            return data

        try:
            start = time.monotonic()
            async with mcp.installation_probe(*clients[role], timeout_s=300) as ask:
                print(f"Connected to {role} in {time.monotonic() - start:.2f} s.", flush=True)
                await validate(call, *params)
        except Exception as exc:
            # The SDK wraps validation failures in its nested task groups. Only
            # our own messages are safe to print, never the server's payload.
            while isinstance(exc, ExceptionGroup):
                exc = exc.exceptions[0]
            if isinstance(exc, CheckFailed):
                raise exc from None
            raise CheckFailed(f"The {phase} failed ({type(exc).__name__}). Check the app logs in Modal.") from None

    if not clients or clients.keys() - {"studio", "kbox"}:
        raise SystemExit("Check your private installation file. No valid endpoints were selected.")
    print("Starting idle CPU services if needed…", flush=True)
    # The studio and the router run in separate CPU containers. Let a cold
    # installation start both before either client waits for its second request.
    try:
        async with asyncio.TaskGroup() as checks:
            if "studio" in clients:
                checks.create_task(verify("studio", check_studio, manifest, commit, examples, "kbox" not in clients))
            if "kbox" in clients:
                checks.create_task(verify("kbox", check_router, commit))
    except* CheckFailed as errors:
        raise SystemExit("\n".join(str(error) for error in errors.exceptions)) from None
    if "kbox" in clients:
        print("No GPU job ran.")


async def check_studio(call, manifest, commit, examples, cpu_only):
    studio = await call("status", full=True)
    check_commit("studio", studio.get("build"), commit)
    if examples is not None:
        ui = studio.get("ui")
        templates = ui.get("kernel_templates") if isinstance(ui, dict) else None
        if not isinstance(templates, list):
            raise CheckFailed("The studio did not report its kernel templates.")
        for field, label, wanted in (("short", "short examples", examples), ("starter", "starters", STARTERS)):
            names = [t.get("id") for t in templates if isinstance(t, dict) and t.get(field) is True]
            if not same_targets(names, wanted):
                raise CheckFailed(f"The studio's {label} differ from this release. Redeploy from this checkout.")
        print(f"New kernel offers {len(examples)} short examples and {len(STARTERS)} starters.", flush=True)
    state = studio.get("execution")
    if not isinstance(state, dict) or state.get("cpu_only") is not cpu_only:
        raise CheckFailed(f"The studio mode differs from the saved configuration. Run {DEPLOY} tokens.")
    compiler = state.get("compile")
    if not isinstance(compiler, dict) or compiler.get("available") is not True:
        raise CheckFailed("The studio cannot find the CUDA compiler and disassembler. Check the image and redeploy.")
    targets = state.get("compile_arches")
    expected = manifest["architectures"] + manifest["cuda_only"]
    if not same_targets(targets, expected):
        raise CheckFailed("The studio's CUDA targets differ from this release. Check the CUDA toolkit and redeploy.")
    limited = state.get("cuda_only_arches")
    if not same_targets(limited, manifest["cuda_only"]):
        raise CheckFailed("The studio's CUDA-only targets differ from this release. Redeploy from this checkout.")
    store = await call("list_kernels", limit=1)
    total, rows = store.get("total"), store.get("kernels")
    if (type(total) is not int or total < 0 or not isinstance(rows, list)
            or len(rows) != min(total, 1) or any(not isinstance(row, dict) for row in rows)):
        raise CheckFailed("The studio could not list your saved kernels.")
    print(f"The studio reports {len(targets)} CUDA targets and {total} saved kernels.", flush=True)
    if cpu_only:
        print("CPU-only installation confirmed.")
        return
    if state.get("configured") is not True:
        raise CheckFailed(f"The studio has no GPU router configured. Run {DEPLOY} again.")


async def check_router(call, commit):
    catalog = await call("gpu_catalog")
    card = catalog.get("default_gpu_type")
    gpus = catalog.get("gpus")
    if not isinstance(card, str) or not card.strip() or not isinstance(gpus, list) or not any(
            isinstance(row, dict) and row.get("gpu_type") == card and row.get("selectable") is True for row in gpus):
        raise CheckFailed(f"The router has no selectable default GPU. Choose one, for example {DEPLOY} --gpu L4.")
    for attempt in range(3):
        reply = await call("server_status")
        app = reply.get("gpu_app")
        status = app.get("state") if isinstance(app, dict) else None
        if status not in ("checking", "importing") or attempt == 2:
            break
        await asyncio.sleep(2)
    check_commit("router", reply.get("code_version"), commit)
    backend = reply.get("backends")
    if not isinstance(backend, dict) or backend.get("gpu") != "modal" or reply.get("stale_code") is True:
        raise CheckFailed("The router did not report an up-to-date Modal backend. Redeploy from this checkout.")
    if status != "ready":
        raise CheckFailed("The GPU app is not ready. Wait for the deployment to finish, then run this check again.")
    print(f"The GPU router reports {card} as its default. The GPU app is ready.")


if __name__ == "__main__":
    record = Path(sys.argv[1])
    clients = load(record)
    DEPLOY = installer_command(record, clients)
    root = Path(__file__).resolve().parents[1]
    expected, commit, examples = checkout(root, studio="studio" in clients)
    source = published_source(root, commit)
    asyncio.run(check(clients, expected, commit=(commit, source) if source else commit, examples=examples))
