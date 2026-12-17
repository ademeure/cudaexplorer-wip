"""Guarded deploy of the router and GPU apps (``python -m kernelbox.deploy deploy --env E``): an
explicit Modal environment, a clean checkout and pinned tool and image evidence."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
import sys

import modal

# Importing these registers every function on the shared app (see ``_preflight_registry``).
from kernelbox import gpu_app_state, modal_shared
from kernelbox import modal_sandbox  # noqa: F401
from kernelbox import modal_mcp_server  # noqa: F401


# Exit status when Modal's scheduled-functions quota refuses the sweep.
SWEEP_QUOTA_RC = 7
# The quota error, not any InvalidError mentioning the words.
_SCHEDULE_QUOTA = re.compile(r"reached limit of \d+ scheduled functions")

_EXPECTED_FUNCTIONS = frozenset({
    "OneOffGpuEvaluator.*",  # class methods show as .*
    "TrustedGpu.*",
    "HarnessGpuEvaluator.*",
    "CpuNvrtcCompiler.*",
    "CpuNvrtcBatchCompiler.*",
    "cubin_cache_sweep",
    "mcp_server",
})


def _registry_names() -> list:
    """Objects registered by loaded KernelBox modules, classes as ``ClassName.*``. Name
    overrides, app.include and external registrations are unsupported (source-gated)."""
    found = {}
    for mod_name in sorted(sys.modules):
        # kerneltools too, so a module's objects count wherever it lives (the library under
        # KernelBox registers none today)
        if mod_name.split(".")[0] not in ("kernelbox", "kerneltools"):
            continue
        mod = sys.modules.get(mod_name)
        if mod is None:  # a test's import blocker
            continue
        if getattr(mod, "__name__", mod_name) != mod_name:
            continue     # an old name the compatibility table serves; its module is read under its own
        for name, obj in list(vars(mod).items()):
            if isinstance(obj, modal.Cls):
                cls_name = getattr(obj, "__name__", None)
                if not isinstance(cls_name, str):
                    continue
                key = f"{cls_name}.*"
            elif isinstance(obj, modal.Function):
                try:
                    if obj.app is not modal_sandbox.app and obj.app is not modal_shared.gpu_app:
                        continue
                except Exception:           # noqa: BLE001 — a from_name handle
                    continue
                key = name
            else:
                continue
            found.setdefault(id(obj), ([], obj))[0].append(key)
    return [(names, obj) for names, obj in found.values()]


# The GPU app's classes; everything else is the router's.
_GPU_APP_FUNCTIONS = frozenset(f"{c}.*" for c in gpu_app_state.GPU_CLASSES)


def app_name_of(obj) -> "str | None":
    from modal._utils.async_utils import synchronizer
    raw = synchronizer._translate_in(obj)
    app = getattr(raw, "_app", None)
    return getattr(app, "name", None) if app is not None else None


def _preflight_apps(registry=None) -> int:
    """GPU classes on the GPU app, the rest on the router's (the router looks GPU classes up by
    that name). 0, or 4 on a misplaced object."""
    bad = []
    for names, obj in (_registry_names() if registry is None else registry):
        want = (gpu_app_state.GPU_APP_NAME if any(n in _GPU_APP_FUNCTIONS for n in names)
                else modal_sandbox.APP_NAME)
        got = app_name_of(obj)
        if got != want:
            bad.append(f"{sorted(set(names))}: on app {got!r}, want {want!r}")
    if bad:
        print("[deploy] objects on the wrong Modal app (kernelbox.gpu_app_state):\n  "
              + "\n  ".join(bad), file=sys.stderr, flush=True)
        return 4
    return 0


def registered_functions() -> dict:
    """``{name: object}`` for this deploy; an object with several names under the most common."""
    out = {}
    for names, obj in _registry_names():
        out[max(dict.fromkeys(names), key=names.count)] = obj
    return out


def expected_functions(environ=None) -> frozenset:
    """:data:`_EXPECTED_FUNCTIONS` for this package (fast has no HarnessGpuEvaluator)."""
    if modal_shared.package_has_harness(environ):
        return _EXPECTED_FUNCTIONS
    return _EXPECTED_FUNCTIONS - {"HarnessGpuEvaluator.*"}


def _preflight_registry(registered_names) -> int:
    """Every expected function is registered, so a forgotten import cannot push a shrunken
    registry. 0, or 4 on a missing one."""
    present = set(registered_names)
    missing = []
    for expected in expected_functions():
        if expected.endswith(".*"):
            prefix = expected[:-2]
            if not any(p.startswith(prefix + ".") or p == prefix
                       for p in present):
                missing.append(expected)
        elif expected not in present:
            missing.append(expected)
    if missing:
        print(
            f"[deploy] registry incomplete — missing "
            f"{sorted(missing)}. Registered: {sorted(present)}. "
            "Someone likely added a new worker module without "
            "importing it in deploy.py. Refusing to deploy a "
            "shrunken registry that would silently remove "
            "functions from Modal.",
            file=sys.stderr, flush=True,
        )
        return 4
    return 0


def _preflight_modal_auth() -> int:
    """Usable local Modal credentials before any expensive work."""
    # Env tokens or ~/.modal.toml.
    has_env_auth = (os.environ.get("MODAL_TOKEN_ID")
                    and os.environ.get("MODAL_TOKEN_SECRET"))
    has_file_auth = os.path.isfile(
        os.path.expanduser("~/.modal.toml"))
    # In a Modal container code acts as its workspace with no token.
    has_container_auth = (os.environ.get("MODAL_IS_REMOTE") == "1"
                          and bool(os.environ.get("MODAL_IDENTITY_TOKEN")))
    if not (has_env_auth or has_file_auth or has_container_auth):
        print(
            "[deploy] Modal auth not found.\n"
            "  Set MODAL_TOKEN_ID + MODAL_TOKEN_SECRET env vars, "
            "or run `modal token new` to configure ~/.modal.toml.",
            file=sys.stderr, flush=True,
        )
        return 3
    return 0


# "router" (which also starts the GPU child) or "gpu".
_DEPLOY_PART = "router"


def _record_deploy(entry: dict) -> None:
    """Append the preflight's verdict to ``$XDG_STATE_HOME/kernelbox/modal-deploys.jsonl``
    before anything reaches Modal. Best effort."""
    import json
    import time
    try:
        sha = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                              "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        sha = None
    # the environment is the deploy's target, which main has made MODAL_ENVIRONMENT (rule A); the entry
    # holds no other value from the environment and no path
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": sha,
           "environment": os.environ.get("MODAL_ENVIRONMENT"), "part": _DEPLOY_PART, **entry}
    from kernelbox import release_bins
    path = release_bins.deploy_log_path()
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        # Owner-only: override reasons are free text.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    except OSError as exc:
        print(f"[deploy] could not write the deploy log {path}: {exc}", file=sys.stderr,
              flush=True)


def _preflight_checkout(allow_dirty: bool = False) -> int:
    """Refuse units from another checkout (an editable rsi_core elsewhere would ship its
    sass-isa), then tracked changes unless ``allow_dirty``. 0, or ``checkout_guard.REFUSE_RC``."""
    from kernelbox import checkout_guard
    return checkout_guard.check() or checkout_guard.check_clean(allow_dirty)


def _installer_image() -> bool:
    """Whether this tree is the installer image's (studio/cloud/bootstrap.py): no .git, and the
    marker build_installer.py writes at its root."""
    from kernelbox import _modal_prebuilt
    root = _modal_prebuilt.repo_root()
    return not (root / ".git").exists() and (root / _modal_prebuilt.INSTALLER_MARKER).is_file()


def _cuda_edit_verdict(manifest, expect, override):
    """Check the source build against its own installation metadata, including the commit."""
    from pathlib import Path
    import json

    problems = []
    try:
        stamp = json.loads((Path(__file__).resolve().parents[4] / "INSTALLER.json").read_bytes())
        entry = manifest["binaries"]["cuda-edit"]
        if not stamp["commit"] or manifest["commit"] != stamp["commit"] or (
                entry["record"]["release"] != stamp["commit"]):
            problems.append("cuda-edit and the application come from different checkouts")
        if stamp["cuda_edit_sha256"] != entry["sha256"]:
            problems.append("cuda-edit changed after the source build")
        if expect and not entry["sha256"].startswith(expect):
            problems.append("cuda-edit does not match the requested build")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        problems.append(f"the installer metadata is missing or incomplete ({exc})")
    return "source build check failed", problems, False, "checked against the source build"


def _override(env: str) -> "str | None":
    """KBOX_MODAL_BINS_OVERRIDE's reason, where a deploy to the Modal environment ``env`` may use it: in
    the installer image, which has no serve and ships `make modal-bins` bytes, or in a deploy to an
    environment other than production (a dev router of a branch, or from a box without the serve).
    Empty when unset; None when set for a checkout's deploy to production, which nothing passes over."""
    from kernelbox import modal_bins
    from rsi_core import deploy_guard
    reason = (os.environ.get(modal_bins.OVERRIDE_ENV) or "").strip()
    return None if reason and env == deploy_guard.PRODUCTION and not _installer_image() else reason


def _cuda_edit_entry(manifest: dict) -> dict:
    """The deploy log's ``cuda_edit``: its sha256 and release commit, or ``recorded`` for a rollback."""
    rec = (manifest["binaries"].get("cuda-edit") or {}).get("record") or {}
    return {k: rec[k] for k in ("sha256", "release", "recorded") if k in rec}


def _preflight_modal_bins(env: str, expect: "str | None" = None) -> int:
    """The fetched, glibc-compatible tools (kernelbox.release_bins), complete current overlays and
    scheduler data in every built image (pulls only under revalidated release evidence). Every image
    ships its manifest's bytes, and the cuda-edit is this checkout's to ship (:func:`_cuda_edit_verdict`;
    ``expect`` is the sha256 the installer requested, ``--expect-cuda-edit``).
    ``env`` is the Modal environment the deploy goes to, as its caller resolved it (rule A)."""
    from kernelbox import _modal_prebuilt, modal_shared, modal_bins, release_bins

    def refuse(head, problems, tail=""):
        print(f"[deploy] {head}:\n  " + "\n  ".join(problems) + tail,
              file=sys.stderr, flush=True)
        return 5

    fetch_again = ("\n  Rerun `uv run deploy.py` at the checkout root with the same environment and options.")
    rule = ("\n  Use the cuda-edit built from the same checkout as the application. See docs/modal.md.")
    override = _override(env)
    if override is None:
        return refuse(f"{modal_bins.OVERRIDE_ENV} is set for a deploy to production, which only the installer "
                      "image may do", ["nothing passes over the cuda-edit check of a checkout's deploy to "
                                       "production: unset it (no deploy env file may set it either)"], rule)
    try:
        skip = _modal_prebuilt.preflight_skip()
    except _modal_prebuilt.PrebuiltError as exc:
        print(f"[deploy] {exc}", file=sys.stderr, flush=True)
        return 5
    if skip:
        # the pulled images ship the release record's binaries, which revalidate() matched with the
        # fetched manifest, so the cuda-edit check still runs and the record names what shipped. A slim
        # installer image fetches nothing (build_installer.py --slim) and has nothing here to check.
        entry, how = {"prebuilt": _modal_prebuilt.deploy_entry()}, "the release's, not fetched here"
        try:
            manifest = release_bins.read_manifest()
        except modal_bins.ModalBinsError as exc:
            if not _installer_image():
                return refuse("the fetched binaries' manifest cannot be read", exc.problems, fetch_again)
            manifest = None
        if manifest is not None:
            heading, problems, overridden, how = _cuda_edit_verdict(manifest, expect, override)
            if problems:
                return refuse(heading, problems, rule)
            entry.update(cuda_edit=_cuda_edit_entry(manifest), overridden=overridden)
        print(f"[deploy] skipped the native-tool, overlay and scheduler-bundle checks: {skip}; "
              f"cuda-edit: {how}", flush=True)
        _record_deploy(entry)
        return 0
    pulled = _modal_prebuilt.pulled()

    if not modal_bins.sources_present():
        print("[deploy] no sass-isa sibling: the images ship without the "
              "native SASS tools", file=sys.stderr, flush=True)
        return 0
    try:
        found, manifest = release_bins.load()
    except modal_bins.ModalBinsError as exc:
        return refuse("the native SASS tools for the images are not the fetched bytes",
                      exc.problems, fetch_again)
    shas = {name: manifest["binaries"][name]["sha256"] for name in modal_bins.NAMES}
    # What the images held at import: the checks above re-read files later.
    shipped = list(modal_shared._SHIPPED)
    # A moved tools tree would ship ``sass`` without the overlay that drives it.
    spec = modal_shared._sass_assembler_overlay_spec(found)
    problems = modal_shared._overlay_problems(spec)
    if problems:
        return refuse("the sass-isa assembler overlay is incomplete (a moved tools "
                      "tree? fix modal_shared before deploying)", problems)
    want_overlay = sorted((str(local), rel) for local, rel in spec[1])
    bad = []
    labels = [ent.get("label") for ent in shipped]
    tool_images = modal_shared.sass_tool_images()
    for label in tool_images:
        want = 0 if label in pulled else 1
        if labels.count(label) != want:
            bad.append(f"image {label!r}: defined {labels.count(label)} times with the "
                       "SASS tools, want " + ("once" if want else "0 (the release image is pulled)"))
    for ent in shipped:
        label = ent.get("label")
        if label not in tool_images:
            bad.append(f"image {label!r}: not one of {tool_images}")
        bins = ent.get("bins") or {}
        for name in modal_bins.NAMES:
            if name not in bins:
                bad.append(f"image {label!r}: shipped without {name}")
            elif bins[name][1] != shas[name]:
                bad.append(f"image {label!r}: {name} {bins[name][0]} had sha256 "
                           f"{bins[name][1][:16]} when the image was defined, not its manifest's "
                           f"{shas[name][:16]}")
            elif bins[name][0] != str(found[name].resolve()):
                bad.append(f"image {label!r}: {name} from {bins[name][0]}, not {found[name]}")
        if ent.get("overlay") != want_overlay:
            bad.append(f"image {label!r}: its assembler overlay is not the checked one "
                       "(a file appeared or went away after the image was defined?)")
    if bad:
        return refuse("the images do not ship the checked SASS tools", bad)
    heading, problems, overridden, how = _cuda_edit_verdict(manifest, expect, override)
    if problems:
        return refuse(heading, problems, rule)
    # The scheduler bundle the MCP image ships for sass_resize's audit.
    if "mcp" in pulled:
        print("[deploy] scheduler bundle: not checked, the mcp image (its only shipper) "
              "is the release's", flush=True)
        sched = []
    else:
        sched = modal_shared.sched_bundle_problems(spec[0])
    if sched:
        return refuse("the scheduler of record's bundle is incomplete or not the pinned "
                      "bytes (SASS_SCHED_DATA)", sched)
    # the binaries as sha256s and commits, and whether the serve check was overridden: never a path or a
    # value from the environment or an env file (the tools tree, the serve's, the override's reason, the
    # unit), which the output above and below says instead
    cuda = _cuda_edit_entry(manifest)
    _record_deploy({"pins": shas, "engine": modal_bins.PIN["sass"]["engine"], "cuda_edit": cuda,
                    "overridden": overridden, "images": [e.get("label") for e in shipped],
                    "prebuilt": _modal_prebuilt.deploy_entry()})
    print(f"[deploy] native SASS tools: {', '.join(sorted(found))} = the fetched bytes "
          f"(sass {modal_bins.PIN['sass']['engine']} {shas['sass'][:12]}, cuda-edit "
          f"{shas['cuda-edit'][:12]}"
          + (f" of release {cuda['release'][:12]}" if cuda.get("release") else "")
          + f"; {len(shipped)} images; glibc <= {'.'.join(map(str, modal_bins.IMAGE_GLIBC))}); {how}"
          + f"\n[deploy] the images ship sass-isa from {os.path.realpath(spec[0])}", flush=True)
    return 0


# Exit status when the Modal environment is not named explicitly (rule A).
ENV_RC = 8
# Exit status when the deploy would move the live router's address.
ADDRESS_RC = 11


def _check_sync_calls() -> None:
    """The deploy's look at the one private Modal method the router's SYNC calls use
    (_gpu_client.sync_call_starter; the router runs the deploy's Modal client). Without it the
    router spawns every GPU call, which works, but a reply past 7,600 bytes goes through the task
    store again, so the deploy says so and goes on."""
    from kernelbox import _gpu_client
    if _gpu_client.sync_call_starter() is None:
        print(f"[deploy] WARNING: modal {modal.__version__} lacks the private "
              "_Function._call_function_nowait the router's SYNC calls use, so this deploy's "
              "router spawns every GPU call, and a reply past 7,600 bytes spills to the task "
              "store (kernelbox._gpu_client.sync_call_starter)", file=sys.stderr, flush=True)


def _live_router_url(env: str) -> "str | None":
    """The router's address as Modal serves it in ``env`` now (kernelbox.modal_shared.live_router_url)."""
    return modal_shared.live_router_url(env)


def _router_app_states(env: str) -> set:
    """The states Modal's app list of ``env`` shows for KernelBox (kernelbox.modal_shared.router_app_states)."""
    return modal_shared.router_app_states(env)


def _preflight_router_address(env: str) -> int:
    """The live router keeps its address: Modal must serve it at the host of the label mcp_server was
    registered with at this process's import (kernelbox.mcp.modal.MCP_SERVER_LABEL, never the environment read
    again), a stopped one comes back with the suffix its records hold, and one Modal lists with no router
    refuses (kernelbox.modal_shared.router_address_refusal). A first deploy passes. Every deploy asks Modal
    itself, the installer's included, so a lookup that fails after the installer's Secret writes leaves a
    partial install, which the installer's refusal names. 0, or ADDRESS_RC."""
    import importlib
    label = importlib.import_module("kernelbox.mcp.modal").MCP_SERVER_LABEL or modal_shared.ROUTER_LABEL
    try:
        why = modal_shared.router_address_refusal(env, _live_router_url(env), states=lambda: _router_app_states(env),
                                                  held=lambda: modal_shared.held_router_suffix(env), label=label)
    except Exception as exc:                    # noqa: BLE001 - a lookup that failed: said, nothing deployed
        why = f"the live router's address in {env} cannot be read ({type(exc).__name__}: {str(exc)[:200]})"
    if why is None:
        return 0
    print(f"[deploy] refused: {why}. Nothing was deployed.", file=sys.stderr, flush=True)
    return ADDRESS_RC


def _parse(argv) -> tuple:
    """(command, options) of ``[deploy|endpoint] [--env E] [--allow-dirty] [--expect-cuda-edit
    SHA256]``: ``(cmd, None)`` for an unknown command, ``(cmd, status)`` when argparse exited."""
    import argparse
    argv = list(argv)
    cmd = argv.pop(0) if argv and not argv[0].startswith("-") else "deploy"
    if cmd not in ("deploy", "endpoint", "deploy-gpu"):
        return cmd, None
    ap = argparse.ArgumentParser(prog=f"python -m kernelbox.deploy {cmd}", exit_on_error=False)
    ap.add_argument("-e", "--env", help="the Modal environment (required to deploy: --env, "
                    "or MODAL_ENVIRONMENT; main needs --env main)")
    if cmd in ("deploy", "deploy-gpu"):
        from kernelbox.release_bins import sha256_arg
        ap.add_argument("--allow-dirty", action="store_true",
                        help="deploy a checkout with tracked changes (said loudly, logged)")
        ap.add_argument("--expect-cuda-edit", metavar="SHA256", type=sha256_arg,
                        help="refuse unless the built cuda-edit has this SHA-256 digest")
    try:
        return cmd, ap.parse_args(argv)
    except argparse.ArgumentError as exc:
        print(f"[deploy] {exc}", file=sys.stderr, flush=True)
        return cmd, 2
    except SystemExit as exc:
        return cmd, 2 if exc.code else 0


def _target_environment(opts) -> "str | None":
    """Rule A: the environment ``--env`` or ``MODAL_ENVIRONMENT`` names,
    made this process's, or None."""
    from rsi_core import deploy_guard
    try:
        env = deploy_guard.environment(opts.env)
    except deploy_guard.Refused as exc:
        print(f"[deploy] refused: {exc}. Nothing was deployed.", file=sys.stderr, flush=True)
        return None
    return deploy_guard.select(env)


# Exit status: the GPU record could not be written.
GPU_STATE_RC = 9
# Exit status: the router deployed, the GPU app failed.
GPU_DEPLOY_RC = 10
# Set by tests: no GPU child starts.
NO_REAL_DEPLOY_ENV = "KBOX_REFUSE_REAL_DEPLOY"


def _write_gpu_state(state: str, build: str, **extra) -> dict:
    """The GPU app's deploy record, tried three times."""
    import time
    for attempt in range(3):
        try:
            return gpu_app_state.write(state, build, **extra)
        except Exception:                       # noqa: BLE001 - raised on the last try
            if attempt == 2:
                raise
            time.sleep(1.0 + attempt)


class _GpuChild:
    """The ``deploy-gpu`` child, output live, the tail kept for a failure record."""

    def __init__(self, env: str, build: str, allow_dirty: bool, expect_cuda_edit: "str | None" = None):
        import threading
        if os.environ.get(NO_REAL_DEPLOY_ENV):
            raise RuntimeError(f"{NO_REAL_DEPLOY_ENV}={os.environ[NO_REAL_DEPLOY_ENV]!r}: no GPU app "
                               "deploy is started here (a test stubs _GpuChild)")
        from rsi_core.paths import child_pythonpath
        environ = {**os.environ, gpu_app_state.BUILD_ENV: build, "PYTHONUNBUFFERED": "1",
                   "PYTHONPATH": child_pythonpath(("kernelbox", "kerneltools"),
                                                  os.environ.get("PYTHONPATH", ""))}
        cmd = [sys.executable, "-m", "kernelbox.deploy", "deploy-gpu", "--env", env]
        if allow_dirty:
            cmd.append("--allow-dirty")
        if expect_cuda_edit:                # the child's own preflight checks the same bytes
            cmd += ["--expect-cuda-edit", expect_cuda_edit]
        self.tail: list = []
        self.proc = subprocess.Popen(cmd, env=environ, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace")

        def pump():
            for line in self.proc.stdout:
                self.tail.append(line.rstrip("\n"))
                del self.tail[:-40]
                sys.stdout.write(line)
                sys.stdout.flush()
        self._pump = threading.Thread(target=pump, daemon=True, name="gpu-deploy-output")
        self._pump.start()

    def wait(self) -> int:
        rc = self.proc.wait()
        self._pump.join(30)
        return rc

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except Exception:                   # noqa: BLE001
                self.proc.kill()
        self._pump.join(5)


def _deploy_gpu_only(env: str) -> int:
    """Deploy the GPU app only (the parent writes its record and markers)."""
    import time
    t0 = time.time()
    with modal.enable_output():
        print(f"[deploy] GPU app {gpu_app_state.GPU_APP_NAME!r} (deploy {gpu_app_state.deploy_build()}) to "
              f"Modal environment {env}", flush=True)
        modal_shared.gpu_app.deploy(environment_name=env)
    print(f"Deployed app '{gpu_app_state.GPU_APP_NAME}' to Modal environment {env!r} in "
          f"{time.time() - t0:.1f} s.", flush=True)
    return 0


def _deploy_both(env: str, opts, registered: list) -> int:
    """The router here and the GPU app in a child, side by side, with
    the record and stdout markers."""
    import time
    build = gpu_app_state.deploy_build()
    t0 = time.time()
    try:
        _write_gpu_state("importing", build, started_at=t0)
    except Exception as exc:                    # noqa: BLE001 - refused, nothing deployed
        print(f"[deploy] refused: cannot write the GPU app's deploy record (Modal Dict "
              f"{gpu_app_state.STATE_DICT!r}): {type(exc).__name__}: {exc}. Nothing was deployed.",
              file=sys.stderr, flush=True)
        return GPU_STATE_RC
    # A SIGTERM still stops the child and records the failure, so no router waits it out.
    import signal

    def _stopped(signum, frame):
        raise SystemExit(f"stopped by signal {signum}")
    try:
        prev_term = signal.signal(signal.SIGTERM, _stopped)
    except ValueError:                          # not the main thread (a test): no handler
        prev_term = None
    try:
        return _deploy_both_body(env, opts, registered, build, t0)
    finally:
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)


def _deploy_both_body(env: str, opts, registered: list, build: str, t0: float) -> int:
    import time
    child = _GpuChild(env, build, bool(opts.allow_dirty), opts.expect_cuda_edit)
    print(f"[deploy] GPU app {gpu_app_state.GPU_APP_NAME!r} deploying beside (deploy {build}, "
          f"pid {getattr(getattr(child, 'proc', None), 'pid', '?')})", flush=True)
    sweep_on = modal_sandbox.SWEEP_SCHEDULE_ON  # the decorator's value at import
    router_rc = 0
    try:
        with modal.enable_output():
            print(f"[deploy] Modal environment: {env}", flush=True)
            print(f"Registered functions: {registered}", flush=True)
            print(f"[deploy] cubin_cache_sweep schedule: {'daily' if sweep_on else 'off'}"
                  + ("" if os.environ.get("KBOX_SWEEP_SCHEDULE") else " (KBOX_SWEEP_SCHEDULE=auto)")
                  + ("" if sweep_on else "; the cubin cache is then never evicted"), flush=True)
            try:
                modal_sandbox.app.deploy(environment_name=env)
            except modal.exception.InvalidError as exc:
                if not _SCHEDULE_QUOTA.search(str(exc)):
                    raise
                print(f"[deploy] Modal refused the deploy: {exc}\n"
                      "[deploy] a Modal workspace holds at most 5 scheduled functions across ALL "
                      "its apps and environments, and cubin_cache_sweep is the one that needs a "
                      "slot. Re-run with KBOX_SWEEP_SCHEDULE=off (the sweep is deployed "
                      "unscheduled; the cubin cache is then never evicted), or free a slot "
                      "(`modal app list`; stop an app you do not use). Nothing was deployed.",
                      file=sys.stderr, flush=True)
                router_rc = SWEEP_QUOTA_RC
    except BaseException as exc:
        child.stop()
        _gpu_failed(build, t0, f"the router's app did not deploy ({type(exc).__name__}: {exc})")
        raise
    if router_rc:
        child.stop()
        _gpu_failed(build, t0, "the router's app did not deploy (scheduled-function quota)")
        return router_rc
    print(f"{gpu_app_state.ROUTER_READY} app '{modal_sandbox.APP_NAME}' deployed in "
          f"{time.time() - t0:.1f} s; the GPU app '{gpu_app_state.GPU_APP_NAME}' is still deploying "
          "(GPU runs wait for it)", flush=True)
    print(
        f"Deployed app '{modal_sandbox.APP_NAME}' to Modal environment "
        f"{env!r} with {len(registered)} functions.",
        flush=True,
    )
    try:
        grc = child.wait()
    except BaseException as exc:                # stopped while the GPU app deploys
        child.stop()
        _gpu_failed(build, t0, f"the deploy was stopped ({type(exc).__name__}: {exc})")
        raise
    if grc != 0:
        why = f"its deploy exited {grc}: " + " | ".join(
            ln.strip() for ln in child.tail[-6:] if ln.strip())[:600]
        _gpu_failed(build, t0, why)
        print(f"{gpu_app_state.GPU_FAILED} app '{gpu_app_state.GPU_APP_NAME}' after {time.time() - t0:.1f} s "
              f"({why}); GPU runs are refused until KernelBox is deployed again",
              file=sys.stderr, flush=True)
        return GPU_DEPLOY_RC
    try:
        _write_gpu_state("ready", build, started_at=t0, ready_at=time.time())
    except Exception as exc:                    # noqa: BLE001
        print(f"{gpu_app_state.GPU_FAILED} app '{gpu_app_state.GPU_APP_NAME}' deployed, but its record "
              f"could not be marked ready ({type(exc).__name__}: {exc}): GPU runs wait until the "
              "limit, then refuse; deploy KernelBox again", file=sys.stderr, flush=True)
        return GPU_DEPLOY_RC
    print(f"{gpu_app_state.GPU_READY} app '{gpu_app_state.GPU_APP_NAME}' deployed in "
          f"{time.time() - t0:.1f} s", flush=True)
    return 0


def _gpu_failed(build: str, t0: float, why: str) -> None:
    try:
        _write_gpu_state("failed", build, started_at=t0, error=why)
    except Exception as exc:                    # noqa: BLE001 - said; the router then waits, bounded
        print(f"[deploy] could not record the GPU app's failure ({type(exc).__name__}: {exc})",
              file=sys.stderr, flush=True)


def verify_image_sources():
    """Check all locally staged sources, tools and scheduler data without creating an app."""
    for command in ("deploy", "deploy-gpu"):
        _, options = _parse([command, "--env", "source-build"])
        if options is None or isinstance(options, int):
            return 2
    return (_preflight_registry([n for names, _ in _registry_names() for n in names])
            or _preflight_apps() or _preflight_checkout() or _preflight_modal_bins("source-build"))


def main(argv=None) -> int:
    global _DEPLOY_PART
    argv = sys.argv[1:] if argv is None else argv
    cmd, opts = _parse(argv)
    if isinstance(opts, int):
        return opts
    if opts is not None and cmd in ("deploy", "deploy-gpu"):
        # First: no check below may reach Modal in an implicit environment.
        env = _target_environment(opts)
        if env is None:
            return ENV_RC
        from rsi_core import deploy_guard
        from kernelbox._run_bench_spec import PHASED_DEV_CAPS_ENV, phased_dev_caps
        if env == deploy_guard.PRODUCTION and phased_dev_caps():
            # The lift is for dev measurements only.
            print(f"[deploy] refused: {PHASED_DEV_CAPS_ENV} is on, and it lifts phased "
                  f"timing's bounds on a dev deploy only, never on --env "
                  f"{deploy_guard.PRODUCTION}: unset it. Nothing was deployed.",
                  file=sys.stderr, flush=True)
            return ENV_RC
        # A deploy shell that still asks for the removed ephemeral mode refuses before any build,
        # so a deploy never ships a router that refuses to start.
        from rsi_core import serve_mode
        why = serve_mode.retired_mode_refusal()
        if why:
            print(f"[deploy] refused: {why}. Nothing was deployed.", file=sys.stderr, flush=True)
            return ENV_RC
    elif opts is not None and opts.env is not None and _target_environment(opts) is None:
        return ENV_RC                   # endpoint reads the environment it is given

    if cmd == "deploy-gpu":
        # Internal: the child deploy.
        _DEPLOY_PART = "gpu"
        if os.environ.get(NO_REAL_DEPLOY_ENV) or not gpu_app_state.router_build():
            print(f"[deploy] deploy-gpu is the child of `deploy` (it needs {gpu_app_state.BUILD_ENV} "
                  f"from it{' and no ' + NO_REAL_DEPLOY_ENV if os.environ.get(NO_REAL_DEPLOY_ENV) else ''}"
                  "): run `python -m kernelbox.deploy deploy`. Nothing was deployed.",
                  file=sys.stderr, flush=True)
            return 2

    if cmd in ("deploy", "endpoint", "deploy-gpu"):
        rc = _preflight_modal_auth()
        if rc:
            return rc

    if cmd == "endpoint":
        # Profile labels are not hostnames.
        try:
            url = modal.Function.from_name(
                modal_sandbox.APP_NAME, "mcp_server").get_web_url()
            if not url:
                raise ValueError("mcp_server has no web endpoint")
        except Exception as exc:
            print(f"[endpoint] Cannot resolve the deployed kernelbox/mcp_server "
                  f"web URL ({type(exc).__name__}). Check the selected "
                  "MODAL_PROFILE/MODAL_ENVIRONMENT and `modal app list`; "
                  "deploy kernelbox if it is absent. Nothing was deployed or "
                  "written.", file=sys.stderr)
            return 3
        print(url.rstrip("/") + "/mcp")
        return 0

    if cmd in ("deploy", "deploy-gpu"):
        registered = list(registered_functions())
        # Every name: an alias must not hide the expected one.
        rc = _preflight_registry([n for names, _ in _registry_names() for n in names])
        if rc:
            return rc
        rc = _preflight_apps()
        if rc:
            return rc
        # A test stub need not take the flag.
        rc = _preflight_checkout(allow_dirty=True) if opts.allow_dirty else _preflight_checkout()
        if rc:
            return rc
        if opts.allow_dirty:
            from rsi_core import deploy_guard
            from kernelbox import checkout_guard
            root = checkout_guard.layout_root(checkout_guard.package_dir())
            _record_deploy({"allow_dirty": root and deploy_guard.tracked_changes(root)})
        if cmd == "deploy":             # the GPU child deploys no router
            rc = _preflight_router_address(env)
            if rc:
                return rc
        rc = _preflight_modal_bins(env, opts.expect_cuda_edit)
        if rc:
            return rc
        _check_sync_calls()
        if cmd == "deploy-gpu":
            return _deploy_gpu_only(env)
        return _deploy_both(env, opts, registered)
    print(f"[deploy] unknown command: {cmd}. Valid: deploy, endpoint (deploy-gpu: internal)",
          file=sys.stderr, flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
