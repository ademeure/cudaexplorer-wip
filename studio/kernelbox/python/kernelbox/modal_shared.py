"""Torch-free Modal app, configuration and checked image-source selection."""
from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys
from pathlib import Path

import modal

from kernelbox.release_package import (  # noqa: F401  (the one owner of the package presets)
    FAST_PROFILING_UNAVAILABLE, NO_HARNESS_REFUSAL, PACKAGES, package, package_has_harness)


APP_NAME = "kernelbox"

# Placement is automatic unless pinned at deploy; GPU and MCP pins are independent, and the legacy
# worker setting stays a fallback.
_ALLOWED_MODAL_REGIONS = frozenset({
    "us", "us-east", "us-west", "us-west-2",
    "eu", "eu-west", "eu-central",
    "ap", "ap-south", "ap-southeast",
})


def _region_from_env(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("", "auto"):
        return None
    if value not in _ALLOWED_MODAL_REGIONS:
        raise ValueError(
            f"env var {name}={raw!r} is not in the allowed region whitelist "
            "(use auto for automatic placement)")
    return value


DEFAULT_REGION = _region_from_env("KBOX_MODAL_REGION")
GPU_REGION = _region_from_env("KBOX_MODAL_GPU_REGION", DEFAULT_REGION)
MCP_REGION = _region_from_env("KBOX_MCP_REGION")

app = modal.App(APP_NAME)
# Deployed beside `app`, so the router and CPU compilers are up while the GPU image imports.
from kernelbox.gpu_app_state import GPU_APP_NAME  # noqa: E402
gpu_app = modal.App(GPU_APP_NAME)


# The router's address: its label, how Modal serves it now, and the check its one supported deploy
# makes. A hosted install's first run draws a suffix (studio/cloud/bootstrap.py) and deploys with
# KBOX_ROUTER_LABEL_SUFFIX set (settings.router_label_suffix), so the address ends in
# kernelbox-mcp-server-<suffix> and the app-named one answers 404; unset (every other deploy), Modal's own label
# as before. Modal reads the label at the deploy only: the container's import never reads one
# (settings.DEPLOY_ONLY), so no value in a Secret can move the address or stop the router. The router deploys
# only through python -m kernelbox.deploy deploy, which checks the live address before it deploys
# (_preflight_router_address); a `modal deploy` that would replace it refuses at this import, before the other
# checks and with no lookup (_refuse_a_router_deploy).
ROUTER_LABEL = "kernelbox-mcp-server"
ROUTER_FUNCTION = "mcp_server"
TOKENS_SECRET = "kbox-mcp-tokens"
#: the installer's copy of the router's suffix in TOKENS_SECRET, which no container reads
LABEL_SUFFIX_COPY = "KG_INSTALL_KBOX_LABEL_SUFFIX"
#: the page install's record of its last deploy (page_install/install_cell.py LINK_DICT, DEPLOYED_KEY), whose
#: deploy_env names a page-only router (KBOX_PAGE_ONLY=1), which never has a suffix, and has no TOKENS_SECRET or
#: one another deploy left without the copy (held_router_suffix)
PAGE_RECORD_DICT = "kbox-page-link"
PAGE_RECORD_KEY = "deployed"
#: the kernelbox modules that define an App of their own, which a `modal deploy` of them publishes instead of
#: the router's (remote_cuda's kernelgod-cudatools)
OWN_APP_MODULES = ("kernelbox.remote_cuda.app",)
_ROUTER_FIX = ("set KBOX_ROUTER_LABEL_SUFFIX to the suffix it was deployed with (a hosted install keeps it in "
               "its record and in the kbox-mcp-tokens Secret as KG_INSTALL_KBOX_LABEL_SUFFIX), or unset it for a "
               "router that answers at Modal's own label")
#: the recovery step for a stopped router whose suffix nothing records
_ROUTER_RECOVERY = (f"add {LABEL_SUFFIX_COPY} to the Secret {TOKENS_SECRET} on Modal's Secrets page, set to the "
                    "suffix in KernelBox's MCP URL (none for one that ends in kernelbox-mcp-server), then deploy "
                    "again")


def router_label() -> "str | None":
    """The label ``mcp_server`` is deployed under: None (Modal's default) without a suffix and always in a
    container, else ``kernelbox-mcp-server-<suffix>``. At a deploy, a suffix that is not 10 lowercase hex
    digits refuses (rsi_core.deploy_guard.is_label_suffix)."""
    if not modal.is_local():
        return None
    from kernelbox.mcp import settings as _settings
    raw = _settings.env_value("router_label_suffix")
    if raw is None:
        return None
    from rsi_core import deploy_guard
    if not deploy_guard.is_label_suffix(raw):
        raise SystemExit(f"[mcp] KBOX_ROUTER_LABEL_SUFFIX={raw!r} is invalid: 10 lowercase hex digits, or unset")
    return f"{ROUTER_LABEL}-{raw}"


def live_router_url(env: str) -> "str | None":
    """The router's address as Modal serves it in ``env`` now: None when no router is deployed there, "" when
    Modal names no address."""
    try:
        return modal.Function.from_name(APP_NAME, ROUTER_FUNCTION, environment_name=env).get_web_url() or ""
    except modal.exception.NotFoundError:
        return None


def router_app_states(env: str) -> set:
    """The states Modal's app list of ``env`` shows for this app: none for an app never deployed (or dropped
    from the list long after a stop), {"stopped"} for a stopped one, and others, such as "deployed", for a
    running one. An entry `modal run` or `modal serve` made while it runs is no deployment, so it counts as
    none (rsi_core.deploy_guard.EPHEMERAL_APP_STATES)."""
    from modal._utils.async_utils import synchronizer
    from modal.client import _Client
    from modal_proto import api_pb2
    from rsi_core import deploy_guard
    names = {v: k[len("APP_STATE_"):].lower() for k, v in vars(api_pb2).items()
             if k.startswith("APP_STATE_") and isinstance(v, int)}

    async def go() -> set:
        client = await _Client.from_env()
        resp = await client.stub.AppList(api_pb2.AppListRequest(environment_name=env))
        found = {names.get(a.state, str(a.state)) for a in resp.apps if a.description == APP_NAME}
        return found - deploy_guard.EPHEMERAL_APP_STATES

    return synchronizer.create_blocking(go)()


def read_router_copy(env: str) -> tuple:
    """``(whether env has TOKENS_SECRET, the installer's copy it holds or None)``. Read in the container of an
    ephemeral app, because Modal hands a Secret's values to its containers alone; only that key leaves it.
    The reader is registered by a call, not a decorator: kernelbox's registry scan
    (tests/test_modal_registry_guard.py) takes every decorator in this module for the deployed app's."""
    try:
        modal.Secret.from_name(TOKENS_SECRET, environment_name=env).hydrate()
    except modal.exception.NotFoundError:
        return False, None
    reader = modal.App("kernelbox-read-suffix")
    image = modal.Image.debian_slim(python_version=f"{sys.version_info.major}.{sys.version_info.minor}")

    def read_key(key: str):
        import os as _os
        return _os.environ.get(key)

    read_copy = reader.function(image=image, secrets=[modal.Secret.from_name(TOKENS_SECRET, environment_name=env)],
                                serialized=True)(read_key)
    with reader.run(environment_name=env):
        return True, read_copy.remote(LABEL_SUFFIX_COPY)


def page_only_record(env: str) -> bool:
    """Whether the page install's own record in ``env`` says its last deploy was a page-only router that
    succeeded (page_install/install_cell.py deploys one with KBOX_PAGE_ONLY=1 and never a suffix, and records
    ``ok`` true only for a deploy that ended well with both apps there). The record of an attempt that failed
    says nothing, and neither does one that leaves either app out."""
    try:
        rec = modal.Dict.from_name(PAGE_RECORD_DICT, environment_name=env).get(PAGE_RECORD_KEY)
    except modal.exception.NotFoundError:
        return False
    if not isinstance(rec, dict) or rec.get("ok") is not True:
        return False
    apps = rec.get("apps")
    if not (isinstance(apps, dict) and all(apps.get(name) for name in (APP_NAME, GPU_APP_NAME))):
        return False
    try:
        return rec["settings"]["deploy_env"]["KBOX_PAGE_ONLY"] == "1"
    except (KeyError, TypeError):
        return False


def held_router_suffix(env: str) -> "str | None":
    """The suffix of a router Modal shows stopped, as its own records hold it: the installer's copy in
    TOKENS_SECRET ("" where it says none), else "" for a page-only router by the page install's record, which
    has no such Secret or one another deploy left without the copy. None where nothing says, a Secret without
    the copy included: a Secret made by another deploy holds no copy whatever the router's address was, so its
    lack proves nothing."""
    from rsi_core import deploy_guard
    exists, value = read_router_copy(env)
    if not exists or value is None:
        return "" if page_only_record(env) else None
    if value == "none":
        return ""
    if not deploy_guard.is_label_suffix(value):
        raise deploy_guard.Refused(f"the Secret {TOKENS_SECRET}'s {LABEL_SUFFIX_COPY} is {value!r}, which is "
                                   "neither 10 lowercase hex digits nor none")
    return value


def _modal_package():
    """The modal package with modal.environments loaded, for rsi_core.deploy_guard.modal_web_source."""
    import modal.environments  # noqa: F401
    return modal


def _router_host_refusal(env: str, host: str, label: str, source) -> "str | None":
    """Why deploying mcp_server under ``label`` would move the live router at ``host``, or None: the host's
    first label compared exactly with the one ``label`` gives (rsi_core.deploy_guard.host_keeps_label, Modal's
    shortened form included, with ``source`` for a host too long to read it from). The region is not compared:
    no record keeps the router's, and the region a host names need not be the deploy's pin (docs/modal/STUDIO.md,
    "Web addresses")."""
    from rsi_core import deploy_guard
    if not host:
        return f"Modal names no address for the live router in {env}, so this deploy cannot tell whether it would move it"
    try:
        kept = deploy_guard.host_keeps_label(host, label, source)
    except deploy_guard.Refused as exc:
        return f"the live router's address in {env} cannot be checked against the label {label!r} ({exc})"
    if not kept:
        return (f"the live router's address in {env} is not the one the label {label!r} gives, so this deploy would "
                f"move it (KBOX_ROUTER_LABEL_SUFFIX is not the suffix it was deployed with): {_ROUTER_FIX}")
    return None


def router_address_refusal(env: str, url, states, held, label: "str | None" = None) -> "str | None":
    """Why deploying mcp_server under ``label`` (the label it was registered with, else router_label(), else
    Modal's own) would move the live router at ``url`` (live_router_url's), or None when it keeps it or no
    router is deployed yet (_router_host_refusal). With no address, ``states()`` (router_app_states's) decides:
    none is a first deploy; a stopped router names no address, so the deploy must name the suffix ``held()``
    reads from its records (held_router_suffix; rsi_core.deploy_guard.stopped_refusal), and one nothing records
    refuses with the recovery step; any other state is a router Modal lists but names no function for, which is
    unknown and refuses. ``states()`` and ``held()`` may raise, which the caller says."""
    from urllib.parse import urlsplit
    from rsi_core import deploy_guard
    label = label if label is not None else (router_label() or ROUTER_LABEL)
    if url is None:
        found = states()
        if not found:
            return None
        if found != {"stopped"}:
            return (f"Modal lists KernelBox in {env} as {', '.join(sorted(found))}, but finds no router in it, so "
                    "this deploy cannot tell which address it would keep: run it again, or deploy into a new "
                    "environment")
        kept = held()
        return deploy_guard.stopped_refusal(f"KernelBox's router in {env}", label[len(ROUTER_LABEL) + 1:], kept,
                                            _ROUTER_RECOVERY if kept is None else _ROUTER_FIX)
    return _router_host_refusal(env, urlsplit(url).hostname or "", label,
                                lambda: deploy_guard.modal_web_source(_modal_package(), env))


def _publishes_the_router(ref: str) -> bool:
    """Whether the `modal deploy` app reference ``ref``, given no --name, publishes the router's App: a kernelbox
    module (``-m kernelbox...``, or its file) taken whole or by ``::app``, unless it defines an App of its own
    (OWN_APP_MODULES). A module that imports this one for its images, such as the studio's app.py, publishes
    its own App. A kernelbox module imported by a shorter name from the import path is not recognised."""
    module, _, obj = ref.partition("::")
    if obj not in ("", "app"):
        return False
    if not (module == "kernelbox" or module.startswith("kernelbox.")):
        package = os.path.dirname(os.path.realpath(__file__))
        path = os.path.realpath(module)
        if not path.startswith(package + os.sep):
            return False
        module = os.path.splitext(os.path.relpath(path, os.path.dirname(package)))[0].replace(os.sep, ".")
        module = module[:-len(".__init__")] if module.endswith(".__init__") else module
    return module not in OWN_APP_MODULES


def _refuse_a_router_deploy() -> None:
    """Under a `modal deploy`, raw or run inside a Modal container, refuse at once, before the other checks of
    this import and with no lookup, one whose deployment name is the router's: --name kernelbox given to any
    module that imports this one, or a kernelbox module that publishes `app` with no --name
    (_publishes_the_router). The router deploys only through python -m kernelbox.deploy deploy, which runs no
    `modal deploy` (rsi_core.deploy_guard.unsupported_deploy). A command line the guard cannot read refuses
    here too, naming that command. Any other app's deploy, remote_cuda's and the studio's included, goes on to
    its own checks."""
    if not modal.is_local():
        return
    from rsi_core import deploy_guard
    try:
        ref = deploy_guard.modal_deploy_ref()         # Refused for a command line the guard cannot read
        why = deploy_guard.unsupported_deploy(router=ref is not None and _publishes_the_router(ref))
    except deploy_guard.Refused as exc:
        why = (f"refused this `modal deploy`, so nothing was deployed: {exc}; write each option apart, and deploy "
               f"KernelBox's router only by `{deploy_guard.ROUTER_COMMAND}`")
    if why:
        raise SystemExit(f"[deploy] {why}.")


_refuse_a_router_deploy()

if os.environ.get("MODAL_IS_REMOTE") != "1":
    # Raw Modal deploys need an explicit environment and a clean checkout, checked after the router's refusal
    # above, so a deploy under the router's name gets that refusal alone.
    from rsi_core import deploy_guard as _deploy_guard
    from kernelbox import checkout_guard as _checkout_guard
    _deploy_guard.refuse_raw_modal_deploy(
        "a kernelbox module (deploy kernelbox with python -m kernelbox.deploy deploy --env <env>)",
        root=_checkout_guard.layout_root(_checkout_guard.package_dir()))
    # Phased timing's dev caps lift its bounds for dev measurements only. kernelbox.deploy
    # refuses them on production, and so must a raw `modal deploy -e main`, because both image
    # env builders copy the variable from this shell.
    if _deploy_guard.raw_modal_deploy() == _deploy_guard.PRODUCTION:
        from kernelbox._run_bench_spec import PHASED_DEV_CAPS_ENV, phased_dev_caps
        if phased_dev_caps():
            raise SystemExit(
                f"[deploy] refused `modal deploy` of a kernelbox module: {PHASED_DEV_CAPS_ENV} "
                f"is on, and it lifts phased timing's bounds on a dev deploy only, never on "
                f"-e {_deploy_guard.PRODUCTION}: unset it. Nothing was deployed.")

# One Volume serves MCP artifacts/blobs and GPU file inputs.
TASK_STORE_VOLUME = modal.Volume.from_name(
    "kbox-task-store", create_if_missing=True)
TASK_STORE_MOUNT = "/var/kbox-task-store"

MODAL_GPU_ACCOUNT_CONCURRENCY_CAP = 10
MODAL_CPU_ACCOUNT_CONCURRENCY_CAP = 64


def env_int(name: str, default: int,
            min_val: int | None = None,
            max_val: int | None = None,
            clamp_max: bool = False) -> int:
    """Read a bounded integer env var at Modal decorator import time."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"env var {name}={raw!r} is not a valid int") from exc
    if min_val is not None and value < min_val:
        raise ValueError(
            f"env var {name}={value} below minimum {min_val}")
    if max_val is not None and value > max_val:
        if clamp_max:
            return max_val
        raise ValueError(
            f"env var {name}={value} above maximum {max_val}")
    return value


def env_float(name: str, default: float, *,
              min_val: float | None = None,
              max_val: float | None = None) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"env var {name}={raw!r} is not a valid float") from exc
    if not math.isfinite(value):
        raise ValueError(
            f"env var {name}={raw!r} coerced to non-finite "
            f"({value}); use a finite positive number")
    if min_val is not None and value < min_val:
        raise ValueError(
            f"env var {name}={value} below minimum {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(
            f"env var {name}={value} above maximum {max_val}")
    return value


def env_int_lenient(name: str, default: str) -> int:
    """Container-boot knob: a malformed value falls back instead of crashing startup."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


from kerneltools.knobs import env_bool  # noqa: F401,E402 — re-export; the def lives in the modal-free knobs so local-server paths never import this module for a bool


DEFAULT_MAX_CONTAINERS = env_int(
    "KBOX_MODAL_MAX_CONTAINERS", 8, min_val=1,
    max_val=MODAL_CPU_ACCOUNT_CONCURRENCY_CAP, clamp_max=True)
CPU_MAX_CONTAINERS = env_int(
    "KBOX_MODAL_CPU_MAX_CONTAINERS", DEFAULT_MAX_CONTAINERS,
    min_val=1, max_val=MODAL_CPU_ACCOUNT_CONCURRENCY_CAP, clamp_max=True)
#: How many Modal GPUs of one type KernelBox runs at once: each GPU class's max_containers, and the
#: router queue's per-type limit (mcp/gpu_queue, per_type). 1 by default, so a B200 and an H100 may run
#: side by side but never two B200s, which saves billed GPU time. Change it with
#: KBOX_MODAL_GPU_MAX_CONTAINERS in ops/mcp/kernelbox.deploy.env.
GPU_MAX_CONTAINERS_DEFAULT = 1


def gpu_max_containers() -> int:
    return env_int("KBOX_MODAL_GPU_MAX_CONTAINERS", GPU_MAX_CONTAINERS_DEFAULT,
                   min_val=1, max_val=MODAL_GPU_ACCOUNT_CONCURRENCY_CAP, clamp_max=True)


GPU_MAX_CONTAINERS = gpu_max_containers()


def _kernelbox_root():
    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        return str(here.parents[2])
    if len(here.parents) > 1:
        return str(here.parents[1])
    return str(here.parent)


def _source_root():
    here = Path(__file__).resolve()
    remote_source = Path("/opt/kbox-src")
    if (remote_source / "kernelbox" / "python" / "kernelbox").is_dir():
        return str(remote_source)
    if len(here.parents) > 3:
        repo_root = here.parents[3]
    else:
        repo_root = None
    if (repo_root is not None and
            (repo_root / "kernelbox" / "python" / "kernelbox").is_dir()):
        return str(repo_root)
    return _kernelbox_root()


_REMOTE_SOURCE_ROOT = "/opt/kbox-src"


def _remote_kernelbox_root():
    local_source = Path(_source_root())
    if (local_source / "kernelbox" / "python" / "kernelbox").is_dir():
        return f"{_REMOTE_SOURCE_ROOT}/kernelbox"
    return _REMOTE_SOURCE_ROOT


def _local_kernelbox_root():
    local_source = Path(_source_root())
    embedded = local_source / "kernelbox"
    if (embedded / "python" / "kernelbox").is_dir():
        return str(embedded)
    return _kernelbox_root()


def _remote_kernelbox_python_root():
    return f"{_remote_kernelbox_root()}/python"


def _remote_kerneltools_python_root():
    return f"{_REMOTE_SOURCE_ROOT}/kerneltools/python"


def _image_pythonpath():
    # KernelBox lives under kernelbox/python and the kerneltools library under
    # kerneltools/python; sibling packages such as torch_graph at the repo root.
    # kerneltools/python must come before the root: the root holds the unit
    # directory kerneltools/, which would otherwise import as an empty
    # namespace package.
    return (f"{_remote_kernelbox_python_root()}:{_remote_kerneltools_python_root()}:"
            f"{_REMOTE_SOURCE_ROOT}")


_SECRET_SUFFIXES = (".env", ".pem", ".key")


_IGNORED_PARTS = frozenset({
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    # Exclude generated capture/profiling data and nested worktrees from upload contexts.
    ".claude",
    "outputs",
    ".artifacts",
    ".torch_graph_cache",
})


def _repo_parts(path: Path) -> tuple:
    """Paths relative to their checkout, even when it sits under an ignored name."""
    if not path.is_absolute():
        return path.parts
    for root in _checkout_roots():
        try:
            return path.relative_to(root).parts
        except ValueError:
            continue
    return path.parts


def _checkout_roots() -> tuple:
    if not _CHECKOUT_ROOTS:
        root = Path(_source_root())
        _CHECKOUT_ROOTS.extend(dict.fromkeys((root.absolute(), root.resolve())))
    return tuple(_CHECKOUT_ROOTS)


_CHECKOUT_ROOTS: list = []


def _ignore_common_source(path: Path) -> bool:
    rel = _repo_parts(Path(path))
    if set(rel) & _IGNORED_PARTS:
        return True
    # a kept-aside venv (``.venv.pre-<date>``, ``.venv-old``) is a venv too
    if any(part.startswith(".venv") for part in rel):
        return True
    if any(part.endswith(".egg-info") for part in rel):
        return True
    # Transient volume-artifact pulls at the repo root: a pull mid-snapshot aborts a build.
    if any(part.startswith(".modal_") for part in rel):
        return True
    # Never ship tokens, env files, keys or certificates beside caller-executed GPU code.
    if path.name == ".kbox_mcp_token" or path.name.lower().endswith(_SECRET_SUFFIXES):
        return True
    return path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo"}


def _ignore_repo_overlay(path: Path) -> bool:
    return _repo_overlay_ignore()(path)


def _git_env() -> dict:
    """Without ``GIT_*``: an inherited GIT_DIR or GIT_INDEX_FILE answers for another checkout."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _git(root, *args) -> bytes:
    try:
        return subprocess.run(["git", "-C", str(root), *args], env=_git_env(),
                              capture_output=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError) as e:
        detail = (getattr(e, "stderr", b"") or b"").decode(errors="replace").strip()
        raise RuntimeError(
            f"the Modal images ship only files git tracks, and `git {' '.join(args)}` "
            f"failed in {root} ({e}: {detail}); deploy from a git checkout") from e


def _index_files(out: bytes) -> frozenset:
    """HEAD file/link names: no submodules, staged extras, intent-to-add or conflict stages."""
    keep = set()
    for entry in out.decode("utf-8", "surrogateescape").split("\0"):
        meta, _, path = entry.partition("\t")
        if path and meta.split(" ", 1)[0] in ("100644", "100755", "120000"):
            keep.add(path)
    return frozenset(keep)


_TRACKED: dict = {}
_TOPS: dict = {}
_TRACKED_DIRS: dict = {}


# studio/cloud/build_installer.py's marker: its root holds a ``git archive`` of one commit.
_INSTALLER_MARKER = "INSTALLER.json"
_INSTALLER_LAYOUT = ("studio", "kernelbox", "python", "kernelbox")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def _installer_top(root):
    """An installer archive needs a regular marker file and the KernelBox layout. Any ancestor
    .git wins: a planted marker cannot vouch for untracked checkout files."""
    if _git_above(root):
        return None
    start = Path(os.path.realpath(root))
    for parent in (start, *start.parents):
        marker = parent / _INSTALLER_MARKER
        if not marker.is_file() or marker.is_symlink():
            continue
        if not parent.joinpath(*_INSTALLER_LAYOUT).is_dir():
            return None
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(data, dict) and any(
                isinstance(data.get(key), str) and _HEX40.fullmatch(data[key])
                for key in ("commit", "release_commit")):
            return str(parent)
        return None
    return None


def _installer_files(top) -> frozenset:
    """Archive names, directory symlinks as files; never follow those links."""
    keep = set()
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        rel = os.path.relpath(dirpath, top)
        for name in filenames:
            keep.add(name if rel == "." else f"{rel}/{name}")
        for name in list(dirnames):
            if os.path.islink(os.path.join(dirpath, name)):
                dirnames.remove(name)
                keep.add(name if rel == "." else f"{rel}/{name}")
    return frozenset(keep)


def _git_above(root) -> bool:
    """An installer cache stops vouching once the tree becomes a checkout."""
    start = Path(os.path.realpath(root))
    return any(os.path.lexists(parent / ".git") for parent in (start, *start.parents))


_INSTALLER_SETS: set = set()


def _tracked_files(root) -> tuple:
    """Real checkout top and HEAD names; refuse unidentified trees and git failures."""
    root = os.path.realpath(root)
    top = _TOPS.get(root)
    if top is not None and top in _INSTALLER_SETS and _git_above(root):
        # An installer tree that has grown a .git: its cached walk no longer vouches.
        for r in [r for r, t in _TOPS.items() if t == top]:
            _TOPS.pop(r, None)         # every source root mapped to that installer top
        _TRACKED.pop(top, None)
        _INSTALLER_SETS.discard(top)
        top = None
    if top is None:
        inst = _installer_top(root)
        if inst is not None:
            _TOPS[root] = inst
            _INSTALLER_SETS.add(inst)
            _TRACKED.setdefault(inst, _installer_files(inst))
        else:
            _TOPS[root] = os.path.realpath(_git(root, "rev-parse", "--show-toplevel")
                                           .decode("utf-8", "surrogateescape").strip())
        top = _TOPS[root]
    if top not in _TRACKED:
        _TRACKED[top] = _index_files(_git(top, "ls-tree", "-r", "-z", "--full-tree", "HEAD"))
    return top, _TRACKED[top]


_TRACKED_IGNORES: dict = {}


def _tracked_ignore(local_dir, base=None):
    """Ignore excluded, untracked, unsafe-target and secret names under local_dir; both the name
    and its resolved target must be HEAD files of the same checkout."""
    base = _ignore_common_source if base is None else base
    root = os.path.realpath(local_dir)
    if (root, base) in _TRACKED_IGNORES:
        return _TRACKED_IGNORES[root, base]
    repo: list = []
    real = _realpath_memo()

    def tracked(p: str) -> bool:
        top, files = repo[0]
        return p.startswith(top + os.sep) and p[len(top) + 1:] in files

    def ignore(path: Path) -> bool:
        if base(path):
            return True
        if not repo:
            repo.append(_tracked_files(root))
        full = os.path.normpath(str(path) if path.is_absolute()
                                else os.path.join(root, path))
        target = real(full)
        return not (tracked(full) and tracked(target)
                    and not os.path.basename(target).lower().endswith(_SECRET_SUFFIXES))
    _TRACKED_IGNORES[root, base] = ignore
    return ignore


def _repo_overlay_ignore():
    """Ship tracked source outside KernelBox (it has its own layer), resolving Modal-relative
    paths against the source root, never the caller's cwd."""
    source = Path(_source_root()).resolve()
    kbox = str(Path(_local_kernelbox_root()).resolve())
    key = ("overlay", str(source), kbox)
    if key not in _TRACKED_IGNORES:
        real = _realpath_memo()

        def not_kbox(path: Path) -> bool:
            if _ignore_common_source(path):
                return True
            resolved = real(path if path.is_absolute() else source / path)
            return resolved == kbox or resolved.startswith(kbox + os.sep)
        _TRACKED_IGNORES[key] = _tracked_ignore(source, base=not_kbox)
    return _TRACKED_IGNORES[key]


def _realpath_memo():
    """``os.path.realpath`` memoized per directory: one ``lstat`` per file in a walk."""
    dirs = {}

    def real(path) -> str:
        path = os.path.abspath(path)
        parent, name = os.path.split(path)
        if parent not in dirs:
            dirs[parent] = os.path.realpath(parent)
        joined = os.path.join(dirs[parent], name)
        return os.path.realpath(joined) if os.path.islink(joined) else joined
    return real


def _pruned_dir(name: str) -> bool:
    return (name in _IGNORED_PARTS or name.endswith(".egg-info")
            or name.startswith((".modal_", ".venv")))


# Walk results per process: four images ship kernelbox and rsi_core, two the overlay.
_WALKS: dict = {}


class _WalkedPath(type(Path())):
    """A file a walk passed, as its real path then: staging refuses it if it became a link."""


def _local_dir_files(local_dir, remote_dir: str, ignore=None, skip=()) -> list:
    """Modal-native file selection under local_dir: directory links are not followed, file links
    upload their targets, HEAD-tracked files by default."""
    ignore = _tracked_ignore(local_dir) if ignore is None else ignore
    top = Path(local_dir).expanduser().absolute()
    if not top.is_dir():
        raise FileNotFoundError(f"local dir {top} does not exist")
    key = (str(top), remote_dir, ignore, tuple(skip))
    if key in _WALKS:
        return list(_WALKS[key])
    from modal.file_pattern_matcher import _AbstractPatternMatcher
    from modal.mount import _MountDir
    from pathlib import PurePosixPath

    real = _realpath_memo()
    skip = {os.path.realpath(d) for d in skip}
    known = ignore in _TRACKED_IGNORES.values()

    class Selection(_AbstractPatternMatcher):
        def can_prune_directories(self):
            return True

        def __call__(self, rel):
            path = top / rel
            if path.is_dir():
                return ((known and _pruned_dir(path.name))
                        or real(path) in skip)
            return ignore(rel)

    entry = _MountDir(local_dir=top, remote_path=PurePosixPath(remote_dir),
                      ignore=Selection(), recursive=True)
    out = sorted(((_WalkedPath(local), str(remote))
                  for local, remote in entry.get_files_to_upload()), key=lambda pair: pair[1])
    if known:
        _WALKS[key] = tuple(out)
    return out


class StagingError(RuntimeError):
    """A copy layer would not ship exactly the source files it was given."""


def _one_layer(image: modal.Image, *steps, entrypoint=None) -> modal.Image:
    """Run ``steps`` in order as one image layer: a str is a RUN command and a dict sets ENV
    variables. Each layer costs a builder start and a save, about 8 s on the GPU image."""
    lines = [f"ENTRYPOINT {json.dumps(entrypoint)}"] if entrypoint else []
    for step in steps:
        if isinstance(step, dict):
            lines += [f"ENV {key}={shlex.quote(value)}" for key, value in step.items()]
        else:
            lines.append(f"RUN {step}")
    # No COPY line, so no build context: ignore=() also skips Modal's .dockerignore lookup.
    return image.dockerfile_commands(lines, ignore=()) if lines else image


def _add_staged(image: modal.Image, files) -> modal.Image:
    """Copy explicit files as one layer, the later remote path winning. Each entry checks
    its source again when Modal uploads it, so a vanished source or a new link never
    substitutes unchecked bytes."""
    if not modal.is_local():
        return image
    from modal.mount import _Mount, _MountFile
    from modal._utils.async_utils import synchronizer
    from pathlib import PurePosixPath

    class CheckedFile(_MountFile):
        def __init__(self, local, remote):
            super().__init__(Path(os.path.abspath(local)), PurePosixPath(remote))
            self.target = os.path.realpath(self.local_file)
            if isinstance(local, _WalkedPath) and self.target != str(local):
                raise StagingError(f"{local} (for {remote}) changed since it was walked: "
                                   f"it now resolves to {self.target}")
            if (not self.remote_path.is_absolute() or str(self.remote_path) != remote
                    or remote.startswith("//") or remote == "/" or ".." in self.remote_path.parts):
                raise StagingError(f"{remote!r} is not an absolute, normalized file path")

        def get_files_to_upload(self):
            got = os.path.realpath(self.local_file)
            if got != self.target or not os.path.isfile(got):
                raise StagingError(f"{self.local_file} no longer resolves to the file staged "
                                   f"for it ({self.target}): now {got}")
            yield Path(got), self.remote_path

    selected = {}
    for local, remote in (files() if callable(files) else files):
        selected[str(remote)] = CheckedFile(local, str(remote))
    if not selected:
        return image
    entries = list(selected.values())
    for entry in entries:
        if not os.path.isfile(entry.target):
            raise StagingError(f"{entry.local_file} (for {entry.remote_path}): missing or not files")
    mount = synchronizer._translate_out(_Mount._new(entries))
    return image._copy_mount(mount, remote_path="/")


def _repo_overlay_files() -> list:
    source = Path(_source_root()).resolve()
    kbox = Path(_local_kernelbox_root()).resolve()
    if source == kbox:
        return []
    # kernelbox and the kerneltools package ship in their own layers (_kernelbox_python_files);
    # the rest of the kerneltools unit (its guide and tests) ships here like any other unit.
    return _local_dir_files(source, _REMOTE_SOURCE_ROOT, _repo_overlay_ignore(),
                            skip=(kbox, source / "kerneltools" / "python", source / "cloud",
                                  source / "kernelscope/webui", source / "kernelscope/demos",
                                  source / "kernelscope/tests"))


def _alias_pkg_source_dir():
    src = Path(_source_root())
    for cand in (src.parent / "torchgraph" / "torch_graph" / "cuda_ref_kernels",
                 src / "torch_graph" / "cuda_ref_kernels"):
        if cand.is_dir():
            return cand
    return None


def _aten_task_files() -> list:
    """Only the torch_graph.cuda_ref_kernels wire alias; leaving out the heavy torch_graph top
    level makes its remote parent a namespace package."""
    cuda_ref = _alias_pkg_source_dir()
    if cuda_ref is None:
        return []
    return _local_dir_files(cuda_ref, f"{_REMOTE_SOURCE_ROOT}/torch_graph/cuda_ref_kernels")


def _rsi_core_source_dir():
    src = Path(_source_root())
    for cand in (src.parent / "core" / "rsi_core", src / "core" / "rsi_core"):
        if (cand / "__init__.py").is_file():
            return cand
    return None


def _rsi_core_files() -> list:
    core = _rsi_core_source_dir()
    if core is None:
        return []
    return _local_dir_files(core, f"{_REMOTE_SOURCE_ROOT}/rsi_core")


# libidwalk, rsi_core.identity's native tree walk: rsi_core/_idwalk.py loads it from <the folder that holds
# rsi_core>/native/idwalk/target/release and checks its stamp against the sources in src/ beside it
_IDWALK = "native/idwalk"
_IDWALK_LIB = "target/release/libidwalk.so"
_REMOTE_IDWALK = f"{_REMOTE_SOURCE_ROOT}/{_IDWALK}"
# the image-build step that loads it through rsi_core's own loader, which raises (Unusable) for a missing file,
# another ABI or sources that do not match the shipped ones
_IDWALK_CHECK = (f"RSI_IDWALK_LIB={_REMOTE_IDWALK}/{_IDWALK_LIB} python -c "
                 "'from rsi_core import idwalk; idwalk.library()' || "
                 "{ echo 'libidwalk does not load in this image (above), so the image is not built: rebuild it with "
                 "make idwalk-native on a host whose glibc is no newer than the image bases'; exit 1; }")


def _idwalk_crate():
    """core/native/idwalk beside the shipped rsi_core, or None for an rsi_core from before its loader
    (rsi_core/_idwalk.py). An rsi_core with the loader but no crate beside it (a sparse checkout, a
    partial source tree) refuses, because its identity walks would run without their library."""
    core = _rsi_core_source_dir()
    if core is None or not (core / "_idwalk.py").is_file():
        return None
    crate = core.parent / _IDWALK
    if not (crate / "Cargo.toml").is_file():
        raise StagingError(f"{core} has the libidwalk loader (_idwalk.py) but {crate} has no crate to build or "
                           "check it from: build the image from a whole checkout")
    return crate


def _idwalk_files() -> list:
    """The checkout's libidwalk.so and the sources its stamp names, where rsi_core looks for them in the
    image, or [] for an rsi_core from before the loader. Without the library rsi_core's identity walks
    raise at first use (rsi_core.idwalk.Unusable), so a build that is missing, does not load with its
    stamp here (scripts/native_libs.py on this file) or needs a newer glibc than the images' refuses the
    image, by name."""
    crate = _idwalk_crate()
    if crate is None:
        return []
    lib = crate / _IDWALK_LIB
    _check_native_lib(lib, crate.parents[2] / "scripts" / "native_libs.py", "rsi_core, whose identity walk",
                      "idwalk-native")
    return [(p, f"{_REMOTE_IDWALK}/src/{p.name}") for p in sorted((crate / "src").glob("*.rs"))] + [
        (lib, f"{_REMOTE_IDWALK}/{_IDWALK_LIB}")]


# libtracedec, sasstrace's native decoder and guard scan. The repo overlay ships kernelscope/src, which KernelBox's
# CLI bridge (_kscope_cli.inline_sass_cli) puts on a child's PYTHONPATH, so a ktime capture's split_guard reaches
# sasstrace's zero_guard. lineinfo_split/sasstrace/_native.py loads the library from <kernelscope>/native/tracedec/
# target/release and checks its source hash against src/ beside it.
_TRACEDEC = "kernelscope/native/tracedec"
_TRACEDEC_LIB = "target/release/libtracedec.so"
_REMOTE_TRACEDEC = f"{_REMOTE_SOURCE_ROOT}/{_TRACEDEC}"
# the image-build step that loads it through sasstrace's own loader (LibraryError for a missing file, another ABI,
# other sources or other Python twins), from kernelscope/src as the bridge's child imports it, and with no
# SASSTRACE_NATIVE_LIB, so it checks the shipped library where the loader looks by default
_TRACEDEC_CHECK = (f"cd {_REMOTE_SOURCE_ROOT}/kernelscope/src && env -u SASSTRACE_NATIVE_LIB python -c "
                   "'from lineinfo_split.sasstrace import native_library; native_library()' || "
                   "{ echo 'libtracedec does not load in this image (above), so the image is not built: rebuild it "
                   "with make tracedec-native on a host whose glibc is no newer than the image bases'; exit 1; }")


def _tracedec_crate():
    """kernelscope/native/tracedec beside the overlay's kernelscope, or None for a layout without sasstrace's
    loader (lineinfo_split/sasstrace/_native.py). A loader with no crate beside it refuses, as rsi_core's does."""
    kscope = Path(_source_root()) / "kernelscope"
    if not (kscope / "src/lineinfo_split/sasstrace/_native.py").is_file():
        return None
    crate = kscope / "native/tracedec"
    if not (crate / "Cargo.toml").is_file():
        raise StagingError(f"{kscope} has the libtracedec loader (sasstrace/_native.py) but {crate} has no crate "
                           "to build or check it from: build the image from a whole checkout")
    return crate


def _tracedec_files() -> list:
    """The checkout's libtracedec.so and the sources its hash names, where sasstrace looks for them in an image
    with the repo overlay, or [] for a layout without the loader. Without the library sasstrace's decode and guard
    scan raise at first use (LibraryError), so a build that is missing, does not load with its stamp here or needs
    a newer glibc than the images' refuses the image, by name."""
    crate = _tracedec_crate()
    if crate is None:
        return []
    lib = crate / _TRACEDEC_LIB
    _check_native_lib(lib, crate.parents[3] / "scripts" / "native_libs.py",
                      "kernelscope's sasstrace, whose decode and guard scan", "tracedec-native")
    return [(p, f"{_REMOTE_TRACEDEC}/src/{p.name}") for p in sorted((crate / "src").glob("*.rs"))] + [
        (lib, f"{_REMOTE_TRACEDEC}/{_TRACEDEC_LIB}")]


#: the native libraries the KernelBox images ship and check (scripts/native_libs.py names): each one whose loader
#: module an image ships, as studio/kernelbox/tests/test_modal_idwalk.py audits
NATIVE_LIBS = ("libtracedec", "libidwalk", "libregflow", "libsassrw")

#: set in every image that ships rsi_core (_add_kernelbox_python). libcudaparsers_ffi does not ship in the images, so
#: there rsi_core.cudaparsers_native runs the Python originals of the nvdisasm listing and line-table parsers it ports,
#: as the images did before the ports, instead of raising for the missing library. The entry goes when the library
#: ships in the images. The Rust scheduler's library does not ship either, so SASS_SCHED_RS is 0 there, written out
#: because once its default is 1 an unset switch would refuse every call that runs on the missing library. At 0 the
#: MCP image's bake and its edits, which take their scheduler from sass_sched's loader, run the Python scheduler,
#: as they do today (is the row that ships the library there and asks the loader for the Rust one).
IMAGE_ENV = {"CUDAPARSERS_NATIVE": "0", "SASS_SCHED_RS": "0"}


def _check_native_lib(lib: Path, tool: Path, shipped: str, target: str) -> None:
    """Refuse the image, by name, unless ``lib`` is built, loads with its stamp here (``tool``, the checkout's
    scripts/native_libs.py, on this file) and needs no newer glibc than the images'. ``shipped`` names what the
    image ships that needs it; ``target`` is the make target that builds it."""
    from kernelbox import modal_bins
    if not lib.is_file():
        raise StagingError(f"the images ship {shipped} needs {lib}: run make {target}")
    if not tool.is_file():
        raise StagingError(f"{tool} is not there to check {lib} with: build the image from a whole checkout")
    r = subprocess.run([sys.executable, "-B", str(tool), "--only", lib.stem, "--lib-dir", str(lib.parent)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise StagingError(f"{lib} does not load with its stamp: {(r.stdout + r.stderr).strip()[-600:]}")
    why = modal_bins.glibc_problem(lib)
    if why:
        raise StagingError(f"{lib} cannot load in the images: {why}; build it on a host with an older glibc")


def _kerneltools_source_dir():
    """The local kerneltools package directory beside KernelBox (studio/kerneltools/python/
    kerneltools), or None in a layout without it."""
    cand = Path(_source_root()) / "kerneltools" / "python" / "kerneltools"
    return cand if (cand / "__init__.py").is_file() else None


def _kerneltools_files() -> list:
    """The kerneltools library, which KernelBox imports. It ships in every image that ships
    KernelBox, the overlay-free MCP and cpu-nvrtc images included, because the images bypass pip.
    A source tree without it refuses (StagingError), because an image with KernelBox and no
    library fails at its first import inside the container."""
    pkg = _kerneltools_source_dir()
    if pkg is None:
        raise StagingError(
            "the image ships KernelBox but finds no kerneltools library beside it (expected "
            f"{Path(_source_root()) / 'kerneltools' / 'python' / 'kerneltools' / '__init__.py'}): "
            "build the image from a checkout that has studio/kerneltools")
    return _local_dir_files(pkg.parent, _remote_kerneltools_python_root())


def _kernelbox_python_files(include_tools: bool = False,
                            repo_overlay: bool = True, extra=()) -> list:
    """Ordered: optional tools, KernelBox, kerneltools, core, optional repo overlay with
    libtracedec, then extras."""
    local_kbox = Path(_local_kernelbox_root())
    remote_kbox = _remote_kernelbox_root()
    out = []
    if include_tools:
        out += _local_dir_files(local_kbox / "tools", f"{remote_kbox}/tools")
    out += _local_dir_files(local_kbox / "python", f"{remote_kbox}/python")
    out += _kerneltools_files()
    out += _rsi_core_files()
    out += _idwalk_files()
    if repo_overlay:
        out += _repo_overlay_files()
        out += _tracedec_files()
    for files in extra:
        out += files()
    return out


def _add_kernelbox_python(image: modal.Image, *,
                          include_tools: bool = False,
                          repo_overlay: bool = True, extra=(), assembler_label: str | None = None) -> modal.Image:
    """Copy Python once, then check the libraries and byte-compile every shipped source in a
    single image layer. This is the last source layer: an image without bytecode compiles each
    import in every new container (1.85 s vs 0.5 s for ``import kernelbox.modal_mcp_server``)."""
    image = _add_staged(image, lambda: _kernelbox_python_files(
        include_tools, repo_overlay, extra))
    env = {"PYTHONPATH": _image_pythonpath(), **IMAGE_ENV}
    if not modal.is_local():
        return image.env(env)
    checks = []
    if _idwalk_crate() is not None:
        checks.append(_IDWALK_CHECK)
    if repo_overlay and _tracedec_crate() is not None:
        checks.append(_TRACEDEC_CHECK)
    # The assembler overlay supplies libregflow. Its loader imports rsi_core.
    if assembler_label is not None:
        shipped = next((e for e in reversed(_SHIPPED) if e.get("label") == assembler_label), None)
        if shipped and shipped["overlay"]:
            checks.append(_REGFLOW_CHECK)
    return _one_layer(image, env, *checks, _bytecode_compile_command(_REMOTE_SOURCE_ROOT))


def _numscope_files() -> list:
    numscope_dir = Path(_source_root()) / "numscope"
    if not numscope_dir.is_dir():
        return []
    return _local_dir_files(numscope_dir, f"{_REMOTE_SOURCE_ROOT}/numscope")


def _bytecode_compile_command(*dirs: str) -> str:
    """Compile with the image interpreter under -I (its cache tag); failures keep the source
    fallback, and a failed process pool retries serially."""
    script = ("import compileall, os, sys; "
              "w = int(sys.argv[1]); ds = [d for d in sys.argv[2:] if os.path.isdir(d)]; "
              "ok = all([compileall.compile_dir(d, quiet=1, workers=w) for d in ds]); "
              "print('byte-compiled', ds, 'with', sys.executable, "
              "sys.implementation.cache_tag, 'workers', w, "
              "'' if ok else '(files above failed to compile: they compile at run time)')")
    ds = " ".join(shlex.quote(d) for d in dirs)
    return (f'S="{script}"; python -I -c "$S" 0 {ds} || python -I -c "$S" 1 {ds}'
            " || echo 'byte-compile step failed: the containers compile "
            "their Python at run time' >&2")


_REMOTE_SASS_ASM_ROOT = f"{_REMOTE_SOURCE_ROOT}/sass_isa_asm"

# The ISA oracle (nvdisasm) is pinned apart from the compilers (rsi_core.toolkit.ORACLE_VERSION).
# cuda_toolchain owns pins and hashes; verify bytes, not banners.
from kerneltools.cuda_toolchain import (          # noqa: E402
    REPLACED_SONAMES as _CUDA_REPLACED_SONAMES,
    package_version as _cuda_package_version,
    TOOLKIT_VERSION as _CUDA_TOOLKIT_VERSION,
    WHEEL_INDEX as _CUDA_WHEEL_INDEX,
    pin_requirements as _cuda_pin_requirements,
)



def _oracle_env() -> dict:
    """KG_ORACLE_BUILD for an image that installs nvdisasm at the deploying process's ORACLE_VERSION,
    when that process selected one: its containers then name the binary the image holds as the
    oracle of record. A deploy with no selection gives no key, so its images stay as they were."""
    from rsi_core import toolkit
    return {"KG_ORACLE_BUILD": toolkit.ORACLE_SELECTED} if toolkit.ORACLE_SELECTED else {}


_CUDA_WHEEL_TARGET = "/opt/cuda13-wheels"
_CUDA_WHEEL_ROOT = f"{_CUDA_WHEEL_TARGET}/nvidia/cu13"


_NVRTC_CHROOT_DIR = "/opt/kbox-nvrtc-jail"
_NVRTC_CHROOT_USER = "kboxuser"


def _nvrtc_chroot_commands(cuda_home: str) -> tuple[str, ...]:
    """Static RO chroot + unprivileged user setup for jailed NVRTC on containers without Landlock."""
    return (
        f"id -u {_NVRTC_CHROOT_USER} >/dev/null 2>&1 || "
        f"useradd --system --no-create-home --shell /usr/sbin/nologin {_NVRTC_CHROOT_USER}",
        f"install -d -m 0555 -o root -g root {_NVRTC_CHROOT_DIR}-empty {_NVRTC_CHROOT_DIR}{cuda_home}/include",
        f"cp -aL --remove-destination {cuda_home}/include/. {_NVRTC_CHROOT_DIR}{cuda_home}/include/",
        f"chown -R root:root {_NVRTC_CHROOT_DIR} {_NVRTC_CHROOT_DIR}-empty",
        f"chmod -R a-w {_NVRTC_CHROOT_DIR} {_NVRTC_CHROOT_DIR}-empty",
        (
            f"id -u {_NVRTC_CHROOT_USER} >/dev/null 2>&1 "
            f"&& test -d {_NVRTC_CHROOT_DIR}-empty "
            f"&& test -z \"$(ls -A {_NVRTC_CHROOT_DIR}-empty)\" "
            f"&& test -f {_NVRTC_CHROOT_DIR}{cuda_home}/include/cuda_fp16.h "
            f"&& test -r {_NVRTC_CHROOT_DIR}{cuda_home}/include/cuda_fp16.h"
        ),
    )


def _nvrtc_chroot_env() -> dict[str, str]:
    return {
        "KBOX_NVRTC_CHROOT_DIR": _NVRTC_CHROOT_DIR,
        "KBOX_NVRTC_CHROOT_USER": _NVRTC_CHROOT_USER,
    }


def add_cuda_toolkit(image: modal.Image, cuda_home: str = "/usr/local/cuda"
                      ) -> modal.Image:
    """Overlay the pinned toolkit onto a CUDA devel base (wheels lack its libcuda stub).
    --remove-destination: following old soname links would leave new bytes under old names. Only
    wheel-replaced sonames are removed, and cuda.bindings' own NVRTC wheel is pinned after."""
    pkgs = " ".join(_cuda_pin_requirements())
    lib = f"{cuda_home}/lib64"
    sonames = " ".join(_CUDA_REPLACED_SONAMES)
    # Keep exactly the versioned files the wheels shipped, drop other
    # siblings, relink the bare name.
    relink = (
        f'cd {lib}/ && for s in {sonames}; do '
        f'keep=$(cd {_CUDA_WHEEL_ROOT}/lib && ls -1 | grep "^${{s}}\\." || true); '
        'for f in ${s}.*; do [ -e "$f" ] || continue; '
        'case " $keep " in *" $f "*) ;; *) rm -f "$f" ;; esac; done; '
        'first=$(echo "$keep" | head -n1); '
        '[ -n "$first" ] && ln -sfn "$first" "$s"; done'
    )
    return _one_layer(
        image,
            f"pip install --no-cache-dir --target={_CUDA_WHEEL_TARGET} "
            f"--extra-index-url {_CUDA_WHEEL_INDEX} {pkgs}",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/bin/. {cuda_home}/bin/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/include/. {cuda_home}/include/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/nvvm/. {cuda_home}/nvvm/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/lib/. {lib}/",
            f"[ -e {_CUDA_WHEEL_ROOT}/lib/libnvvm.so.4 ] && "
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/lib/libnvvm.so.4 "
            f"{cuda_home}/nvvm/lib64/ || true",
            relink,
            # The wheel's nvcc.profile links from $(TOP)/lib: without this link a plain
            # nvcc build finds no -lcudadevrt.
            f"[ -e {cuda_home}/lib ] || ln -s lib64 {cuda_home}/lib",
            "ldconfig",
            f"rm -rf {_CUDA_WHEEL_TARGET}",
            *_nvrtc_chroot_commands(cuda_home),
        {"CUDA_HOME": cuda_home,
              "NVDISASM": f"{cuda_home}/bin/nvdisasm", **_oracle_env(),
              **_nvrtc_chroot_env()})


# The default GPU and CPU-NVRTC images' base (``KBOX_CUDA_BASE_IMAGE`` overrides).
CUDA_BASE_DEFAULT = "nvidia/cuda:13.3.0-devel-ubuntu24.04"

# Per image, the switches that choose its base, with defaults. A release record carries the values
# it was built with; a pull with other values builds instead.
BASE_SWITCHES = {
    "gpu": (("KBOX_PACKAGE", ""), ("KBOX_GPU_BASE", "slim"), ("KBOX_GPU_TORCH_STUBS", "1"),
            ("KBOX_GPU_TORCH_STUBS_KEEP_TRITON", "0")),
    "cpu-nvrtc": (("KBOX_PACKAGE", ""), ("KBOX_CPU_NVRTC_BASE", "slim")),
    "mcp": (("KBOX_PACKAGE", ""),),
}

BASE_SELECTOR = {"gpu": "KBOX_GPU_BASE", "cpu-nvrtc": "KBOX_CPU_NVRTC_BASE"}


def switch_value(name: str, environ=None) -> str:
    """The effective value of base switch ``name``; the image definitions read switches
    only through this. ``KBOX_PACKAGE`` sets the switches it names; one also set to
    another value raises ValueError."""
    env = os.environ if environ is None else environ
    pkg = package(env)
    explicit = (env.get(name) or "").strip().lower()
    if name == "KBOX_PACKAGE":
        return pkg
    if pkg and name in PACKAGES[pkg]:
        want = PACKAGES[pkg][name]
        if explicit and explicit != want:
            raise ValueError(f"{name}={explicit!r} contradicts KBOX_PACKAGE={pkg} (which sets {want!r}): "
                             f"unset {name}, or choose the other package")
        return want
    default = next(d for sw in BASE_SWITCHES.values() for n, d in sw if n == name)
    return explicit or default


# ``auto``: on in a git checkout, off in an installer tree.
SWEEP_SCHEDULE_CHOICES = ("auto", "on", "off")


def sweep_schedule_on(environ=None, root=None) -> bool:
    """Does ``cubin_cache_sweep`` carry Modal's daily schedule? A workspace allows 5 scheduled
    functions, so ``auto`` is off in an installer tree (a third-party install)."""
    env = os.environ if environ is None else environ
    value = (env.get("KBOX_SWEEP_SCHEDULE") or "").strip().lower() or "auto"
    if value not in SWEEP_SCHEDULE_CHOICES:
        raise ValueError(f"KBOX_SWEEP_SCHEDULE={value!r}: expected one of "
                         f"{', '.join(SWEEP_SCHEDULE_CHOICES)}")
    if value != "auto":
        return value == "on"
    return _installer_top(_local_kernelbox_root() if root is None else root) is None


def image_bases(label: str, environ=None) -> dict:
    """``{"base": <registry ref>, "switches": {NAME: value}}`` of deploy image ``label``."""
    env = os.environ if environ is None else environ
    switches = {n: switch_value(n, env) for n, _ in BASE_SWITCHES[label]}
    if label == "mcp":
        from kernelbox.mcp.modal_image import MCP_BASE_REGISTRY
        base = MCP_BASE_REGISTRY
    elif switches.get(BASE_SELECTOR.get(label, "")) == "slim":
        base = SLIM_BASE_REGISTRY
    else:
        base = (env.get("KBOX_CUDA_BASE_IMAGE") or "").strip() or CUDA_BASE_DEFAULT
    return {"base": base, "switches": switches}


# The MCP image's base; a test pins it to ``mcp.modal.MCP_BASE_REGISTRY``.
SLIM_BASE_REGISTRY = "python:3.12.14-slim-trixie"
_SLIM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


# cudaProfiler.h for the C worker and compute-sanitizer for run_sanitizer.py, at the toolkit pin.
_GPU_EXTRA_PKGS = ("nvidia-cuda-profiler-api", "nvidia-cuda-sanitizer-api")

# Link-time libcuda for a CUDA-free base, in lib64/stubs only: the container runtime
# provides the real libcuda.so.1.
_LIBCUDA_STUB_SH = (
    "set -e; inc={home}/include; d={home}/lib64/stubs; mkdir -p $d; "
    "printf '#include <cuda.h>\\n#include <cudaProfiler.h>\\n' | gcc -E -P -x c -I$inc - | grep -oE '\\bcu[A-Z][A-Za-z0-9_]*[[:space:]]*\\(' "
    "| tr -d '( \\t' | sort -u > /tmp/cu_syms.txt; "
    "test $(wc -l < /tmp/cu_syms.txt) -gt 300; "
    "awk '{{print \"int \" $1 \"(void) {{ return 1; }}\"}}' /tmp/cu_syms.txt > /tmp/libcuda_stub.c; "
    "gcc -shared -fPIC -O0 -Wl,-soname,libcuda.so.1 -o $d/libcuda.so /tmp/libcuda_stub.c; "
    "rm -f /tmp/cu_syms.txt /tmp/libcuda_stub.c; "
    "nm -D --defined-only $d/libcuda.so | grep -q ' T cuInit'")


def _add_cuda_toolkit_slim(image: modal.Image, cuda_home: str = "/usr/local/cuda",
                           gpu: bool = False, trim: bool = False) -> modal.Image:
    """CUDA_HOME from pinned wheels on a CUDA-free base (lib -> lib64 for nvcc.profile). The
    fast package trims in this layer, before bytes enter storage."""
    pkgs = " ".join(_cuda_pin_requirements())
    if gpu:
        pkgs += " " + " ".join(f"{p}=={_cuda_package_version(p)}" for p in _GPU_EXTRA_PKGS)
    lib = f"{cuda_home}/lib64"
    stub = ([_LIBCUDA_STUB_SH.format(home=cuda_home)] if gpu else [])
    return _one_layer(
        image,
            f"mkdir -p {cuda_home}/bin {cuda_home}/include {cuda_home}/nvvm/lib64 {lib}",
            f"pip install --no-cache-dir --target={_CUDA_WHEEL_TARGET} "
            f"--extra-index-url {_CUDA_WHEEL_INDEX} {pkgs}",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/bin/. {cuda_home}/bin/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/include/. {cuda_home}/include/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/nvvm/. {cuda_home}/nvvm/",
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/lib/. {lib}/",
            f"[ -e {_CUDA_WHEEL_ROOT}/lib/libnvvm.so.4 ] && "
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/lib/libnvvm.so.4 "
            f"{cuda_home}/nvvm/lib64/ || true",
            # The sanitizer wheel's bin/compute-sanitizer wraps this directory.
            f"[ ! -d {_CUDA_WHEEL_ROOT}/compute-sanitizer ] || "
            f"cp -a --remove-destination {_CUDA_WHEEL_ROOT}/compute-sanitizer {cuda_home}/",
            # Wheels ship only versioned sonames; -lnvrtc and -lcudart need the bare name.
            *([f"rm -rf {cuda_home}/compute-sanitizer/docs {cuda_home}/compute-sanitizer/include "
               f"{cuda_home}/compute-sanitizer/x86",
               f"rm -f {lib}/libnvvm.so.4 {lib}/libnvJitLink.so* {lib}/libnvrtc*"] if trim else []),
            f"cd {lib} && for s in {' '.join(_CUDA_REPLACED_SONAMES)}; do "
            f'f=$(ls -1 "$s".* 2>/dev/null | head -n1); [ -n "$f" ] && ln -sfn "$f" "$s"; done; true',
            *([f"[ -e {cuda_home}/lib ] || ln -s lib64 {cuda_home}/lib"] if gpu else []),
            f"echo {lib} > /etc/ld.so.conf.d/kbox-cuda.conf",
            "ldconfig",
            *([] if trim else [f"test -e {lib}/libnvrtc.so"]),
            *stub,
            f"test -r {cuda_home}/include/cuda_fp16.h && test -x {cuda_home}/bin/nvdisasm",
            f"{cuda_home}/bin/nvdisasm --version && {cuda_home}/bin/cuobjdump --version",
            f"rm -rf {_CUDA_WHEEL_TARGET}",
            *_nvrtc_chroot_commands(cuda_home),
        {"CUDA_HOME": cuda_home,
              "NVDISASM": f"{cuda_home}/bin/nvdisasm", **_oracle_env(),
              **_nvrtc_chroot_env(),
              "CUOBJDUMP": f"{cuda_home}/bin/cuobjdump",
              "PATH": f"{cuda_home}/bin:{_SLIM_PATH}"})


def _link_nvrtc_from_wheel(image: modal.Image, cuda_home: str = "/usr/local/cuda") -> modal.Image:
    """lib64's NVRTC as links to the wheel's own copies (same bytes):
    the C worker loads it there."""
    lib = f"{cuda_home}/lib64"
    w = "$(python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')/nvidia/cu13/lib"
    return image.run_commands(
        f"W={w}; for f in $(cd $W && ls libnvrtc*); do ln -sfn $W/$f {lib}/$f; done; "
        f"ln -sfn libnvrtc.so.13 {lib}/libnvrtc.so; ldconfig; "
        f"test -e {lib}/libnvrtc.so && ls {lib}/libnvrtc-builtins.so.* > /dev/null")


def _pin_cuda_python_nvrtc(image: modal.Image) -> modal.Image:
    """Pin the nvrtc ``cuda.bindings`` (kernelbox.nvrtc) compiles with.

    It loads the cuda-python wheel's own libnvrtc, never ``$CUDA_HOME/lib64``, so the toolkit
    overlay does not cover it. Measured: cuda-python 13.3.1 pulls nvrtc 13.2, whose cubins
    differ from 13.4's for the same source. Apply after every layer that installs
    cuda-python, or pip overwrites the pin."""
    pin = " ".join(_cuda_pin_requirements(nvrtc_only=True))
    return image.run_commands(
        f"pip install --no-cache-dir --extra-index-url {_CUDA_WHEEL_INDEX} {pin}")


_NVDISASM_ONLY_TARGET = "/opt/cuda13-nvdisasm"
_NVDISASM_ONLY_BIN = f"{_NVDISASM_ONLY_TARGET}/nvidia/cu13/bin/nvdisasm"
_CUOBJDUMP_ONLY_BIN = f"{_NVDISASM_ONLY_TARGET}/nvidia/cu13/bin/cuobjdump"


def _add_nvdisasm(image: modal.Image) -> modal.Image:
    """Pinned nvdisasm and cuobjdump on the torch-free MCP base: analysis and rescheduling
    refuse without the oracle, resize dumps without cuobjdump."""
    return _one_layer(
        image,
            f"pip install --no-cache-dir --target={_NVDISASM_ONLY_TARGET} "
            f"--extra-index-url {_CUDA_WHEEL_INDEX} "
            f"nvidia-cuda-nvdisasm=={_cuda_package_version('nvidia-cuda-nvdisasm')} "
            f"nvidia-cuda-cuobjdump=={_cuda_package_version('nvidia-cuda-cuobjdump')}",
            f"{_CUOBJDUMP_ONLY_BIN} --version",
        {"NVDISASM": _NVDISASM_ONLY_BIN, "CUOBJDUMP": _CUOBJDUMP_ONLY_BIN, **_oracle_env()})

# The minimal assembler/resize import closure; legality rules are mandatory.
_SASS_ASM_TOOLS = ("sass_assemble.py", "sass_assemble_errors.py", "sass_assemble_advice.py",
                   "sass_assemble_text.py", "sass_assemble_reserved.py", "sass_assemble_augment.py",
                   "sass_assemble_sched.py", "schema_decode.py", "float_codec.py",
                   "sass_legality.py", "sass_client.py", "witness_contract.py",
                   "sass_engine_native.py",   # sass_client imports it once SASS_ENGINE_NATIVE is set
                   "roundtrip.py", "roundtrip_text.py",
                   "ctrl_fields.py", "claim_walk.py",
                   "rowcache_io.py", "synthlib.py",
                   "variant_resolve.py", "modifier_order.json",
                   # the .reuse flag rule (kerneltools.sassedit.reuse_cache) names each reuse bit's port with it
                   #: without it an edit of a kernel that holds .reuse flags refuses in the image
                   # (reuse_check_unavailable)
                   "reuse_ports.py",
                   # variant_resolve loads the control-legality law by path from here
                   "migrate/replay/decoder/ctllaw.py")

# The scheduler of record's source, shipped whole (py and json). regflow too: without its motion
# fences sass_sched's fence check refuses every reorder (sass_sched/fast.py row_fences).
_SCHED_TOOL_DIRS = ("tools/stall", "tools/stall/sass_sched", "tools/f2fp", "tools/stall/regflow")
# Contract timing inputs: missing ones make the audit unavailable, never permissive.
_SCHED_TIMING_FILES = ("timing/contract.py", "timing/contract_positions.json",
                       "timing/mine_contract_positions.py", "timing/resolve.py",
                       "timing/cells.py", "timing/law.json", "timing/identical.json")
# Per-arch files the scheduler and the timing law's resolver read beside each schema.
_SCHED_SCHEMA_FILES = ("pipes.json", "rw_synth.json.gz", "rw_annotations.json")
# and in the viewer tree (the arch-less pipe catalog, F2FP indexes)
_SCHED_VIEWER_FILES = ("viewer/pipes.json", "viewer/db/f2fp_index.*.json.gz")
_REMOTE_SCHED_DATA = "/opt/stall_data"
# The deploy preflight refuses without these. regflow's two: row_fences imports them, and
# without them every reorder is refused in the image, not at deploy.
_SCHED_REQUIRED = ("tools/stall/sass_sched/api.py", "tools/stall/sass_rw.py",
                   "tools/stall/verify_barriers.py", "tools/stall/artifact_io.py",
                   "tools/stall/regflow/mobility.py", "tools/stall/regflow/program.py"
                   ) + _SCHED_TIMING_FILES
_SHIPPED_SCHED: list = []


def _sched_tool_files(root: Path) -> list:
    out = []
    for d in _SCHED_TOOL_DIRS:
        for p in sorted((root / d).glob("*")):
            if (p.is_file() and p.suffix in (".py", ".json")
                    and not p.name.startswith("test_")):
                out.append(p)
    out += [root / r for r in _SCHED_TIMING_FILES if (root / r).is_file()]
    return out


def _sched_data_dir() -> Path:
    from rsi_core import paths
    return Path(paths.sched_data_dir()).resolve()


def _bundle_file(d: Path, n: str):
    """``d/n``, else the ``d/n.zst`` a slim install writes, else None."""
    for p in (d / n, d / (n + ".zst")):
        if p.is_file():
            return p
    return None


def _sched_data_files(d: Path) -> list:
    """The ~1.9 GB of the ~196 GB bundle the MCP image ships, bundle-relative: the provenance and every
    artifact a Scheduler reads (sass_sched ArtifactBundle.required_files, the optional ones too) under
    the default names the image reads, each spelled as bundle_pins.json pins it (NAME or NAME.zst)."""
    from kerneltools import sassedit as _se_api
    stall = _se_api.stall_on_path()
    from sass_sched import ArtifactBundle
    arts = ArtifactBundle(data_dir=str(d), overrides=False).required_files(optional=True)
    record = json.loads((Path(stall) / "bundle_pins.json").read_text())
    pins = record["artifacts"]
    listing = d / "SLIM.json"
    if listing.is_file() and json.loads(listing.read_text()).get("layout") == "slices":
        # A slice-only bundle never has a joined pickle or its aliases. Preserve the slim/
        # directory so ArtifactBundle and the image's pin check see exactly the same files.
        arches = bundle_arches(d)
        if not arches or not record.get("slim"):
            raise ValueError("a slice-only bundle needs target architectures and pinned slices")
        parts = []
        for big, family in record["slim"].items():
            for arch in arches:
                if arch not in family["arches"]:
                    raise ValueError(f"no scheduler slice for {big} on {arch}")
                parts.append(f"slim/{big}.{arch}.zst")
        small = [name for name, entry in pins.items()
                 if "same_as" not in entry and name not in record["slim"]]
        return ["SLIM.json", *small, *parts]
    names = [Path(p).name for p in arts if Path(p).parent == d]
    return [
        n + ".zst" if n not in pins and n + ".zst" in pins else n for n in names]


def _sched_data_problems() -> list:
    d = _sched_data_dir()
    try:
        names = _sched_data_files(d)
        from sass_sched import ArtifactBundle
        # by role: an override may name another default file (PRED_FLOORS=pred_floors_joint_*)
        here = ArtifactBundle(data_dir=str(d)).required_files(optional=True)
        image = ArtifactBundle(data_dir=str(d), overrides=False).required_files(optional=True)
        moved = [p for p, q in zip(here, image) if p != q] + here[len(image):]
    except Exception as e:
        return [f"scheduler bundle: sass_sched cannot list its files: {e}"]
    if moved:
        return [f"scheduler bundle: an artifact override selects {', '.join(moved)} here, but the "
                "image reads the bundle's default names: unset it to deploy"]
    probs = [f"scheduler bundle: {d}/{n} is missing (SASS_SCHED_DATA)"
             for n in names if _bundle_file(d, n) is None]
    shipped = _package_arches()
    if shipped is not None and not probs:
        # The fast package ships a slim bundle of its own arches.
        try:
            have = sorted(set(json.loads((d / "SLIM.json").read_text())["arches"]))
        except (OSError, ValueError, KeyError, TypeError):
            have = []
        extra = [a for a in have if a not in shipped]
        if not have or extra:
            probs.append(
                f"scheduler bundle: the fast package ships a slim bundle of {', '.join(shipped)} only, but "
                f"{d}/SLIM.json " + (f"lists {', '.join(have)} (not in the package: {', '.join(extra)})"
                                      if have else "is missing or lists no arch")
                + ". Check the scheduler directory and bundle_pins.json together. See docs/assembler.md.")
    return probs


def bundle_arches(d) -> list | None:
    """The arches bundle ``d`` holds floors for: its ``SLIM.json`` list, None for a full bundle,
    ``[]`` when the list is unreadable."""
    p = Path(d) / "SLIM.json"
    if not p.is_file():
        return None
    try:
        import json
        arches = json.loads(p.read_text())["arches"]
        return sorted({str(a) for a in arches}) if isinstance(arches, list) else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def sched_bundle_arch_problems(d=None, environ=None) -> list:
    """The fast package's MCP image carries a slim bundle of exactly ``release_package.FAST_ARCHES``;
    the full package's every fleet arch. No package: any bundle."""
    from kernelbox import release_package
    pkg = release_package.package(environ)
    if not pkg:
        return []
    d = Path(d) if d is not None else _sched_data_dir()
    have = bundle_arches(d)
    if pkg == "fast":
        want = sorted(release_package.FAST_ARCHES)
        if have is None:
            return [f"scheduler bundle: {d} is a full bundle (no SLIM.json), the fast package ships "
                    f"slices for {', '.join(want)}. See docs/assembler.md."]
    else:
        from rsi_core.arches import ALL_ARCHS
        want = sorted(ALL_ARCHS)
        if have is None:
            return []
    if have != want:
        extra, missing = sorted(set(have) - set(want)), sorted(set(want) - set(have))
        return [f"scheduler bundle: {d}/SLIM.json lists {', '.join(have) or 'nothing'}; the {pkg} "
                f"package ships {', '.join(want)}"
                + (f" (extra: {', '.join(extra)})" if extra else "")
                + (f" (missing: {', '.join(missing)})" if missing else "")]
    return []


def sched_bundle_problems(sass_isa_root) -> list:
    """Every ``_sched_data_files`` file present, equal to sass-isa's pins (bundle_pins.py
    --check), and shipped exactly once."""
    import subprocess
    import sys
    probs = _sched_data_problems() or sched_bundle_arch_problems()
    if probs:
        return probs
    pins = Path(sass_isa_root) / "tools" / "stall" / "bundle_pins.py"
    r = subprocess.run([sys.executable, str(pins), "--check", "--data-dir",
                        str(_sched_data_dir())], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()][-12:]
    if len(_SHIPPED_SCHED) != 1:
        return [f"the scheduler bundle was shipped {len(_SHIPPED_SCHED)} times, "
                "want once (the MCP image)"]
    return []


def _add_sched_data(image: modal.Image) -> modal.Image:
    """Ship the scheduler bundle (``_sched_data_files`` from ``SASS_SCHED_DATA``) and name it; a
    missing file ships nothing (the preflight refuses)."""
    if not modal.is_local() or _sched_data_problems():
        # a container never builds an image (its bundle is in it): no solver import at start
        return image
    d = _sched_data_dir()
    # Two bundle files are zstd frames, read through the zstd program.
    image = image.apt_install("zstd")
    shipped, files = {}, []
    for n in _sched_data_files(d):
        p = _bundle_file(d, n)
        files.append((p, f"{_REMOTE_SCHED_DATA}/{p.relative_to(d).as_posix()}"))
        shipped[n] = p.name
    floors = [n for n in shipped if n.startswith("pred_floors")]
    slim = bool(floors) and all(shipped[n] != n for n in floors)   # every floor slim
    if slim and (d / "SLIM.json").is_file():
        # SLIM.json only for a slim bundle: beside full floors it would refuse arches they carry.
        files.append((d / "SLIM.json", f"{_REMOTE_SCHED_DATA}/SLIM.json"))
    # One ~1.9 GB layer that changes only with the bundle, before the source layers.
    image = _add_staged(image, files)
    # The container re-imports this module at start: no bundle hashing there.
    _SHIPPED_SCHED.append({"dir": str(d)})
    return image.env({"SASS_SCHED_DATA": _REMOTE_SCHED_DATA})


def _stamp_sched_data(image: modal.Image, label: str = "mcp") -> modal.Image:
    """Stamp the bundle's digests at build (bundle_pins.py --check --stamp), so
    containers read them instead of hashing ~1.5 GB each. A bundle that is
    not its pins fails the build."""
    shipped = next((e for e in reversed(_SHIPPED) if e.get("label") == label), None)
    if not modal.is_local() or not _SHIPPED_SCHED or not (shipped and shipped["overlay"]):
        return image
    return image.run_commands(
        f"python {_REMOTE_SASS_ASM_ROOT}/tools/stall/bundle_pins.py --check --stamp "
        f"--data-dir {_REMOTE_SCHED_DATA}")


def _bake_sched_tables(image: modal.Image, label: str = "mcp") -> modal.Image:
    """Bake the default preset's (nvidia_mimicry) fast-load tables and audited rw_synth for every
    shipped arch, keyed by content, code and env. Age sweeping is off so old image mtimes cannot erase
    unread tables."""
    shipped = next((e for e in reversed(_SHIPPED) if e.get("label") == label), None)
    if not modal.is_local() or not _SHIPPED_SCHED or not (shipped and shipped["overlay"]):
        return image
    return _one_layer(
        image, {"SASS_SCHED_FASTLOAD_KEEP_DAYS": "0"},
        'd=$(mktemp -d) && XDG_CACHE_HOME="$d" python -B '
        f"{_REMOTE_SASS_ASM_ROOT}/tools/stall/bake_fastload.py --data-dir {_REMOTE_SCHED_DATA} --jobs 4 --fleet"
        ' && keep="${XDG_CACHE_HOME:-$HOME/.cache}/cudaexplorer/sassrw"'
        ' && mkdir -p "$keep" && mv "$d"/cudaexplorer/sassrw/*.srw "$keep/"'
        '; rc=$?; rm -rf "$d"; exit $rc')


# Outside every tree the identity hashes.
_REMOTE_IDENTITY_BAKED = f"{_REMOTE_SOURCE_ROOT}/identity.baked.json"


def identity_bake_command(out: str) -> str:
    """The step that bakes the verifier identity's file digests and env scans into an image
    (``python -m kernelbox.sassedit.identity_bake OUT``), then checks a fresh process reproduces
    the same identity. Without it each container hashed ~400-500 MB (~3-4 s of its first verdict).

    Loud, not fatal: an unbaked image computes the identity at run time. The failure line starts
    ``identity_bake: FAILED`` (ops/mcp/MODAL_DEPLOY.md greps it)."""
    return ('d=$(mktemp -d) && XDG_CACHE_HOME="$d" python -B -m kernelbox.sassedit.identity_bake '
            f'{out}; rc=$?; rm -rf "$d"; [ $rc -eq 0 ] || echo "identity_bake: FAILED (rc $rc; '
            "paid at run time instead: each container's first verdict hashes the trees, ~3-4 s)\"; "
            'exit 0')


def _bake_identity(image: modal.Image, label: str = "mcp") -> modal.Image:
    """Bake into ``_REMOTE_IDENTITY_BAKED`` (named by ``KBOX_IDENTITY_BAKED``) after the
    bytecode (``_add_kernelbox_python``): a later layer touching an identity file only makes entries miss."""
    shipped = next((e for e in reversed(_SHIPPED) if e.get("label") == label), None)
    if not modal.is_local() or not _SHIPPED_SCHED or not (shipped and shipped["overlay"]):
        return image
    return _one_layer(image, identity_bake_command(_REMOTE_IDENTITY_BAKED),
                      {"KBOX_IDENTITY_BAKED": _REMOTE_IDENTITY_BAKED, "KBOX_IDENTITY_WATCH": "sealed"})


# Matches the assembler client and CUDA_EDIT resolver; never a PATH fallback.
_REMOTE_SASS_BIN_REL = "regen-rs/target/fast/sass"
_REMOTE_CUDA_EDIT = f"{_REMOTE_SOURCE_ROOT}/cudaparsers/target/release/cuda-edit"


def _modal_bins() -> dict:
    """``{name: local Path}`` of the shipped native tools, each its manifest's bytes with glibc needs
    the images meet (kernelbox.release_bins.load); ``{}`` when missing (the deploy preflight refuses)."""
    from kernelbox import modal_bins, release_bins
    try:
        return release_bins.load()[0]
    except modal_bins.ModalBinsError:
        return {}


def _cudaparsers_licence() -> "Path | None":
    """cudaparsers/LICENSE, the Apache 2.0 text that ships beside cuda-edit, which is built from cudaparsers; None
    where no cudaparsers checkout is found (a container's re-import, which stages nothing)."""
    from rsi_core import paths
    try:
        p = Path(paths.unit_root("cudaparsers")) / "LICENSE"
    except paths.Unresolved:                # no checkout, so nothing to stage
        return None
    return p.resolve() if p.is_file() else None


def _manifest_sha256(name: str) -> "str | None":
    """The sha256 the fetched manifest records for ``name``, or None (an image that checks for None fails
    its build, and the deploy preflight refuses first)."""
    from kernelbox import modal_bins, release_bins
    try:
        return release_bins.manifest_shas()[name]
    except modal_bins.ModalBinsError:
        return None


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Import-time provenance, compared by the deploy preflight.
_SHIPPED: list = []


def _glibc_start_check(paths, shas=None) -> tuple:
    """Image-build commands proving the shipped binaries are the manifest's bytes
    (``shas``) and start on this image: its glibc is at least
    ``modal_bins.IMAGE_GLIBC`` and each runs ``--help``."""
    from kernelbox import modal_bins
    need = ".".join(map(str, modal_bins.IMAGE_GLIBC))
    have = "$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)"
    return (*(f"echo '{sha}  {p}' | sha256sum -c -" for p, sha in (shas or {}).items()),
            f"getconf GNU_LIBC_VERSION && "
            f"test \"$(printf '%s\\n' {need} \"{have}\" | sort -V | head -n1)\" = {need} "
            f"|| {{ echo 'image glibc is older than {need}' >&2; exit 1; }}",
            *(f"{p} --help >/dev/null" for p in paths))


def _package_arches():
    from kernelbox import release_package
    return release_package.shipped_arches()


# libregflow, regflow's native passes: the overlay's tools/stall/regflow/regflow_native.py loads it from <the
# overlay root>/native/regflow/target/release and checks it against the crate's sources beside it (src/lib.rs, and
# the hash of Cargo.toml, Cargo.lock, build.rs and every src/**/*.rs)
_REGFLOW = "native/regflow"
_REGFLOW_LIB = "target/release/libregflow.so"
# the image-build step that loads it through regflow's own loader, which refuses a missing file, another ABI, another
# lib.rs or another port stamp
_REGFLOW_CHECK = (f"cd {_REMOTE_SASS_ASM_ROOT}/tools/stall && env -u REGFLOW_NATIVE_LIB python -c "
                  "'import sys; sys.path[1:1] = [\"..\"]; from regflow import regflow_native; "
                  "lib, why = regflow_native.library(); "
                  "sys.exit(0 if lib is not None else why)' || "
                  "{ echo 'libregflow does not load in this image (above), so the image is not built: rebuild it with "
                  "make regflow-native on a host whose glibc is no newer than the image bases'; exit 1; }")


def _regflow_files(root: Path) -> list:
    """The sass-isa checkout ``root``'s libregflow.so and the crate sources it is checked against (every file
    regflow_native's source hash reads), as (local, path under the overlay root), where regflow_native.CRATE finds
    them in the image. The overlay ships tools/stall/regflow, whose passes raise at first use without the library
    (regflow_native.Unusable), so a build that is missing, does not load with its stamp here or needs a newer
    glibc than the images' refuses the image, by name."""
    crate = root / _REGFLOW
    lib = crate / _REGFLOW_LIB
    _check_native_lib(lib, root.parent / "scripts" / "native_libs.py", "tools/stall/regflow, whose passes",
                      "regflow-native")
    sources = [crate / name for name in ("Cargo.toml", "Cargo.lock", "build.rs") if (crate / name).is_file()]
    sources += sorted((crate / "src").rglob("*.rs"))
    return [(p.resolve(), f"{_REGFLOW}/{p.relative_to(crate).as_posix()}") for p in sources] + [
        (lib.resolve(), f"{_REGFLOW}/{_REGFLOW_LIB}")]


def _router_register_files(root: Path) -> list:
    """Ship the verified library and exactly the source files its loader hashes."""
    crate = root / "native/sassrw"
    lib = crate / "target/release/libsassrw.so"
    _check_native_lib(lib, root.parent / "scripts/native_libs.py", "the router, whose register reader",
                      "sassrw-native")
    sources = sorted(p for p in (crate / "src").rglob("*.rs")
                     if not any(part.startswith(".") for part in p.relative_to(crate).parts))
    files = [lib, *sources]
    return [(p.resolve(), f"{_REMOTE_SASS_ASM_ROOT}/{p.relative_to(root).as_posix()}") for p in files]


def _sass_assembler_overlay_spec(bins=None):
    """(sass-isa root, [(local, remote-relative)]) of the minimal assembler overlay, or None
    without the sibling checkout or the built ``sass`` binary. Callers fail soft: the image
    keeps reorder-only ``reschedule``. Only the listed tools, schema companions and the binary
    ship, never the checkout: the cross-repo edge stays env vars and data files."""
    from kerneltools import sassedit as _se_api
    d = _se_api.assembler_dir()
    if not d:
        return None
    sass_bin = (_modal_bins() if bins is None else bins).get("sass")
    if sass_bin is None:
        return None
    root = Path(d)
    files = []
    for name in _SASS_ASM_TOOLS:
        p = root / "tools" / name
        if not p.is_file():
            return None
        files.append((p.resolve(), f"tools/{name}"))
    n_tools = len(files)
    shipped = _package_arches()
    for schema in sorted(root.glob("schemas/*/schema.json")):
        arch = schema.parent.name
        if shipped is not None and arch not in shipped:
            continue
        if not schema.is_file() or schema.stat().st_size == 0:
            continue
        # Legality, reserved defaults and coverage ride beside the schema; control vocabulary at
        # the assembler's lookup path.
        companions = (schema, *(schema.with_name(name) for name in (
            "silicon_legality.json", "reserved_overrides.json", "coverage_absent.json")),
            root / "control_vocab" / f"{arch}.json")
        files.extend((p.resolve(), str(p.relative_to(root)))
                     for p in companions if p.is_file())
    if len(files) == n_tools:
        return None
    # Resize needs the scheduler of record even with a pinned schema.
    files.extend((p.resolve(), str(p.relative_to(root))) for p in sorted(_sched_tool_files(root)))
    files.extend((p.resolve(), str(p.relative_to(root)))
                 for arch_dir in sorted(root.glob("schemas/*/"))
                 if shipped is None or arch_dir.name in shipped
                 for name in _SCHED_SCHEMA_FILES
                 if (p := arch_dir / name).is_file())
    for rel in _SCHED_VIEWER_FILES:
        for p in sorted(root.glob(rel)):
            files.append((p.resolve(), str(p.relative_to(root))))
    # The root schema.json marks a sass-isa root for rsi_core.paths.unit_root.
    top = root / "schema.json"
    if top.is_file():
        files.append((top.resolve(), "schema.json"))
    _require_tracked(root, files)
    # The built artifacts: libregflow, which the scheduler's tools/stall/regflow loads, and sass from its pinned path.
    files.extend(_regflow_files(root))
    files.append((Path(sass_bin).resolve(), _REMOTE_SASS_BIN_REL))
    return str(root), files


def _require_tracked(root: Path, files) -> None:
    """Refuse glob matches unless the name and resolved target are HEAD-tracked in one checkout
    and not secret; every intermediate link must be tracked too."""
    top, tracked = _tracked_files(root)
    base = os.path.realpath(root)
    dirs = _TRACKED_DIRS.get(top)
    if dirs is None:
        dirs = _TRACKED_DIRS[top] = {t.rsplit("/", i)[0] for t in tracked
                                     for i in range(1, t.count("/") + 1)}

    def ok(p: str) -> bool:
        return p.startswith(top + os.sep) and p[len(top) + 1:] in tracked

    def named(p: str) -> bool:
        """Follow tracked links one component at a time, checking each target; hops are bounded."""
        if not p.startswith(top + os.sep):
            return False
        parts = p[len(top) + 1:].split(os.sep)
        cur, i, hops = "", 0, 0
        while i < len(parts):
            comp = parts[i]
            if comp in ("", "."):
                i += 1
                continue
            if comp == "..":
                if not cur:
                    return False
                cur = cur.rpartition("/")[0]
                i += 1
                continue
            cur = f"{cur}/{comp}" if cur else comp
            last = i == len(parts) - 1
            if cur in tracked and os.path.islink(os.path.join(top, cur)):
                hops += 1
                if hops > 16:
                    return False
                target = os.readlink(os.path.join(top, cur))
                if os.path.isabs(target):
                    new = os.path.normpath(target)
                    if new != top and not new.startswith(top + os.sep):
                        return False
                    rest = new[len(top) + 1:].split(os.sep) if new != top else []
                    parts = rest + parts[i + 1:]
                    cur = ""
                else:
                    parts = target.split("/") + parts[i + 1:]
                    cur = cur.rpartition("/")[0]
                i = 0
                continue
            if last:
                return cur in tracked
            if cur not in dirs:
                return False
            i += 1
        return bool(cur) and cur in tracked

    bad = []
    for _local, rel in files:
        name = os.path.join(base, rel)
        target = os.path.realpath(name)
        if not (named(name) and ok(target)
                and not os.path.basename(target).lower().endswith(_SECRET_SUFFIXES)):
            bad.append(name if name == target else f"{name} -> {target}")
    if bad:
        raise StagingError(f"the SASS assembler overlay matched {len(bad)} file(s) the "
                           f"HEAD commit does not track (commit or remove them): "
                           + ", ".join(bad[:10]))


def _overlay_problems(spec) -> list:
    """What the deploy preflight requires of the overlay spec, one line per missing or
    stale file: the root schema.json; per declared arch its schema,
    coverage_absent.json and control-word table; sidecars current with their schema;
    and the MANIFEST-pinned files. Without these an image refuses barrier rows, asks
    for an absent oracle, or ships wrong bytes."""
    if spec is None:
        return ["the overlay does not resolve: the sass-isa sibling, a tool file of "
                f"{', '.join(_SASS_ASM_TOOLS)}, every schema, or the sass binary is missing"]
    root, files = Path(spec[0]), spec[1]
    by_rel = {rel: Path(local) for local, rel in files}
    problems = []
    if "schema.json" not in by_rel:
        problems.append("the root schema.json is missing (the workflow's sass-isa resolver needs it)")
    try:
        arches = list(json.loads((root / "schemas" / "MANIFEST.json").read_text())["arches"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return problems + [f"cannot read the fleet from schemas/MANIFEST.json: {exc}"]
    if not arches:
        problems.append("schemas/MANIFEST.json declares no arch")
    shipped = _package_arches()
    if shipped is not None:
        for a in shipped:
            if a not in arches:
                problems.append(f"{a}: the fast package ships it, but schemas/MANIFEST.json does not declare it")
        # A fast deploy ships exactly its arches.
        from kernelbox import release_package as _pk
        from kerneltools.gpu_arch import fleet_arch
        for rel in by_rel:
            parts = rel.split("/")
            hit = next((x for x in parts if fleet_arch(x.removesuffix(".json")) and
                        fleet_arch(x.removesuffix(".json")) not in shipped), None)
            if hit is not None and (rel.startswith("schemas/") or "control_vocab/" in rel):
                problems.append(f"{rel}: {_pk.arch_refusal(fleet_arch(hit.removesuffix('.json')))}"
                                " (its files must not ship)")
        arches = [a for a in arches if a in shipped]
    # Every resize runs the scheduler's all-pinned audit (v375 shipped without it and refused all).
    for rel in _SCHED_REQUIRED:
        if rel not in by_rel:
            problems.append(f"the scheduler of record's {rel} is missing")
    for arch in arches:
        schema = by_rel.get(f"schemas/{arch}/schema.json")
        if schema is None:
            problems.append(f"{arch}: schemas/{arch}/schema.json is missing")
            continue
        for name in _SCHED_SCHEMA_FILES:
            if f"schemas/{arch}/{name}" not in by_rel:
                problems.append(f"{arch}: schemas/{arch}/{name} (the scheduler reads it) is missing")
        want = None
        tables = (("coverage sidecar", f"schemas/{arch}/coverage_absent.json"),
                  ("control-word table", next((r for r in by_rel if r.endswith(
                      f"control_vocab/{arch}.json")), None)))
        for what, rel in tables:
            if rel is None or rel not in by_rel:
                problems.append(f"{arch}: the {what} "
                                f"({rel or f'control_vocab/{arch}.json'}) is missing")
                continue
            try:
                got = json.loads(by_rel[rel].read_text()).get("_meta", {}).get("schema_sha256")
            except (OSError, ValueError, AttributeError) as exc:
                problems.append(f"{arch}: cannot read {rel}: {exc}")
                continue
            if want is None:
                want = hashlib.sha256(schema.read_bytes()).hexdigest()
            if got != want:
                problems.append(f"{arch}: {rel} was built from schema {str(got)[:12]}, the "
                                f"overlay ships {want[:12]}: stale, regenerate it")
        problems += _pinned_overlay_problems(root, arch, by_rel)
    return problems


# Shipped byte for byte when the arch's MANIFEST pins them.
_PINNED_OVERLAY_FILES = ("reserved_overrides.json",)
# and checked where pinned (the timing law reads rw_annotations.json by path)
_PINNED_IF_LISTED = ("rw_annotations.json",)


def _pinned_overlay_problems(root: Path, arch: str, by_rel: dict) -> list:
    """Each ``_PINNED_OVERLAY_FILES`` name the arch MANIFEST lists ships with its sha256."""
    try:
        pinned = json.loads((root / "schemas" / arch / "MANIFEST.json").read_text())["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{arch}: cannot read schemas/{arch}/MANIFEST.json: {exc}"]
    problems = []
    for name in _PINNED_OVERLAY_FILES + _PINNED_IF_LISTED:
        row = pinned.get(name) if isinstance(pinned, dict) else None
        rel = f"schemas/{arch}/{name}"
        if not isinstance(row, dict):
            if rel in by_rel and name in _PINNED_OVERLAY_FILES:
                # The assembler applies it wherever it sits: an unpinned one is unchecked bytes.
                problems.append(f"{arch}: {rel} ships but its MANIFEST does not pin it")
            continue
        if rel not in by_rel:
            problems.append(f"{arch}: {rel} is pinned by its MANIFEST but not shipped")
            continue
        got = hashlib.sha256(by_rel[rel].read_bytes()).hexdigest()
        if got != row.get("sha256"):
            problems.append(f"{arch}: {rel} is sha256 {got[:12]}, its MANIFEST pins "
                            f"{str(row.get('sha256'))[:12]}")
    return problems


# The deploy preflight requires one complete ``_SHIPPED`` entry for each.
SASS_TOOL_IMAGES = ("mcp", "gpu", "cpu-nvrtc")

# run_harness's full GPU image under ``KBOX_GPU_TORCH_STUBS=1``; it always builds.
GPU_FULL_LABEL = "gpu-full"


def sass_tool_images(environ=None) -> tuple:
    """:data:`SASS_TOOL_IMAGES`, plus the full GPU image when torch
    stubs and the harness are on."""
    stubs = switch_value("KBOX_GPU_TORCH_STUBS", environ) != "0"
    return SASS_TOOL_IMAGES + ((GPU_FULL_LABEL,) if stubs and package_has_harness(environ) else ())


def _add_sass_assembler(image: modal.Image, label: str = "unlabeled") -> modal.Image:
    """One checked COPY layer for the overlay and native sass/cuda-edit (fail soft; the
    preflight refuses incomplete tool images), with the shipped binaries started at build."""
    # Modal reimports the image definitions on every worker. Only the deploy
    # needs the local manifest, assembler sources and shipping record.
    if not modal.is_local():
        return image
    from kernelbox import modal_bins
    bins = _modal_bins()
    started, shas, shipped = [], {}, {}
    _SHIPPED.append({"label": label, "bins": shipped, "overlay": None})
    spec = _sass_assembler_overlay_spec(bins)
    cuda_edit = bins.get("cuda-edit")
    staged, links = [], []
    if spec is not None:
        _root, files = spec
        if label == "mcp":
            staged.extend(_router_register_files(Path(_root)))
        _SHIPPED[-1]["overlay"] = sorted((str(local), rel) for local, rel in files)
        first = {}
        for local, rel in files:
            if local in first:
                # The same file twice: a link, not a second copy.
                links.append((first[local], rel))
                continue
            first[local] = rel
            staged.append((local, f"{_REMOTE_SASS_ASM_ROOT}/{rel}"))
    if cuda_edit is not None:
        staged.append((Path(cuda_edit).resolve(), _REMOTE_CUDA_EDIT))
        licence = _cudaparsers_licence()
        if licence is not None:
            staged.append((licence, f"{_REMOTE_CUDA_EDIT}.LICENSE"))
    image = _add_staged(image, staged)
    env = {}
    if spec is not None:
        # Every image that assembles ships nvdisasm, so the read-back check stays on (rsi_core.nvdisasm).
        env.update({
            "KBOX_SASS_ASSEMBLER_DIR": _REMOTE_SASS_ASM_ROOT,
            "SASS_SERVE_BIN": f"{_REMOTE_SASS_ASM_ROOT}/{_REMOTE_SASS_BIN_REL}"})
        started.append(f"{_REMOTE_SASS_ASM_ROOT}/{_REMOTE_SASS_BIN_REL}")
        shas[started[-1]] = modal_bins.PIN["sass"]["sha256"]
        shipped["sass"] = (str(Path(bins["sass"]).resolve()), _file_sha256(bins["sass"]))
    if cuda_edit is not None:
        env["CUDA_EDIT"] = _REMOTE_CUDA_EDIT
        started.append(_REMOTE_CUDA_EDIT)
        shipped["cuda-edit"] = (str(Path(cuda_edit).resolve()), _file_sha256(cuda_edit))
        # the image build checks the copied file against its manifest's sha256, and the preflight
        # checks that the file held those bytes here too
        shas[_REMOTE_CUDA_EDIT] = _manifest_sha256("cuda-edit")
    if started:
        setup = [f"ln -sfn {posixpath.relpath(target, posixpath.dirname(rel) or '.')} "
                 f"{_REMOTE_SASS_ASM_ROOT}/{rel}" for target, rel in links]
        image = _one_layer(image, env, *setup, *_glibc_start_check(started, shas))
    return image


# where every GPU container starts: the compat driver choice (tools/cuda_compat_entrypoint.py)
_REMOTE_COMPAT_ENTRYPOINT = "/opt/kbox-cuda-compat.py"


# Nsight Compute for CUDA 13.5 (redistrib_13.5.0.json), from NVIDIA's archive.
NCU_VERSION = "2026.4.0.10"
NCU_ARCHIVE_URL = ("https://developer.download.nvidia.com/compute/cuda/redist/nsight_compute/linux-x86_64/"
                   f"nsight_compute-linux-x86_64-{NCU_VERSION}-archive.tar.xz")
NCU_ARCHIVE_SHA256 = "927ad81784fc73ff266f6b910995369637a795aad4e3e9312941239b37c9caa7"
# Where NVIDIA's packages put it; KernelBox's worker gives this tree to a confined ncu (_worker_spawn).
NCU_ROOT = f"/opt/nvidia/nsight-compute/{NCU_VERSION}"
# Only the command-line profiler: the launcher, the x86_64 target that collects and imports reports, and
# the sections and rules. The GUI host, the Tegra and 32-bit targets, the docs and the samples stay out
# (1.4 GB of the archive's 1.57 GB).
NCU_KEEP = ("ncu", "LICENSE", "sections", "target/linux-desktop-glibc_2_11_3-x64")


def _add_nsight_compute(image: modal.Image, cuda_home: str = "/usr/local/cuda") -> modal.Image:
    """Nsight Compute's command-line profiler, checked against the archive's sha256, as
    ``$CUDA_HOME/bin/ncu``. A workspace without GPU performance counters still runs, times and
    traces kernels; only a profile needs them."""
    return image.run_commands(_ncu_fetch_command(), f"ln -sfn {NCU_ROOT}/ncu {cuda_home}/bin/ncu",
                              f"{cuda_home}/bin/ncu --version")


def _ncu_fetch_command(url: str = NCU_ARCHIVE_URL) -> str:
    """Download NVIDIA's archive, refuse it unless its sha256 is the pin, and unpack NCU_KEEP. xz on
    every core unpacks it in about 3 s, Python's lzma in about 25 s, with the same bytes."""
    top = f"nsight_compute-linux-x86_64-{NCU_VERSION}-archive/"
    archive = "/tmp/nsight-compute.tar.xz"
    fetch = ("python -c \"import hashlib,urllib.request; "
             f"urllib.request.urlretrieve('{url}','{archive}'); "
             f"assert hashlib.file_digest(open('{archive}','rb'),'sha256').hexdigest()=='{NCU_ARCHIVE_SHA256}',"
             "'Nsight Compute sha256'\"")
    fast = (f"xz -T0 -dc {archive} | tar -x -C {NCU_ROOT} --strip-components=1 "
            + " ".join(top + k for k in NCU_KEEP))
    slow = ("python -c \"import tarfile; "
            f"top='{top}'; keep={NCU_KEEP!r}; t=tarfile.open('{archive}'); "
            "m=[x for x in t for r in [x.name[len(top):]] if x.name.startswith(top) "
            "and any(r==k or r.startswith(k+'/') for k in keep)]; "
            "[setattr(x,'name',x.name[len(top):]) for x in m]; "
            "[setattr(x,'linkname',x.linkname[len(top):]) for x in m if x.islnk()]; "
            f"t.extractall('{NCU_ROOT}',members=m,filter='tar')\"")
    return (f"{fetch} && mkdir -p {NCU_ROOT} && "
            f"if command -v xz >/dev/null; then {fast}; else {slow}; fi && rm -f {archive}")


# NVIDIA's CUDA 13.5 compatibility package, the user driver _add_cuda_compat installs.
CUDA_COMPAT_DEB_URL = ("https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
                       "cuda-compat-13-5_620.70.06-1ubuntu1_amd64.deb")
CUDA_COMPAT_DEB_SHA256 = "4e6414304230ca8a4050fd166742dc741f82b64d8df4e1778f3addad0c35576a"


def _add_cuda_compat(image: modal.Image) -> modal.Image:
    """The CUDA 13.5 user driver beside the host's, and the MPS bypass. Placement on a locality
    domain (kernelbox.locality) needs the 13.4 driver API or newer in every process that makes or
    imports a localized handle, and the compatibility package brings it to the Modal fleet's older
    kernel drivers. The 13.5 one (620.70.06) also fills the locality table that PTX 9.5's
    %locality_domain_id reads, over Modal's 610 kernel driver, where 13.4's (615.71.10) left it
    all zero (t10.md at tag archive-tier1-20261129); the entrypoint, staged with the KernelBox sources (_add_kernelbox_gpu_runtime), picks
    it per container. The bypass keeps every process out of a host MPS server, which would change
    SM allocation and fault isolation."""
    return _one_layer(
        image, {"CUDA_MPS_PIPE_DIRECTORY": "/tmp/no-mps-bypass"},
        "python -c \"import urllib.request,hashlib,pathlib; p=pathlib.Path('/tmp/cuda-compat.deb'); "
        f"urllib.request.urlretrieve('{CUDA_COMPAT_DEB_URL}',p); "
        f"assert hashlib.sha256(p.read_bytes()).hexdigest()=='{CUDA_COMPAT_DEB_SHA256}'\"",
        'dpkg-deb -x /tmp/cuda-compat.deb /',
    )


def _add_kernelbox_gpu_runtime(image: modal.Image, label: str = "gpu", *,
                               early_check: bool = False) -> modal.Image:
    local_kbox = Path(_local_kernelbox_root())
    remote_kbox = _remote_kernelbox_root()
    # Stable layers precede the often-changing source layers.
    image = _add_cuda_compat(image)
    # `make tools` also builds the seed mix's C loop, which lives with kerneltools (its Makefile and
    # src/seedmix.c); it lands beside the kerneltools package, where seed_mix loads it
    local_kt, remote_kt = local_kbox.parent / "kerneltools", f"{_REMOTE_SOURCE_ROOT}/kerneltools"
    # The extension probe is standalone. Copy it to its usual location so a
    # change invalidates the check without adding a layer or another file.
    probe = "python/kernelbox/_harness_ext_check.py"
    # the compat entrypoint rides this layer: each COPY layer costs a cold start, and
    # test_modal_staged_layers holds the deploy images to four
    image = _add_staged(image, lambda: (
        [(local_kbox / "tools/cuda_compat_entrypoint.py", _REMOTE_COMPAT_ENTRYPOINT)]
        + [(local_kbox / "Makefile", f"{remote_kbox}/Makefile")]
        + _local_dir_files(local_kbox / "src", f"{remote_kbox}/src")
        + _local_dir_files(local_kbox / "tools", f"{remote_kbox}/tools")
        + [(local_kt / "Makefile", f"{remote_kt}/Makefile")]
        + _local_dir_files(local_kt / "src", f"{remote_kt}/src")
        + ([(local_kbox / probe, f"{remote_kbox}/{probe}")] if early_check else [])))
    build = ([f"cd {remote_kbox} && make -j 4 tools", f"python {remote_kbox}/{probe}"] if early_check
             else [f"cd {remote_kbox} && make tools"])
    image = _one_layer(image, *build, entrypoint=["python", _REMOTE_COMPAT_ENTRYPOINT])
    # The native layer precedes Python, so Python edits do not rebuild it.
    image = _add_sass_assembler(image, label)
    # The aten task alias and numscope ride the Python layer explicitly.
    return _add_kernelbox_python(image, repo_overlay=True, assembler_label=label,
                                 extra=(_aten_task_files, _numscope_files))
