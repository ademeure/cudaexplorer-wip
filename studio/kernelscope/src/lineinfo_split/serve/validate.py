"""Request validation, launch-geometry gates, the picklable op config, and
the filesystem-materialization helpers shared by every serve op."""
from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import re
import shutil
import stat
import threading
import time
from typing import Optional, Tuple

# The op config, the refusal envelope and the library's path are the launch package's (the plan
# reader resolves launches with no serve); the serve keeps its names for them.
from ..launch.context import PlanContext as _OpConfig  # noqa: F401
from ..launch.gpu import ensure_kerneltools_path  # noqa: F401
from ..statkey import stat_key as _stat_key  # noqa: F401
from ..launch.refusal import exc_payload as _exc_payload, refuse  # noqa: F401
from ..occupancy import canon_arch
from ..names import _MAX_NAME, _NAME_RE, _sanitize_name  # noqa: F401  (the serve reads them here)
from ..names import path_size_error
from ..nofollow import atomic_output as _atomic_output  # noqa: F401  (the serve writes through it)
from rsi_core import mcp as _mcp

_MAX_BODY = 8 * 1024 * 1024          # whole JSON body
_MAX_FILES = 128                     # files a multi-file build posts; a project holds as many
_MAX_TRACE_TIMEOUT = 60.0            # per-kernel GPU timeout ceiling
_OPS_KEPT = 32                       # /api/status op-log depth


# artifact name (<= _MAX_NAME) + this + a suffix stays under NAME_MAX (255)
_MAX_SYMBOL_PART = 96


def _symbol_part(function: str) -> str:
    """``_sanitize_name(function)`` short enough for a file name: past
    _MAX_SYMBOL_PART, a prefix plus a sha256 tag (DSL symbols run to hundreds
    of characters and hit ENAMETOOLONG)."""
    clean = _sanitize_name(function)
    if len(clean) <= _MAX_SYMBOL_PART:
        return clean
    import hashlib
    tag = hashlib.sha256(clean.encode()).hexdigest()[:12]
    return clean[:_MAX_SYMBOL_PART - 13] + "_" + tag


def _kernel_part(kernel: str) -> str:
    """``_sanitize_name(kernel)`` capped by ``rsi_core.names.cap_stem``:
    unchanged up to its 128-byte cap, so existing paths keep their names."""
    from rsi_core import names
    return names.cap_stem(_sanitize_name(kernel), kernel)


def _req_name(body: dict) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """The sanitized client 'name': ``(name, None)`` or ``(None, (code,
    payload))``. Absent or empty means 'live'."""
    raw = body.get("name", "")
    if raw is not None and not isinstance(raw, str):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'name' must be a string, got "
                                     f"{type(raw).__name__}"})
    if raw is not None and len(raw) > _MAX_NAME:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'name' is too long ({len(raw)} chars); "
                                     f"the cap is {_MAX_NAME}"})
    return _sanitize_name(raw or ""), None


def _checked_dir(parent: str, comp: str, what: str, outside: str,
                 create: bool = True):
    """Create (or accept) ``<parent>/<comp>``, requiring it to resolve under
    ``parent``: ``(path, None)`` or ``(None, reason)``. A planted symlink is
    refused, never followed or removed. ``create=False`` returns a missing
    path without making it."""
    root = os.path.realpath(parent)
    path = os.path.join(parent, comp)
    try:
        if os.path.lexists(path):
            if os.path.islink(path) or not os.path.isdir(path):
                return None, (f"refusing {what} {comp!r}: it is a "
                              "symlink or not a directory")
        elif not create:
            return path, None
        else:
            try:
                os.mkdir(path)
            except FileExistsError:
                # a concurrent first save made it: same check, never a planted link
                if os.path.islink(path) or not os.path.isdir(path):
                    return None, (f"refusing {what} {comp!r}: it is a "
                                  "symlink or not a directory")
        resolved = os.path.realpath(path)
    except OSError as e:
        return None, f"could not create {what} {comp!r} ({e})"
    if not (resolved + os.sep).startswith(root + os.sep):
        return None, (f"refusing {what} {comp!r}: it resolves "
                      f"outside {outside}")
    return path, None


def _artifact_dir(workdir: str, name: str, create: bool = True):
    """A safe ``<workdir>/<name>``, created if needed: a same-user process can
    pre-plant ``name`` as a symlink. Mutating callers hold their operation's family lease."""
    return _checked_dir(workdir, name, "artifact directory",
                        "the server workdir", create=create)


def _artifact_subdir(workdir: str, name: str, subdir: str, create: bool = True):
    """One fixed-name directory below a validated artifact directory (a plain
    makedirs would follow a planted parent symlink). ``create=False``, for a read:
    a missing directory is returned unmade, since a new one is a change of the kernel."""
    parent, err = _artifact_dir(workdir, name, create=create)
    if err is not None:
        return None, err
    return _checked_dir(parent, subdir, "output directory",
                        "the artifact directory", create=create)


# A client arch lands verbatim in the nvcc argv. ``[0-9]`` because ``\d`` also
# matches Unicode digits.
_ARCH_RE = re.compile(r"^sm_[0-9]{2,3}[af]?$")


def _arch_for_gpu_type(gpu_type) -> Optional[str]:
    """Catalog arch for a GPU type, or None (the caller falls back to cfg.arch).

    Cache only: every recompile reaches here, and a live probe cost 305 ms
    after idle against 5 ms warm."""
    if not gpu_type:
        return None
    try:
        from .. import kbox_client
        cached = kbox_client.cached_probe()
        if not cached or not cached.get("ok"):
            return None
        from ..launch.gpu import catalog_row
        g = catalog_row((cached.get("gpu_catalog") or {}).get("gpus") or [], gpu_type)
        if g is not None:
            sm = g.get("sm_arch")
            # an empty arch is None, never a falsy answer
            return sm if isinstance(sm, str) and sm else None
    except Exception:
        return None
    return None


def _single_device_default_gpu() -> Optional[str]:
    """The one GPU a dedicated-box boundary has, when nobody chose one.

    A local or SSH KernelBox backend's ``default_gpu_type`` is the installed
    device and nothing else is selectable, so this is not a guess. Modal has
    many GPUs: None. On a named boundary with a cold cache this makes one live
    probe, so the first request cannot build a cubin the box must refuse; the
    probe fills the 24 h catalog."""
    cat = _boundary_catalog()
    if cat is None or cat.get("gpu_backend") in (None, "modal"):
        return None
    if cat.get("local_probe_error"):
        # the box could not see its device, so its default is not the GPU it runs
        return None
    gt = cat.get("default_gpu_type")
    return gt if isinstance(gt, str) and gt else None


# A catalog read (GET /api/subjects and the MCP listings built on it) never waits on
# a live boundary probe, because the page's reload waits for that read and a probe of
# a boundary that is down costs its whole timeout, 4.5 s on the host. Under
# catalog_cache_only() the arch checks use the cached catalog, and with none cached
# they check nothing, as a failed probe leaves them. The ops that build or measure
# still probe, so their refusals are unchanged.
_CACHE_ONLY = contextvars.ContextVar("kscope_catalog_cache_only", default=False)


@contextlib.contextmanager
def catalog_cache_only():
    token = _CACHE_ONLY.set(True)
    try:
        yield
    finally:
        _CACHE_ONLY.reset(token)


def _boundary_catalog() -> Optional[dict]:
    """This op's boundary's GPU catalog: the cache, or one live probe on a named
    boundary with a cold cache, except under catalog_cache_only(). None when
    neither answers; never raises."""
    try:
        from .. import kbox_client
        cached = kbox_client.cached_probe()
        if (not cached or not cached.get("ok")) and not _CACHE_ONLY.get() \
                and _mcp.is_named_boundary():
            cached = kbox_client.probe()
        if not cached or not cached.get("ok"):
            return None
        cat = cached.get("gpu_catalog")
    except Exception:
        return None
    return cat if isinstance(cat, dict) else None


def _boundary_words() -> str:
    """The boundary a refusal names: this op's, as the operator knows it."""
    try:
        name = _mcp.current_boundary_name()
    except Exception:
        name = None
    return f"boundary {name!r}" if name else "the KernelBox boundary"


def _boundary_default_arch() -> Tuple[Optional[str], Optional[str]]:
    """The arch of the GPU a request selecting none runs on (its boundary's
    default), from the catalog.

    ``(None, why)`` when the catalog answers but cannot name it; ``(None,
    None)`` only with no catalog at hand, the one case the serve's arch stands
    in. A ``local_probe_error`` catalog's default is Modal's, not the box's GPU.
    An unselectable default still counts: ``selectable`` gates naming a GPU,
    and a run naming none goes to the default."""
    cat = _boundary_catalog()
    if cat is None:
        return None, None
    where = _boundary_words()
    err = cat.get("local_probe_error")
    if err:
        return None, (f"{where} could not identify its own GPU ({err}), so "
                      "its catalog does not say which GPU runs this request")
    gt = cat.get("default_gpu_type")
    if not isinstance(gt, str) or not gt:
        return None, f"the GPU catalog of {where} names no default GPU"
    row = next((g for g in cat.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == gt), None)
    if row is None:
        return None, (f"the GPU catalog of {where} does not list its default "
                      f"GPU {gt!r}")
    sm = row.get("sm_arch")
    if not isinstance(sm, str) or not sm:
        return None, (f"the GPU catalog of {where} gives its default GPU "
                      f"{gt!r} no arch")
    return sm, None


def _named_gpu_arch(gpu_type: str,
                    said: str) -> Tuple[Optional[str], Optional[str]]:
    """``(arch, None)``, ``(None, why)`` or ``(None, None)`` for a named GPU
    (``said``: whose name it is). A catalog that does not list it or gives no
    arch is the refusal reason; with no catalog cached the in-tree catalog
    answers, else the serve's arch stands in. Cache only."""
    try:
        from .. import kbox_client
        cached = kbox_client.cached_probe()
    except Exception:
        return None, None
    cat = cached.get("gpu_catalog") if isinstance(cached, dict) \
        and cached.get("ok") else None
    gpus = cat.get("gpus") if isinstance(cat, dict) else None
    if not isinstance(gpus, list) or not gpus:
        # no catalog cached: the in-tree KernelBox catalog still knows standard labels. A cpu-only
        # serve never gets a catalog, so there a name it does not know is refused rather than built
        # for the serve's own arch. A GPU serve's KernelBox can name its own board (an sm_75 card
        # the catalog lacks), so until its catalog is cached another name builds for the serve's
        # arch. Only a wrongly cased standard label ('l4') is refused there.
        arch = _in_tree_arch(gpu_type)
        from rsi_core import serve_mode
        known = _in_tree_labels() if arch is None else []
        if not serve_mode.cpu_only():
            known = [k for k in known if k.lower() == gpu_type.lower()]
        if known:
            return None, (f"the {said} {gpu_type!r} is not a GPU this installation knows "
                          f"(it knows: {', '.join(known)}; labels are case-sensitive)")
        return arch, None
    rows = [g for g in gpus if isinstance(g, dict)]
    from ..launch.gpu import catalog_row
    row = catalog_row(rows, gpu_type)
    where = _boundary_words()
    if row is None:
        offers = sorted(str(g["gpu_type"]) for g in rows if g.get("gpu_type")
                        and g.get("selectable") is not False)
        return None, (f"the {said} {gpu_type!r} is not in the GPU catalog of "
                      f"{where} (it offers: {', '.join(offers) or 'nothing'})")
    sm = row.get("sm_arch")
    if not isinstance(sm, str) or not sm:
        return None, (f"the GPU catalog of {where} gives the {said} "
                      f"{gpu_type!r} no arch")
    return sm, None


def _in_tree_arch(gpu_type: str) -> Optional[str]:
    """The in-tree KernelBox catalog's arch for ``gpu_type``, or None."""
    try:
        from .run import in_tree_sm_arch
    except Exception:
        return None
    return in_tree_sm_arch(gpu_type)


def _in_tree_labels() -> list:
    """The GPU labels of the in-tree KernelBox catalog, or [] when it cannot be read here."""
    try:
        from ..kbox_shapes import in_tree_catalog
        cat = in_tree_catalog().load_catalog()
        return [g["gpu_type"] for g in cat["gpus"] + cat.get("boards", [])]
    except Exception:
        return []


_FIX_NAMED = ("name a GPU the catalog offers: 'gpu_type' in the request, or "
              "the saved default, which only the serve's owner changes (POST "
              "/api/settings {\"default_gpu_type\": ...}; null clears it; "
              "anyone else asks the owner); or send the request to a "
              "boundary that has this GPU ('boundary')")
_FIX_DEFAULT = ("pick the GPU: 'gpu_type' in the request (or, as the serve's "
                "owner, save one: POST /api/settings {\"default_gpu_type\": "
                "...}), or name the 'arch'; or send the request to another "
                "boundary ('boundary')")
_FIX_BOX = ("send the request to another boundary ('boundary'), or give the "
            "box's GPU its sm_arch in its KernelBox GPU catalog "
            "(kerneltools/data/gpu_catalog.json)")


_NVCC_CODES: dict = {}       # (nvcc path, mtime_ns, size) -> frozenset


# what the front read for a person's confined serve, which cannot run nvcc --list-gpu-code itself
# (personal_backend.settings_snapshot): the answer when this process's own ask gets none
_SEEDED_CODES: Optional[frozenset] = None


def seed_nvcc_codes(codes) -> None:
    """Keep the front's list of the real arches its nvcc builds, for a serve that cannot ask nvcc."""
    global _SEEDED_CODES
    _SEEDED_CODES = frozenset(c for c in (codes or ()) if isinstance(c, str) and re.fullmatch(r"sm_\d+", c)) or None


def nvcc_codes_now() -> list:
    """The real arches this serve's nvcc builds, sorted, for a person's serve (seed_nvcc_codes); [] when unknown."""
    return sorted(_nvcc_codes() or ())


def _nvcc_codes(release: Optional[str] = None) -> Optional[frozenset]:
    """The real arches this serve's nvcc builds (``nvcc --list-gpu-code``), or that of the install of
    ``release`` (rsi_core.toolkit.frontend_root), or None when it cannot say. Kept per nvcc binary; a
    failure is retried."""
    import subprocess
    from rsi_core import toolkit
    from .. import nvtools
    root = toolkit.frontend_root(release) if release else None
    exe = os.path.join(root, "bin", "nvcc") if root else nvtools.tool_path("nvcc")
    path = exe if os.path.isabs(exe) else shutil.which(exe)
    try:
        st = os.stat(path) if path else None
    except OSError:
        st = None
    if st is None:
        return _SEEDED_CODES
    from ..statkey import from_stat
    key = (path, *from_stat(st))
    if root is not None:
        return _release_codes(key, path)
    if key not in _NVCC_CODES:
        try:
            out = subprocess.run([path, "--list-gpu-code"], capture_output=True,
                                 text=True, timeout=10)
            codes = frozenset(re.findall(r"\bsm_\d+\b", out.stdout)) \
                if out.returncode == 0 else frozenset()
        except (OSError, subprocess.SubprocessError):
            codes = frozenset()
        if not codes:
            return _SEEDED_CODES
        _NVCC_CODES.clear()
        _NVCC_CODES[key] = codes
    return _NVCC_CODES[key]


#: another release's ``nvcc --list-gpu-code``, by its nvcc binary: (codes or None, when it was asked). A guest's
#: build names a release before it has a lane, so the serve asks at most once per binary and FRONTEND_RETRY_S,
#: failures included, under a lock: never one nvcc per build outside the guest lanes' limits (as
#: guest_build._built_arches does for the pinned nvcc).
_RELEASE_CODES: dict = {}
_RELEASE_CODES_LOCK = threading.Lock()


def _release_codes(key: tuple, nvcc: str) -> Optional[frozenset]:
    import subprocess
    from rsi_core import toolkit
    with _RELEASE_CODES_LOCK:
        codes, when = _RELEASE_CODES.get(key, (None, None))
        if when is not None and (codes is not None or time.monotonic() - when < toolkit.FRONTEND_RETRY_S):
            return codes
        try:
            out = subprocess.run([nvcc, "--list-gpu-code"], capture_output=True, text=True, timeout=10)
            codes = frozenset(re.findall(r"\bsm_\d+\b", out.stdout)) if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            codes = None
        _RELEASE_CODES[key] = (codes or None, time.monotonic())
        return codes or None


def cuda_releases() -> dict:
    """Status's ``cuda_releases``, what the compiler picker offers: the pinned release, and each release
    a build may name (rsi_core.toolkit.frontend_releases) with its build here, or with ``installed``
    false and the one sentence that says why not (KG_CUDA_ROOTS or /usr/local/cuda-X.Y)."""
    from rsi_core import toolkit
    rows = []
    for release in toolkit.frontend_releases():
        try:
            toolkit.frontend_root(release)
            rows.append({"release": release, "installed": True, "build": toolkit.frontend_build(release)})
        except toolkit.FrontendRefused as exc:
            rows.append({"release": release, "installed": False, "why": str(exc)})
    return {"pinned": toolkit.RELEASE, "releases": rows}


def _codes_or_none(release: str) -> frozenset:
    """:func:`_nvcc_codes` of ``release``, empty when it is not installed here."""
    from rsi_core import toolkit
    try:
        return _nvcc_codes(release) or frozenset()
    except toolkit.FrontendRefused:
        return frozenset()


def release_refusal(release, choice, arch: Optional[str]) -> Optional[Tuple[int, dict]]:
    """Why a build with compiler ``choice`` on CUDA ``release`` (launch_spec's ``build.cuda``) may not
    compile ``arch`` here, as a 409 naming both, or None. It refuses a release we do not offer, ``auto``
    on any release but toolkit.RELEASE, a release this server has not installed, and an arch whose real
    arch that release's nvcc does not build (CUDA 13.0 to 13.3 know no sm_107). toolkit.RELEASE itself
    is never refused here, so a build that names no release is checked exactly as before."""
    from rsi_core import toolkit
    from .. import nvrtc_path
    if release is None or release == toolkit.RELEASE:
        return None
    why = nvrtc_path.release_error(release, choice)
    if why is not None:
        return refuse(409, "request", "cuda_release_refused", why, detail={"cuda": release})
    try:
        toolkit.frontend_root(release)
    except toolkit.FrontendRefused as exc:
        return refuse(409, "request", "cuda_not_installed", str(exc), detail={"cuda": release})
    base = (re.match(r"sm_\d+", arch or "") or [None])[0]
    codes = _nvcc_codes(release)
    if base and codes and base not in codes:
        newer = [r for r in toolkit.frontend_releases()
                 if toolkit.numeric_version(r) > toolkit.numeric_version(release) and base in _codes_or_none(r)]
        hint = f" (CUDA {newer[0]} or newer can)" if newer else ""
        return refuse(409, "request", "cuda_arch_unbuilt",
                      f"{nvrtc_path.compiler_label(choice, release)} cannot build {arch}{hint}",
                      detail={"cuda": release, "arch": arch})
    return None


# Set by a deployment shipping only some fleet arches' ISA schemas: such an arch
# is refused up front (409 ``arch_not_shipped``, this text) and compile only
# does not offer it.
ABSENT_ARCH_ENV = "KSCOPE_ABSENT_ARCH_NOTE"


def absent_arch_refusal(arch) -> Optional[Tuple[int, dict]]:
    """The refusal for a fleet arch this deployment ships no ISA schema for."""
    note = (os.environ.get(ABSENT_ARCH_ENV) or "").strip()
    if not note or not isinstance(arch, str):
        return None
    from rsi_core.arches import ALL_ARCHS
    if arch not in ALL_ARCHS:
        return None
    from .. import sasspatch
    shipped = sasspatch.available_schema_names()
    if not shipped or arch in shipped:
        return None
    return refuse(409, "request", "arch_not_shipped",
                  f"{arch} has no ISA schema in this deployment (shipped: "
                  f"{', '.join(shipped)}): {note}",
                  detail={"arch": arch, "shipped": shipped})


def compile_arches() -> list:
    """The fleet arches compile only may pick: those whose real arch this nvcc
    builds (``sm_100a`` needs ``sm_100``). Empty, never a guessed fleet, when
    nvcc cannot say."""
    from rsi_core.arches import COMPILER_ARCHS
    codes = _nvcc_codes()
    if not codes:
        return []
    return [a for a in COMPILER_ARCHS
            if (re.match(r"sm_\d+", a) or [None])[0] in codes
            and absent_arch_refusal(a) is None]


def compile_arches_text() -> str:
    """The list in a sentence ("sm_75, sm_80, ..."), or what an empty one means."""
    return (", ".join(compile_arches())
            or "none: this serve's nvcc names no arch it builds")


def canonical_compile_arch(value) -> Optional[str]:
    """``value`` as a fleet arch (``SM107a``, ``sm_107`` -> ``sm_107a``) that
    compile only may pick, or None."""
    from rsi_core.arches import canonical_arch
    a = canonical_arch(value, alias=True) if isinstance(value, str) else None
    return a if a in compile_arches() else None


def compile_only_words(arch: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(reason, hint) of the absent boundary under compile only, or (None, None)."""
    if not arch:
        return None, None
    return (f"compile only ({arch}): no GPU run",
            f"compile only is on: this serve builds for {arch} and runs "
            "nothing on a GPU.  Turn it off in the GPU chip's popover, or "
            "POST /api/settings {\"compile_only_arch\": null}")


def _validated_arch(body: dict, cfg: "_OpConfig", *,
                    own_arch: Optional[str] = None, runs: bool = False):
    """``(arch, None)``, ``(None, (400, payload))`` for a malformed arch, or
    ``(None, (409, payload))`` when the catalog cannot name the GPU it runs on.

    First match wins (docs/KBOX_BOUNDARY.md §4): compile only; the request's
    gpu_type (a contradicting 'arch' refuses); the request's 'arch'; ``own_arch``
    (the existing artifact's, unless a dedicated box's only GPU cannot load
    it); the saved default GPU, the boundary default, cfg.arch.

    The saved default is shared by every client, so it never contradicts an
    arch a request or artifact names, except with ``runs``: then that GPU runs
    the code and still checks an explicit 'arch'."""
    if own_arch and body.get("arch") is None and body.get("gpu_type") is None \
            and not getattr(cfg, "compile_only", None):
        own = canon_arch(own_arch) if isinstance(own_arch, str) else None
        if own and _ARCH_RE.match(own):
            arch, err = _validated_arch_core(dict(body, arch=own), cfg)
            if err is None or err[1].get("code") != "arch_mismatch":
                return arch, err
            box = err[1].get("accepted_arch")
            from .run import arch_accepts
            if arch_accepts(box, own):
                return own, None    # the box's GPU loads it (sm_100 on sm_103a)
            # the box's only GPU cannot load it: build for the box
    return _validated_arch_core(body, cfg, runs=runs)


def artifact_arch(data_dir: str, name) -> Optional[str]:
    """The arch in this kernel's picker head, without rendering a workspace catalog."""
    from .. import catalog_heads, items
    if not isinstance(name, str) or not name or _sanitize_name(name) != name:
        return None
    try:
        row = catalog_heads.picker_row(data_dir, name)
    except items.ItemError:
        return None
    arch = row.get("arch") if isinstance(row, dict) else None
    return (canon_arch(arch) or arch) if isinstance(arch, str) and arch else None


# These operations interpret instruction encodings, alter machine code or execute a kernel.
# Plain builds, source history, save, source diffs and nvdisasm listings remain usable.
_ADVANCED = frozenset({
    "sassrun", "trace", "profile", "ktime", "kbox_reschedule", "latency_recompute",
    "isa_skim", "correlate", "project_run", "project_trace", "ref_compare", "bench_pair",
    "sweep", "climb", "import_binary", "import_ir", "compile_advisor",
    "compileiq_prepare", "compileiq_start", "compileiq_apply",
})


def advanced_arch_refusal(op, *targets):
    """Check the architecture of a resolved artifact, including in nested operations."""
    from rsi_core import distribution
    if why := distribution.advanced_refusal(*targets):
        return refuse(409, "request", "cuda_only_arch", why,
                      detail={"operation": op, "arch": "sm_107a"})
    return None


def _saved_arch(data_dir, token):
    """Read the selected version's metadata before a run enters the queue."""
    from .. import items, versions
    if not isinstance(token, str) or not token:
        return None
    try:
        vid, error = versions.resolve_prefix(data_dir, token, strict=False)
        if error is not None:
            return None  # The operation reports invalid and ambiguous selectors.
        kernel = versions.alias_kernel(vid)
        if kernel is not None:
            vid = versions.alias_version_id(data_dir, vid)
        if versions.is_version_id(vid):
            desc = versions.descriptor_of(data_dir, vid, kernel=kernel)
            return ((desc or {}).get("target") or {}).get("arch")
    except items.ItemError:
        pass
    return None


def _uses_supported_snapshot(data_dir, op, body):
    """Only a measure of one unambiguous frozen cubin can ignore the working build."""
    if op not in ("sassrun", "profile", "ktime", "sass_trace"):
        return False
    from rsi_core.arches import ALL_ARCHS
    from .. import items, versions
    from . import look_measure
    vid, name = body.get("version_id"), body.get("name")
    if not versions.is_version_id(vid):
        return False
    if any(body.get(k) is not None and body[k] is not False
           for k in (*look_measure.CONFLICTS, "version", "kernel", "target", "other", "program")):
        return False
    try:
        if versions.holders(data_dir, vid) != [name]:
            return False
        desc = versions.descriptor_of(data_dir, vid, kernel=name)
    except items.ItemError:
        return False
    if not desc or desc.get("id") != vid or versions.artifact_of(desc) != name:
        return False
    target = desc.get("target")
    if not isinstance(target, dict) or not (desc.get("capabilities") or {}).get("frozen_cubin_runnable"):
        return False
    arch = target.get("arch")
    return (target.get("kernel") == name and arch in ALL_ARCHS
            and body.get("arch") in (None, arch) and not advanced_arch_refusal(op, arch))


def advanced_target_refusal(srv, op: str, body: dict):
    """Apply the distribution boundary before queuing work in either HTTP or MCP.

    A saved kernel keeps its own architecture when the GPU selector changes. Check both so
    an explicit arch cannot disguise an edit of an older artifact.
    """
    from rsi_core import distribution
    if not distribution.CUDA_ONLY_SMS or not isinstance(body, dict):
        return None
    building = op in ("recompile", "recompile_upgrade")
    if op == "kernel_new":
        from . import kernel_templates
        if not kernel_templates.advanced(body.get("template")):
            return None
    elif building:
        if not isinstance(body.get("early_run"), dict):
            return None
    elif op not in _ADVANCED and not op.startswith(("sass_", "inline_sass", "crossval")):
        return None
    targets = [body.get("arch"), getattr(srv, "compile_only_arch", None)]
    if not any(targets) and not body.get("gpu_type"):
        targets.append(getattr(srv, "arch", None))
    refused = advanced_arch_refusal(op, *targets)
    if refused or building or op == "kernel_new":
        return refused
    for key in ("name", "kernel", "target", "other"):
        if isinstance(body.get(key), str):
            if refused := advanced_arch_refusal(op, artifact_arch(srv.data_dir, body[key])):
                if key == "name" and _uses_supported_snapshot(srv.data_dir, op, body):
                    continue
                return refused
    for key in ("version_id", "version", "ref"):
        if isinstance(body.get(key), str):
            if refused := advanced_arch_refusal(op, _saved_arch(srv.data_dir, body[key])):
                return refused
    return None


def relabelled_pack_refusal(pack) -> Optional[str]:
    """Why a store import refuses ``pack`` (items.pack._Pack), or None: it labels code built for a
    CUDA-only target (edit_suspension.cubin_sm) as another target. A version's ``meta.target.arch``
    and a kernel's picker arch are the labels advanced_target_refusal reads, so an edited label
    would otherwise lift the boundary."""
    from rsi_core.distribution import advanced_refusal
    from rsi_core.edit_suspension import cubin_sm
    from ..catalog_heads import PICKER

    def check(what, arch, files):
        for name, data in files.items():
            built = cubin_sm(data)          # any file name: a version may name its cubin as it likes
            if (why := advanced_refusal(built)) and not advanced_refusal(arch):
                return f"{what} in the pack is labelled {arch}, but its {name} was built for sm_{built}. {why}"
        return None
    for ref, item in pack.items.items():
        if ref[0] == "version":
            target = item["doc"]["meta"].get("target")
            arch = target.get("arch") if isinstance(target, dict) else None
            if why := check(f"version {item['doc']['id']}", arch, item["files"]):
                return why
    # Every cubin of a kernel's work folder: the working code may be its build or an applied patch's.
    for kernel, files in pack.work.items():
        row = pack.heads.get(kernel, {}).get(PICKER, {}).get("row")
        if why := check(f"kernel {kernel}", row.get("arch") if isinstance(row, dict) else None, files):
            return why
    return None


def _validated_arch_core(body: dict, cfg: "_OpConfig", *, runs: bool = False):
    """:func:`_validated_arch` without the artifact's own arch.

    With no gpu_type a single-device boundary's GPU counts as selected; else an
    explicit 'arch' stands, else the saved default GPU, else the boundary's
    default. cfg.arch is the fallback only with no catalog at hand. A catalog
    that answers but gives no arch refuses (409 ``gpu_unresolved``) for a
    selected GPU always, and for an unselected default when no arch is sent."""
    co = getattr(cfg, "compile_only", None)
    if co:
        # a GPU request or a different arch contradicts the pick
        if body.get("gpu_type"):
            return None, refuse(
                409, "request", "compile_only",
                f"compile only ({co}): no GPU run, so no 'gpu_type' — the "
                f"serve builds for {co}", hint=compile_only_words(co)[1])
        want = body.get("arch")
        canon = canon_arch(want) if isinstance(want, str) else None
        if want is not None and canon != co:
            return None, refuse(
                409, "request", "compile_only",
                f"'arch' {want!r} contradicts compile only ({co}): the "
                f"serve builds for {co}", hint=compile_only_words(co)[1])
        if co not in compile_arches():         # a hand-edited settings.json
            return None, refuse(
                409, "request", "compile_only",
                f"compile only names {co!r}, which is not an arch this serve "
                f"compiles for ({compile_arches_text()})",
                hint="pick another arch in the GPU chip's popover")
        return co, None
    gt = body.get("gpu_type") if isinstance(body.get("gpu_type"), str) \
        else None
    arch = body.get("arch")
    # the saved default picks the arch only when the request names neither, or runs there
    saved = cfg.gpu_type if (arch is None or runs) else None
    named = gt or saved
    single = None if named else _single_device_default_gpu()
    sel = named or single
    derived = _arch_for_gpu_type(sel)
    why = None
    if derived is None and named:
        # a named GPU: the catalog gives its arch or says why not
        derived, why = _named_gpu_arch(
            named, "request's gpu_type" if gt else "saved default GPU")
        fix = _FIX_NAMED
    elif derived is None and (single is not None or arch is None):
        # No GPU named: compile for the boundary's default GPU, from its
        # catalog; a catalog that cannot name it refuses. On a many-GPU or
        # blind boundary an explicit 'arch' stands alone.
        derived, why = _boundary_default_arch()
        fix = _FIX_BOX if single is not None else _FIX_DEFAULT
    if why is not None and (arch is None or sel is not None):
        # a selected GPU's arch could not be checked: refuse even with an arch sent
        return None, refuse(
            409, "request", "gpu_unresolved",
            f"no arch for this request: {why}.  The arch comes from the GPU "
            "that runs the code", hint=fix)
    if arch is None:
        # unknown spellings pass through, so nvcc judges an operator's --arch
        base = str(derived or cfg.arch)
        base = canon_arch(base) or base
        return (None, absent) if (absent := absent_arch_refusal(base)) else (base, None)
    # Canonicalize first so `SM103a` is no contradiction; _ARCH_RE (a|f) still
    # gates the argv (`sm_120b` 400s).
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not _ARCH_RE.match(canon):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"bad 'arch' {arch!r}: must match "
                                     "sm_<num>[a|f] (e.g. sm_89, sm_120a) — "
                                     "it is passed to the compiler argv and "
                                     "is validated fail-closed"})
    arch = canon
    derived = canon_arch(derived) or derived
    if derived is not None and arch != derived:
        # name the spelling that builds
        gpu = (f"the request's gpu_type {gt!r}" if gt
               else f"the serve's default GPU {sel!r}, where this runs "
                    "(send 'gpu_type' to run elsewhere)" if saved
               else f"{sel!r}, the only GPU this boundary runs"
               if single is not None
               else f"gpu_type {sel!r}" if sel is not None
               else "the boundary's default GPU")
        return None, (400, {"ok": False, "stage": "request",
                            "code": "arch_mismatch",
                            "error": f"'arch' {arch!r} contradicts the arch "
                                     f"of {gpu}, {derived!r}: a cubin "
                                     "loads only on the GPU arch it was "
                                     "built for, so the GPU picks the arch "
                                     f"— send 'arch': {derived!r}, or "
                                     "omit 'arch'",
                            "accepted_arch": derived})
    return (None, absent) if (absent := absent_arch_refusal(arch)) else (arch, None)


class Refusal(Exception):
    """A refusal reply raised out of an op's phases; ``returns_refusals`` turns it back into the reply."""

    def __init__(self, reply: Tuple[int, dict]):
        super().__init__(reply)
        self.reply = reply


def raise_refusal(reply: Optional[Tuple[int, dict]]) -> None:
    """Raise a refusal reply as ``Refusal``; None (nothing refused) passes."""
    if reply is not None:
        raise Refusal(reply)


def raise_bad_request(why: Optional[str]) -> None:
    """Raise ``why`` as a 400 ``bad_request`` refusal (run's ``req400``); None passes."""
    if why is not None:
        raise Refusal(refuse(400, "request", "bad_request", why))


def bool_arg(body: dict, key: str, words: str, default: bool = False) -> bool:
    """``body[key]`` (``default`` when absent) if it is a bool; anything else refuses with ``words``."""
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise_bad_request(words)
    return value


def checked(*parts):
    """The values of a ``(value..., refusal)`` tuple, raising its refusal; one value comes back bare."""
    *values, refusal = parts
    raise_refusal(refusal)
    return values[0] if len(values) == 1 else tuple(values)


def returns_refusals(op):
    """``op`` with a ``Refusal`` its phases raise returned as its reply."""
    @functools.wraps(op)
    def run(*args, **kwargs):
        try:
            return op(*args, **kwargs)
        except Refusal as r:
            return r.reply
    return run


# Keys the dispatcher reads for every op, so no op refuses them. Every GET /api/ops schema lists
# them (op_schemas.TRANSPORT_KEY_TYPES), and MCP's tools/list lists only boundary
# (mcp_binding.MCP_UNLISTED_KEYS). ``preempt`` is not one: only
# recompile and project_build accept it.
TRANSPORT_KEYS = frozenset({"boundary", "lock_wait", "req_id", "cancel_id"})


#: The ops that take placement_wait_s: they send submit_cubin_batch jobs and are the runs an agent
#: waits on. Another op that sends such a job gets KernelBox's allowance, and its words never
#: tell its caller to send the key (kbox_client._drop_unsendable_advice).
PLACEMENT_WAIT_OPS = frozenset({"sassrun", "ktime", "bench_pair", "sweep"})


def op_placement_wait(asked: Optional[float], person: bool):
    """``(seconds, source)``: the placement wait an op's KernelBox jobs ask for. The request's own
    ``asked`` (source "asked"); else, for a ``person`` (principal.placement_person: a signed person
    or a loopback browser), the most a call may ask for (source "person"), which no page could ask
    for itself and which a person's run had before the reported case; else ``(None, None)``: KernelBox's own
    allowance, 300 s by default, as for every agent and script."""
    from ..kbox_client import PLACEMENT_WAIT_MAX_S
    if asked is not None:
        return asked, "asked"
    if person:
        return PLACEMENT_WAIT_MAX_S, "person"
    return None, None


def request_placement_wait(body, request) -> Optional[float]:
    """The placement wait ``request``'s op will settle (op_runner._run_op), for a budget the serve
    sets before the op runs (dispatch's lane and twin waits, a ktime's deadline): the body's
    placement_wait_s, else a person's default."""
    return op_placement_wait(placement_wait_of(body),
                             bool(getattr(request, "placement_person", False)))[0]


def placement_wait_of(body) -> Optional[float]:
    """A request's ``placement_wait_s`` as seconds, or None when it names none (or null), or names
    a value ``placement_wait_refusal`` refuses."""
    from ..kbox_client import PLACEMENT_WAIT_MAX_S
    import math
    v = body.get("placement_wait_s") if isinstance(body, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    # compared before any float(): an int past float's range (10**309) would overflow
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return float(v) if 0 < v <= PLACEMENT_WAIT_MAX_S else None


def placement_wait_refusal(body) -> Optional[Tuple[int, dict]]:
    """The 400 for a ``placement_wait_s`` that is not seconds above 0 and at most
    ``PLACEMENT_WAIT_MAX_S``, before any lane; None for a good one, or none."""
    from ..kbox_client import PLACEMENT_WAIT_MAX_S
    if not isinstance(body, dict) or body.get("placement_wait_s") is None \
            or placement_wait_of(body) is not None:
        return None
    return refuse(400, "request", "bad_request",
                  f"placement_wait_s={body['placement_wait_s']!r} must be a number of seconds above 0 "
                  f"and at most {PLACEMENT_WAIT_MAX_S:g}",
                  hint="omit it to wait KernelBox's own allowance for a GPU (5 min by default)")


#: the ktime reads' other names for run_id, which they refuse rather than guess at
_RUN_ID_ALIASES = {"run": "run_id", "id": "run_id", "capture_id": "run_id", "runid": "run_id"}
#: per op, a key it does not read -> the key to pass instead. A near spelling (difflib) can
#: mislead: capture_id was offered "cancel_id?".
KEY_ALIASES = {op: _RUN_ID_ALIASES
               for op in ("ktime_get", "ktime_report", "ktime_query", "ktime_diff")}


def unknown_keys(body: dict, allowed, op: str, **extra) -> Optional[Tuple[int, dict]]:
    """The refusal for a key the op does not read, or None. A GPU verb must not
    guess: a misspelled key would run the wrong thing at full cost. Keys
    starting with ``_`` are dispatch or test seams, never judged or advertised.
    A key of the op's ``KEY_ALIASES`` names the key to pass, else the nearest
    spelling is offered."""
    import difflib
    unknown = sorted(k for k in body if k not in allowed and k not in TRANSPORT_KEYS
                     and not str(k).startswith("_"))
    if not unknown:
        return None
    public = sorted(k for k in set(allowed) | TRANSPORT_KEYS
                    if not str(k).startswith("_"))
    aliases = {k: v for k, v in KEY_ALIASES.get(op, {}).items() if v in allowed}
    named = [k for k in unknown if k in aliases]
    near = {k: difflib.get_close_matches(k, public, n=1, cutoff=0.6) for k in unknown
            if k not in aliases}
    hints = [f"{k} -> {aliases[k]}" if k in aliases else f"{k} -> {near[k][0]}?"
             for k in unknown if k in aliases or near[k]]
    hint = _keys_hint(op)
    if named:
        hint = ("send " + ", ".join(f"'{aliases[k]}' in place of '{k}'" for k in named)
                + "; " + hint)
    return refuse(400, "request", "unknown_key",
                  f"/api/{op}: unknown request key(s) {unknown}; this serve refuses what it "
                  f"cannot honour" + (f" ({', '.join(hints)})" if hints else ""),
                  hint=hint,
                  detail={"unknown": unknown, "allowed": public}, **extra)


def keys_hint(op: str) -> str:
    """Where an agent finds every key of ``op``: an MCP agent cannot GET /api/ops, so the help
    entry is named by the tool an agent calls (run for sassrun). A retired op that no named tool
    dispatches is reached only over HTTP, so only its HTTP catalog is named."""
    from .gpu_ops import MCP_NAMED_OPS, RETIRED
    tool = next((t for t, named_op in MCP_NAMED_OPS.items() if named_op == op), op)
    if tool in RETIRED:
        return f"GET /api/ops documents every key of {op}"
    return (f'help {{topic: "keys", tool: "{tool}"}} documents every key of {tool} '
            f"(HTTP: GET /api/ops)")


def _keys_hint(op: str) -> str:
    """``keys_hint`` for an op with a declared key set, else ``detail.allowed``."""
    from .op_schemas import ACCEPTED_KEYS_AT
    if op in ACCEPTED_KEYS_AT:
        return keys_hint(op)
    return f"detail.allowed lists the keys /api/{op} reads"


def same_value(a, b) -> bool:
    """Two spellings of one key agree. Type-sensitive: True == 1 in Python."""
    return type(a) is type(b) and a == b


def ktime_check_asked(body) -> bool:
    """Does this ktime request body ask for a check (``check: true``, the fast scan, or
    ``"full"``)? Either builds nothing and launches nothing, so admission, GPU routing, the
    freshness gate and the failed-run journal treat both as CPU work. ``check: 1`` is not a
    check (ktime_request refuses it)."""
    check = body.get("check") if isinstance(body, dict) else None
    return check is True or check == "full"


def plan_only_flag(body: dict) -> Tuple[Optional[bool], Optional[Tuple[int, dict]]]:
    """``plan_only`` and its alias ``dry_run`` -> ``(value, refusal)``; both
    given and different refuses."""
    if "plan_only" in body and "dry_run" in body \
            and not same_value(body["plan_only"], body["dry_run"]):
        return None, refuse(400, "request", "bad_request",
                            f"'plan_only' and its alias 'dry_run' both given and "
                            f"differ ({body['plan_only']!r} vs {body['dry_run']!r}) "
                            f"— send one")
    value = body.get("plan_only", body.get("dry_run", False))
    if not isinstance(value, bool):
        return None, refuse(400, "request", "bad_request",
                            "'plan_only' (alias dry_run) must be true or false")
    return value, None


def _ms(t0: float) -> int:
    """Whole milliseconds since the monotonic stamp ``t0``."""
    return int((time.monotonic() - t0) * 1000)


# Each path component is restricted to this set. nvcc runs its internal steps (cicc, ptxas) through
# /bin/sh with the file and -I paths embedded, so a name or include dir carrying a shell
# metacharacter such as ``$( )`` or a backtick runs a command on the build host. The set covers
# every shipped demo and lesson file name, and admits nothing the shell acts on.
_PATH_COMPONENT_RE = re.compile(r"[A-Za-z0-9._-]+\Z")


def _relpath_error(rel) -> Optional[str]:
    """Why ``rel`` is not a plain forward-slash in-tree relative path of at most 64 parts, 255 bytes a
    part and 1,024 bytes (names.path_size_error), or None."""
    if not isinstance(rel, str) or not rel:
        return f"bad file path {rel!r}: must be a non-empty string"
    too_big = path_size_error(rel)
    if too_big:
        return f"bad file path: it {too_big}"
    if "\\" in rel or "\x00" in rel:
        return f"bad file path {rel!r}: backslashes/NUL are not allowed"
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        return f"bad file path {rel!r}: absolute paths are not allowed"
    for comp in rel.split("/"):
        if comp in ("", ".", ".."):
            return (f"bad file path {rel!r}: component {comp!r} is not allowed "
                    "(no '..', '.', or empty components)")
        if not _PATH_COMPONENT_RE.match(comp):
            return (f"bad file path {rel!r}: component {comp!r} has characters outside "
                    "the allowed set (letters, digits, '.', '_', '-'); the compiler runs "
                    "paths through a shell, so a name must carry no shell metacharacters")
    return None


# A kernel symbol (the ``function`` field) handed to cuda-edit. It is an argv token, not a shell
# word, so this is defence in depth, but it keeps the name off any future path or shell use. A
# mangled CUDA symbol is letters, digits and underscore, with a dot for a clone suffix
# (``.constprop.0``) and ``$`` on some ABIs; it carries nothing a shell or a path separator acts on.
_SYMBOL_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$.]*\Z")
_SYMBOL_MAX = 4096


def _symbol_error(fn) -> Optional[str]:
    """Why ``fn`` is not a usable kernel symbol, or None."""
    if not isinstance(fn, str) or not fn:
        return "the function symbol must be a non-empty string"
    if len(fn) > _SYMBOL_MAX:
        return f"the function symbol is {len(fn)} chars; at most {_SYMBOL_MAX}"
    if not _SYMBOL_RE.match(fn):
        return (f"the function symbol {fn!r} has characters outside the allowed set (letters, "
                "digits, '_', '.', '$'): a kernel symbol carries no shell metacharacter or path "
                "separator")
    return None


def _safe_dir_chain(tree: str, comps) -> Optional[str]:
    """mkdir the chain ``comps`` under ``tree`` ourselves, so a posted relpath
    cannot walk through a symlinked directory; None on a symlink or file."""
    cur = tree
    for comp in comps:
        cur = os.path.join(cur, comp)
        if os.path.islink(cur):
            return None
        if not os.path.exists(cur):
            os.mkdir(cur)
        elif not os.path.isdir(cur):
            return None
    return cur


def _same_text(path: str, content: str) -> bool:
    """Does the regular file at ``path`` hold ``content`` as _materialize_files writes it?"""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return False
        with open(path, "r", newline="") as f:
            return f.read() == content
    except (OSError, ValueError):
        return False


def _sync_tree(tree: str, files: dict) -> set:
    """Leave in ``tree`` only the posted files that already hold their posted text, and return
    their relpaths: everything else goes (a symlink anywhere is removed, never followed), so a
    stale file from an earlier POST can never satisfy an #include. Keeping a file keeps its
    modification time, and with it the parse cache's precompiled preamble, which clang
    validates by each file's size and modification time: a rewritten tree costs every edit a
    rebuilt preamble (600 ms of the megakernel's parse)."""
    want_dirs = {"/".join(rel.split("/")[:i]) for rel in files for i in range(1, rel.count("/") + 1)}
    kept: set = set()
    for root, dirs, names in os.walk(tree, topdown=True, followlinks=False):
        base = os.path.relpath(root, tree).replace(os.sep, "/")
        base = "" if base == "." else base + "/"
        for d in list(dirs):
            full = os.path.join(root, d)
            if os.path.islink(full):
                os.unlink(full)
                dirs.remove(d)
            elif base + d not in want_dirs:
                shutil.rmtree(full)
                dirs.remove(d)
        for n in names:
            rel = base + n
            content = files.get(rel)
            if content is not None and _same_text(os.path.join(root, n), content):
                kept.add(rel)
            else:
                os.unlink(os.path.join(root, n))
    return kept


def _materialize_files(cfg: "_OpConfig", name: str, body: dict):
    """Validate and write a posted ``files`` map as a self-contained source tree.

    -> ``(src_path, tree_dir, relpaths, main_rel, None)``, or ``(None, None,
    None, None, (code, payload))``. ``<workdir>/<name>/tree/`` ends up holding
    exactly the posted files (_sync_tree), so a stale header from an earlier POST
    can never satisfy an #include; it is also the pipeline's project_root. A
    symlink on the staging path is refused and unlinked before the tree is
    touched, which would otherwise reach into its target."""
    def bad(msg):
        return None, None, None, None, (400, {"ok": False, "stage": "request",
                                              "error": msg})
    files = body.get("files")
    if not isinstance(files, dict) or not files:
        return bad("'files' must be a non-empty object {relpath: content, ...}")
    if len(files) > _MAX_FILES:
        return bad(f"'files' has {len(files)} entries; the cap is {_MAX_FILES}")
    if body.get("source") is not None:
        return bad("'source' and 'files' are mutually exclusive — post the "
                   "main file inside 'files' and name it with 'main'")
    if body.get("project_root") is not None:
        return bad("'project_root' cannot be combined with 'files': the posted "
                   "file set IS the project (it is materialized server-side "
                   "and used as the project root)")
    for rel, content in files.items():
        err = _relpath_error(rel)
        if err:
            return bad(err)
        if not isinstance(content, str):
            return bad(f"content of {rel!r} must be a string")
    # Refuse an absolute or tree-escaping #include/#embed in any posted file before it is written:
    # the preprocessor reads such a path and nvcc echoes it, a read channel into the serve's files.
    # Resolve against the request's -I dirs (validated later): a quoted name can land in-tree beside
    # the file yet fall through to a shallower -I dir and escape there. A malformed include_dirs is
    # rejected below; pass only a clean list here so the resolution matches what the build searches.
    inc = body.get("include_dirs")
    inc = inc if isinstance(inc, list) and all(isinstance(d, str) for d in inc) else []
    from .. import include_guard
    why = include_guard.refusal(files, inc)
    if why is not None:
        return None, None, None, None, (400, why)
    main_rel = body.get("main")
    if main_rel is not None:
        # a list or an object is no name: the membership test alone raised on it (unhashable)
        if not isinstance(main_rel, str) or main_rel not in files:
            return bad(f"'main' {main_rel!r} is not one of the posted files")
    else:
        cus = [r for r in files if r.lower().endswith(".cu")]
        if len(cus) != 1:
            return bad("cannot infer the main file (%d .cu files posted) — "
                       "set 'main' to the entry file's relpath" % len(cus))
        main_rel = cus[0]

    parent = os.path.join(cfg.workdir, name)
    tree = os.path.join(parent, "tree")
    real_workdir = os.path.realpath(cfg.workdir)

    for p in (parent, tree):
        if os.path.islink(p):
            try:
                os.unlink(p)
            except OSError:
                pass
            return bad(f"refusing to materialize: a symlink is planted at "
                       f"{os.path.relpath(p, cfg.workdir)!r} on the staging "
                       "path — it would redirect writes outside the workdir")
    if os.path.islink(tree):
        try:
            os.unlink(tree)
        except OSError:
            pass
        return bad("refusing to materialize: 'tree' is a symlink after clearing")
    try:
        if os.path.lexists(tree) and not os.path.isdir(tree):
            os.unlink(tree)
        os.makedirs(tree, exist_ok=True)
    except OSError as e:
        return bad(f"could not create the source tree ({e})")
    real_tree = os.path.realpath(tree)
    if not (real_tree + os.sep).startswith(real_workdir + os.sep):
        return bad("refusing to materialize: the source tree does not resolve "
                   "under the server workdir")
    try:
        kept = _sync_tree(tree, files)
        for rel, content in files.items():
            if rel in kept:
                continue
            comps = rel.split("/")
            dest_dir = _safe_dir_chain(tree, comps[:-1])
            if dest_dir is None:
                return bad(f"bad file path {rel!r}: a symlinked directory "
                           "component would redirect the write outside the tree")
            full = os.path.join(dest_dir, comps[-1])
            if os.path.islink(full):
                return bad(f"bad file path {rel!r}: destination is a symlink")
            if not (os.path.realpath(dest_dir) + os.sep).startswith(
                    real_tree + os.sep):
                return bad(f"bad file path {rel!r}: escapes the source tree")
            # O_NOFOLLOW: never write through a symlinked final component
            fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                         | getattr(os, "O_NOFOLLOW", 0), 0o644)
            with os.fdopen(fd, "w") as f:
                f.write(content)
    except OSError as e:                         # e.g. "a" as file AND "a/b.cu"
        return bad(f"could not materialize the posted files ({e})")
    return os.path.join(tree, *main_rel.split("/")), tree, list(files), main_rel, None


def _dim(v, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Accept 32, "32", "8,4,1" or [8,4,1] -> a dim3 tuple. 1-3 positive ints;
    bools and over-long lists are refused, never coerced or truncated."""
    if v is None:
        return default
    if isinstance(v, bool):
        raise ValueError(f"bad launch dim {v!r}: a boolean is not a dimension")
    if isinstance(v, int):
        parts = [v]
    elif isinstance(v, (list, tuple)):
        if any(isinstance(x, bool) or not isinstance(x, int) for x in v):
            raise ValueError(f"bad launch dim {v!r}: components must be ints "
                             "(no bools, floats or strings inside a list)")
        parts = list(v)
    elif isinstance(v, str):
        try:
            parts = [int(x) for x in v.split(",")]
        except ValueError:
            raise ValueError(f"bad launch dim {v!r}: CSV components must be ints")
    else:
        raise ValueError(f"bad launch dim {v!r}: unsupported type "
                         f"{type(v).__name__}")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad launch dim {v!r}: expected 1-3 components, "
                         f"got {len(parts)}")
    if any(p < 1 for p in parts):
        raise ValueError(f"bad launch dim {v!r}: components must be >= 1")
    return tuple((parts + [1, 1, 1])[:3])


def _check_launch_bounds(grid: Tuple[int, int, int],
                         block: Tuple[int, int, int]) -> Optional[str]:
    """Launch-geometry refusal reason for /api/trace and /api/sassrun, or None.
    The bounds come from sasspatch, so this early gate cannot drift."""
    from .. import sasspatch
    over = sasspatch.grid_over_axis_cap(grid)
    if over:
        return over
    over = sasspatch.block_over_cap(block)
    if over:
        return over
    return sasspatch.threads_over_cap(grid, block)
