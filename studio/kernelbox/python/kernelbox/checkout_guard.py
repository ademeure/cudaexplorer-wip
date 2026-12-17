"""One checkout per deploy: refuse a deploy whose units come from two checkouts.

A deploy finds sass-isa and cudaparsers through ``rsi_core.paths``, walking up from the imported
``rsi_core``, so a venv with another checkout's editable ``rsi_core`` ships that checkout's
tools and every later check reads the same wrong files. :func:`problems` names each unit outside
kernelbox's own checkout (same git toplevel and under the layout root); ``python -m
kernelbox.deploy`` refuses on any (:data:`REFUSE_RC`) before touching Modal, and ``python -m
kernelbox.checkout_guard`` prints what resolved where. Not a server check: a container's
kernelbox and assembler overlay are by design not one checkout."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

REFUSE_RC = 6
# Overrides that move sass-isa, including the assembler overlay's own.
SASS_ISA_ENV = ("SASS_ISA_ROOT", "NVSP_DIR", "KBOX_SASS_ASSEMBLER_DIR")
_LAYOUT = ("studio", "kernelbox", "python", "kernelbox")


def _real(p) -> str:
    return os.path.realpath(os.path.expanduser(str(p)))


def git_toplevel(path) -> Optional[str]:
    """The real git toplevel holding ``path``, or None."""
    d = _real(path)
    if not os.path.isdir(d):
        d = os.path.dirname(d)
    try:
        r = subprocess.run(["git", "-C", d, "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    top = r.stdout.strip()
    return _real(top) if r.returncode == 0 and top else None


def package_dir() -> str:
    """The real directory of the deploying ``kernelbox`` package."""
    return os.path.dirname(_real(__file__))


def layout_root(pkg_dir: str) -> Optional[str]:
    """The checkout root above the package (monorepo or standalone layout), or None."""
    p = Path(_real(pkg_dir))
    if p.parts[-4:] == _LAYOUT:
        return str(p.parents[3])
    if p.parts[-2:] == _LAYOUT[-2:]:
        return str(p.parents[1])
    return None


def _image_sources() -> Dict[str, Tuple[Optional[str], str]]:
    """The local directories the Modal images copy from ({} without modal). The scheduler bundle
    is pinned data, not a unit."""
    try:
        from kernelbox import modal_shared as ms
    except ImportError:
        return {}
    how = "what the images copy"
    out: Dict[str, Tuple[Optional[str], str]] = {
        "image source root": (ms._source_root(), how),
        "kernelbox (image copy)": (ms._local_kernelbox_root(), how),
    }
    for name, d in (("kerneltools (image copy)", ms._kerneltools_source_dir()),
                    ("rsi_core (image copy)", ms._rsi_core_source_dir()),
                    ("torch_graph alias (image copy)", ms._alias_pkg_source_dir())):
        if d is not None:
            out[name] = (str(d), how)
    numscope = Path(ms._source_root()) / "numscope"
    if numscope.is_dir():
        out["numscope (image copy)"] = (str(numscope), how)
    return out


def _package_location(module) -> Tuple[Optional[str], str]:
    """(the directory ``module`` imports from, how it was found), or (None, why) for a module
    with no file. A namespace package (a directory without ``__init__.py``, such as the
    kerneltools unit directory on a path where its python/ root belongs) has no location to
    compare, and reading its missing ``__file__`` as a path would name the working directory."""
    name = module.__name__
    file = getattr(module, "__file__", None)
    if not file:
        where = ", ".join(map(str, getattr(module, "__path__", None) or [])) or "nowhere"
        return None, (f"import {name} found a namespace package with no __init__.py ({where}), "
                      f"not the {name} package")
    return os.path.dirname(_real(file)), f"import {name}"


def resolved_units() -> Dict[str, Tuple[Optional[str], str]]:
    """``{unit: (path, how found)}`` for every unit the deploy ships or checks: the imported
    ``rsi_core``, sass-isa as the overlay and ENGINE record see it, cudaparsers, and the images'
    local directories. Unresolved units are left to other preflights; an unproven override is
    listed with path None and the refusal."""
    out: Dict[str, Tuple[Optional[str], str]] = dict(_image_sources())
    try:
        import rsi_core
        from rsi_core import paths
    except ImportError:
        return out
    out["rsi_core"] = _package_location(rsi_core)
    try:
        import kerneltools
    except ImportError:
        pass        # a checkout from before the library: nothing of it to compare
    else:
        out["kerneltools"] = _package_location(kerneltools)
    env = [n for n in SASS_ISA_ENV if (os.environ.get(n) or "").strip()]
    how = f"${env[0]}" if env else "the walk up from rsi_core"
    from kerneltools import sassedit as _sass_api
    try:
        d = _sass_api.assembler_dir()
        if d:
            out["sass-isa (assembler overlay)"] = (d, how)
    except paths.Unresolved as exc:
        out["sass-isa (assembler overlay)"] = (None, str(exc))
    from kernelbox import modal_bins
    try:
        out["sass-isa (ENGINE record)"] = (str(modal_bins._sass_isa_root()), how)
    except paths.Unresolved:
        pass
    try:
        out["cudaparsers"] = (paths.unit_root("cudaparsers"), "the walk up from rsi_core")
    except paths.Unresolved:
        pass
    return out


def problems(units: Optional[Dict[str, Tuple[Optional[str], str]]] = None, *,
             pkg_dir: Optional[str] = None) -> list:
    """One line per unit outside kernelbox's checkout: in means the same git toplevel and under
    the layout root (either test alone passes untracked copies or nested repos)."""
    units = resolved_units() if units is None else units
    pkg = _real(pkg_dir or package_dir())
    top = git_toplevel(pkg)
    lay = layout_root(pkg)
    out = []
    for name, (path, how) in sorted(units.items()):
        if path is None:
            out.append(f"{name}: does not resolve ({how})")
            continue
        rp = _real(path)
        if top is None and lay is None:
            out.append(f"{name}: {rp} ({how}); kernelbox at {pkg} is in no checkout to "
                       "compare it with")
            continue
        where = git_toplevel(rp) if top else None
        if top and where != top:
            out.append(f"{name}: {rp} ({how}) is in {where or 'no git checkout'}, not in "
                       f"kernelbox's checkout {top}")
        elif lay and os.path.commonpath([rp, lay]) != lay:
            out.append(f"{name}: {rp} ({how}) is not under kernelbox's checkout {lay}")
    return out


def fix_hint(pkg_dir: Optional[str] = None) -> str:
    pkg = _real(pkg_dir or package_dir())
    root = git_toplevel(pkg) or layout_root(pkg) or "<checkout>"
    env = [n for n in SASS_ISA_ENV if (os.environ.get(n) or "").strip()]
    unset = f"unset {' '.join(env)}, and " if env else ""
    return (f"Deploy from one checkout: {unset}run with "
            f"PYTHONPATH={root}/core:{root}/studio/kernelbox/python:{root}/studio/kerneltools/python, "
            f"or restart from {root} following docs/local.md or docs/modal.md.")


def check(stream=None) -> int:
    """Print the verdict; 0 when every unit is the checkout's, else :data:`REFUSE_RC`."""
    stream = stream or sys.stderr
    units = resolved_units()
    probs = problems(units)
    if probs:
        print(f"[deploy] the deploy would ship units from another checkout than "
              f"kernelbox's ({package_dir()}):\n  " + "\n  ".join(probs)
              + "\n  " + fix_hint(), file=stream, flush=True)
        return REFUSE_RC
    root = git_toplevel(package_dir()) or layout_root(package_dir())
    print(f"[deploy] one checkout: {root or package_dir()}"
          + "".join(f"\n  {n}: {_real(p)}" for n, (p, _) in sorted(units.items()) if p),
          flush=True)
    return 0


def check_clean(allow_dirty: bool = False, stream=None) -> int:
    """Rule B (``deploy_guard.clean_tree``) on kernelbox's checkout: 0 without tracked
    changes, with ``allow_dirty`` (printed under a banner), or outside git; else
    :data:`REFUSE_RC`. Not part of :func:`check`."""
    from rsi_core import deploy_guard
    stream = stream or sys.stderr
    root = layout_root(package_dir())
    if root is None:
        print(f"[deploy] kernelbox at {package_dir()} is in no checkout layout (an installed "
              "package): no tree to check for changes", flush=True)
        return 0
    try:
        verdict = deploy_guard.clean_tree(root, allow_dirty, stream=stream)
    except deploy_guard.Refused as exc:
        print(f"[deploy] refused: {exc}. Nothing was deployed.", file=stream, flush=True)
        return REFUSE_RC
    print(f"[deploy] {verdict}", flush=True)
    return 0


def main(argv=None) -> int:
    return check()


if __name__ == "__main__":
    sys.exit(main())
