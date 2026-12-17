"""KernelScope's reading of ``rsi_core.target_arch`` (core/README.md "The target arch"): the arch
comes from the GPU that will run the code, always on a KernelBox boundary (the selected one's,
else the default's, else a refusal), never this machine's. The catalog is ``kbox_client``'s: a
verb about to dispatch reads it live, a compile-only verb takes the 24 h cache first, and the
serve's startup reads the cache only (it must start without the network).
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Sequence

from rsi_core import distribution, mcp
from rsi_core.arches import canonical_arch
from rsi_core import target_arch as _ta
from rsi_core.target_arch import ArchUnresolved, Target  # noqa: F401 — re-exported

PROG = "lineinfo-split"


def _catalog(live: bool = False):
    from . import kbox_client
    return kbox_client.gpu_catalog(live=live)


def _cached_catalog():
    from . import kbox_client
    cached = kbox_client.cached_probe()
    if not cached or not cached.get("ok"):
        return None
    return cached.get("gpu_catalog")


def resolve(arch: Optional[str] = None, *, gpu_type: Optional[str] = None,
            boundary: Optional[str] = None, cache_only: bool = False,
            live: bool = False, boundary_source: str = "--boundary",
            announce: bool = True) -> Target:
    """``rsi_core.target_arch.resolve`` over KernelScope's catalog; raises :class:`ArchUnresolved`."""
    if cache_only:
        reader = _cached_catalog
    elif live:
        def reader():
            return _catalog(live=True)
    else:
        reader = _catalog
    return _ta.resolve(arch, gpu_type=gpu_type, boundary=boundary,
                       catalog=reader, local_runs=False,
                       boundary_source=boundary_source,
                       announce=announce, prog=PROG)


def serve_arch(boundary: Optional[str], gpu_type: Optional[str], *,
               fallback: bool = True, announce: bool = True) -> Optional[str]:
    """Use the saved or default GPU from the cached catalog. A cold serve can still
    build for the architecture the installer chose for the gallery. With
    ``fallback`` False, a missing catalog returns None. With ``announce``
    False the resolver does not say where a found arch came from."""
    try:
        return resolve(None, gpu_type=gpu_type, boundary=boundary,
                       cache_only=True,
                       boundary_source="the serve's default_boundary "
                                       "setting", announce=announce).arch
    except ArchUnresolved as e:
        if not fallback:
            return None
        arch = "sm_89"
        if distribution.SOURCE_DISTRIBUTION:
            # A CPU-only studio never gets a catalog. On a GPU deployment this fallback
            # lasts only until the selected router reports its own GPU.
            value = os.environ.get("KG_STUDIO_SEED_ARCH", arch)
            arch = canonical_arch(value, error=ArchUnresolved)
            if distribution.cuda_only(arch):
                raise ArchUnresolved("The gallery needs an architecture with SASS support.")
        print(f"{PROG}: arch {arch} for a request that selects no GPU while "
              f"no catalog is at hand (the serve's fallback; now: {e}); a "
              "request follows its boundary's GPU once the catalog answers, "
              "and is refused when the catalog cannot name that GPU; --arch "
              "overrides", file=sys.stderr, flush=True)
        return arch


def select_boundary(name: str) -> Optional[str]:
    """``--boundary NAME`` for this whole process (default arch and GPU work) -> None, or the
    refusal naming the defined boundaries."""
    names = mcp.boundary_names()
    if name not in names:
        return (f"--boundary {name!r} is not defined in "
                f"{mcp.boundaries_path() or '(no boundaries.json)'} "
                f"(defined: {', '.join(names) or 'none'})")
    mcp.set_default_boundary(name)
    return None


def arch_refusal(target: Target, verb: str,
                 supported: Sequence[str]) -> str:
    """Why ``verb`` cannot use the resolved arch, and how to pick a GPU it can (boundaries by
    name and label, and the arch and GPU flags)."""
    reg = mcp.boundaries()
    rows = [f"    {b['name']:<18} {b.get('label') or ''}".rstrip()
            for b in reg.get("boundaries") or []]
    lines = [f"{verb} runs on the arches {', '.join(supported)}, and "
             f"the arch resolved to {target.arch}: {target.detail}.",
             "  Pick a GPU of one: --boundary NAME (or KBOX_MCP_BOUNDARY="
             "NAME) for a boundary whose GPU is one"
             + (f"; the boundaries in {reg.get('path')}:" if rows else "")]
    lines += rows
    lines.append("  or name the arch and the GPU: --arch sm_103a --gpu-type "
                 "B300 (the B300's arch)")
    return "\n".join(lines)
