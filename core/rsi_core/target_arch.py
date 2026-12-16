"""The GPU arch a command targets when its caller did not name one: --arch, an explicitly selected
boundary's catalog, this machine's GPU (local_runs only), the default boundary's catalog, else
ArchUnresolved. Order and refusals: core/README.md, "The target arch". Standard library only."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional

from . import mcp
from .arches import canonical_arch, device_sm_arch

__all__ = ["Target", "ArchUnresolved", "resolve", "local_device", "CATALOG_TIMEOUT_S"]

#: seconds one ``gpu_catalog`` read may take before the resolver refuses
CATALOG_TIMEOUT_S = 30.0


class ArchUnresolved(RuntimeError):
    """No arch: nothing named one, or the source that should have could not answer."""


@dataclass(frozen=True)
class Target:
    """A resolved arch; source is flag, boundary, local or default-boundary."""
    arch: str
    source: str
    detail: str = ""
    gpu_type: Optional[str] = None
    boundary: Optional[str] = None

    def line(self, flag: str = "--arch") -> str:
        """``arch sm_103a from boundary 'b300' (KBOX_MCP_BOUNDARY): its default GPU B300; --arch
        overrides``"""
        return f"arch {self.arch} from {self.detail}; {flag} overrides"




#: CUdevice_attribute values (cuda.h)
_CC_MAJOR, _CC_MINOR = 75, 76


def local_device() -> dict:
    """GPU 0 of this machine via the driver API through ctypes (no CUDA context): {"sm_arch",
    "device_name"} or {"error": why}."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        return {"error": f"no CUDA driver (libcuda.so.1: {e})"}
    try:
        rc = lib.cuInit(0)
        if rc != 0:
            return {"error": f"cuInit failed (CUresult {rc})"}
        count = ctypes.c_int(0)
        rc = lib.cuDeviceGetCount(ctypes.byref(count))
        if rc != 0 or count.value < 1:
            return {"error": "no CUDA device" if rc == 0
                    else f"cuDeviceGetCount failed (CUresult {rc})"}
        dev = ctypes.c_int(0)
        rc = lib.cuDeviceGet(ctypes.byref(dev), 0)
        if rc != 0:
            return {"error": f"cuDeviceGet failed (CUresult {rc})"}
        buf = ctypes.create_string_buffer(256)
        rc = lib.cuDeviceGetName(buf, len(buf), dev)
        if rc != 0:
            return {"error": f"cuDeviceGetName failed (CUresult {rc})"}
        cc = []
        for attr in (_CC_MAJOR, _CC_MINOR):
            v = ctypes.c_int(0)
            rc = lib.cuDeviceGetAttribute(ctypes.byref(v), attr, dev)
            if rc != 0:
                return {"error": f"cuDeviceGetAttribute({attr}) failed "
                                 f"(CUresult {rc})"}
            cc.append(v.value)
    except (AttributeError, OSError) as e:          # a driver without a symbol
        return {"error": f"CUDA driver query failed: {e}"}
    name = buf.value.decode(errors="replace").strip()
    return {"sm_arch": device_sm_arch(name, cc[0], cc[1]), "device_name": name}



def _default_catalog() -> Optional[dict]:
    return mcp.call("gpu_catalog", {}, timeout_s=CATALOG_TIMEOUT_S)


def _pick(catalog, gpu_type: Optional[str], where: str) -> tuple:
    """The requested or default GPU must exist and be selectable; local_probe_error refuses, since
    the catalog default may not be the device that runs."""
    gpus = catalog.get("gpus") if isinstance(catalog, dict) else None
    if not isinstance(gpus, list) or not gpus:
        raise ArchUnresolved(f"{where} answered a GPU catalog with no GPUs")
    probe_error = catalog.get("local_probe_error")
    if probe_error:
        raise ArchUnresolved(f"{where} could not identify its own GPU "
                             f"({probe_error}), so its catalog does not say "
                             "which GPU runs the code; pass --arch")
    want = gpu_type or catalog.get("default_gpu_type")
    if not isinstance(want, str) or not want:
        raise ArchUnresolved(f"{where}'s GPU catalog names no default GPU; "
                             "pass --gpu-type or --arch")
    rows = [g for g in gpus if isinstance(g, dict)]
    row = next((g for g in rows if g.get("gpu_type") == want), None) or next(
        (g for g in rows if str(g.get("gpu_type", "")).lower() == want.lower()),
        None)
    offered = sorted(str(g.get("gpu_type")) for g in rows
                     if g.get("selectable") is not False)
    if row is None:
        raise ArchUnresolved(f"GPU {want!r} is not in {where}'s catalog "
                             f"(it runs: {', '.join(offered) or 'nothing'})")
    if row.get("selectable") is False:
        which = "" if gpu_type else "its default "
        raise ArchUnresolved(f"{which}GPU {want!r} is listed but not "
                             f"selectable by this caller on {where} (it "
                             f"runs: {', '.join(offered) or 'nothing'}); "
                             "pass --arch, or --gpu-type one it runs")
    arch = canonical_arch(row.get("sm_arch"))
    if arch is None:
        raise ArchUnresolved(f"{where}'s catalog gives GPU {want!r} no arch "
                             f"({row.get('sm_arch')!r})")
    return arch, str(row.get("gpu_type"))


def _explicit(boundary: Optional[str], chosen_by: str) -> tuple:
    if boundary:
        return boundary, chosen_by
    name = mcp.selected_boundary()
    if name:
        env = os.environ.get("KBOX_MCP_BOUNDARY", "").strip()
        return name, ("KBOX_MCP_BOUNDARY" if env == name
                      else "the selected boundary")
    if os.environ.get("KBOX_MCP_URL", "").strip():
        return mcp.current_boundary_name(), "KBOX_MCP_URL"
    return None, None


def _from_boundary(catalog, gpu_type, name, how, source) -> Target:
    if how == "KBOX_MCP_URL":
        where = "the boundary at KBOX_MCP_URL" + (f" ({name!r})" if name else "")
        said = where
    elif source == "default-boundary":
        where = f"boundary {name!r}" if name else "the configured boundary"
        said = (f"{where} (the registry default; KBOX_MCP_BOUNDARY selects "
                "another)" if name else
                f"{where} ({mcp.config_dir()}; KBOX_MCP_BOUNDARY selects "
                "another)")
    else:
        where = f"boundary {name!r}"
        said = f"{where} ({how})"
    try:
        cat = catalog()
    except mcp.KboxMcpError as e:
        raise ArchUnresolved(
            f"{where}'s GPU catalog could not be read ({e.stage}: {e}); "
            "pass --arch, or select a boundary that answers "
            "(KBOX_MCP_BOUNDARY)") from e
    if cat is None:
        raise ArchUnresolved(
            f"{where}'s GPU catalog is not cached and this caller reads no "
            "network; pass --arch")
    arch, gt = _pick(cat, gpu_type, where)
    what = f"GPU {gt} (--gpu-type)" if gpu_type else f"its default GPU {gt}"
    return Target(arch, source, f"{said}: {what}", gt, name)


def resolve(arch: Optional[str] = None, *, gpu_type: Optional[str] = None,
            boundary: Optional[str] = None,
            catalog: Optional[Callable[[], Optional[dict]]] = None,
            local: Optional[Callable[[], dict]] = None,
            local_runs: bool = False, boundary_source: str = "--boundary",
            announce: bool = True, prog: str = "",
            flag: str = "--arch", stream=None) -> Target:
    """The arch to target (order in the module docstring). catalog() returning None means no answer
    without the network; a KboxMcpError refuses."""
    if arch:
        # verbatim: the caller's spelling reaches its compiler as it was
        return Target(arch, "flag", f"{flag} {arch}", gpu_type, boundary)
    catalog = catalog or _default_catalog
    offline = mcp.offline_reason()
    if boundary and offline is not None:
        raise ArchUnresolved(f"boundary {boundary!r} was named, but {offline}; "
                             f"pass {flag}, or unset {mcp.OFFLINE_ENV}")
    checked = []
    target = None
    name, how = (_explicit(boundary, boundary_source) if offline is None
                 else (None, None))
    if how is not None:
        with mcp.using(boundary):
            target = _from_boundary(catalog, gpu_type, name, how, "boundary")
    if target is None and local_runs and not gpu_type:
        dev = (local or local_device)()
        if dev.get("sm_arch"):
            target = Target(dev["sm_arch"], "local",
                            f"this machine's GPU 0 "
                            f"({dev.get('device_name') or '?'})")
        else:
            checked.append(f"no local GPU ({dev.get('error') or '?'})")
    if target is None and offline is None:
        ok, why = mcp.configured()
        if ok:
            target = _from_boundary(catalog, gpu_type,
                                    mcp.current_boundary_name(), None,
                                    "default-boundary")
        else:
            checked.append(f"no KernelBox MCP boundary is configured ({why})")
    if target is None:
        if offline is not None:
            checked.append(f"the boundary is off ({mcp.OFFLINE_ENV})")
        need = (f"--gpu-type {gpu_type!r} names a catalog GPU, and "
                if gpu_type else "")
        raise ArchUnresolved(
            f"no GPU arch: {need}nothing names one. Pass {flag} (e.g. "
            f"{flag} sm_103a for a B300), or select a KernelBox MCP boundary "
            "whose GPU catalog names it: KBOX_MCP_BOUNDARY=<name> "
            "(boundaries.json) or KBOX_MCP_URL. Checked: "
            + "; ".join(checked or ["nothing"]))
    if announce:
        print((f"{prog}: " if prog else "") + target.line(flag),
              file=stream or sys.stderr, flush=True)
    return target
