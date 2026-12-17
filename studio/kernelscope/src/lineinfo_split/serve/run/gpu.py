"""Which GPU a cubin can load on: the run's pick of a GPU for a built cubin, the request's
gpu_type, and symbolic grid sizing against the worker.

A cubin's arch, a GPU type's SM count and catalog arch, the preflight refusal and the literal
grid are the launch package's (``launch/gpu.py``), because plan_file and the CLI's capture verbs
use them with no serve; the run package re-exports them from here under the same names.  The
moved functions look up the helpers they call in launch/gpu.py, so a test patches those there
(kshelpers.patch_run patches both bindings); a patch of only this module's binding reaches
_gpu_for_cubin and gpu_for_arch alone."""
from __future__ import annotations

from typing import Optional

from ... import gridsym
from ...launch.gpu import (  # noqa: F401
    EXEC_NUM_SMS, arch_accepts, cached_catalog, cached_gpus, cubin_arch,
    in_tree_sm_arch, literal_grid_value,
    name_the_pin, num_sms_for,
    preflight_hint as _preflight_hint, preflight_refusal,
    where_block)
from ..validate import _OpConfig
from .base import bad_request


def _gpu_for_cubin(gpu_type: Optional[str], cubin_path: Optional[str],
                   cfg_arch: Optional[str] = None) -> Optional[str]:
    """The GPU an unpicked run of this built cubin should go to: a cubin does not JIT.

    Advisory: an unreadable cubin or an uncached catalog returns the caller's choice."""
    return gpu_for_built_arch(gpu_type, cubin_arch(cubin_path) if cubin_path else None, cfg_arch)


def gpu_for_built_arch(gpu_type: Optional[str], arch: Optional[str],
                       cfg_arch: Optional[str] = None) -> Optional[str]:
    """The GPU an unpicked run of code built for ``arch`` goes to, as :func:`_gpu_for_cubin` picks
    it for the cubin: ``gpu_type`` when its arch loads the code, else the cached catalog's fit. A
    build that has not made its cubin yet knows its arch (serve/run_preboot.py).

    Advisory: no arch or an uncached catalog returns the caller's choice."""
    if arch is None:
        return gpu_type
    # Fast path, no round trip: the selected GPU's arch loads the cubin. With no GPU
    # selected cfg_arch is only a compile target, so the catalog is consulted.
    gpu_arch = None
    if gpu_type:
        from ..validate import _arch_for_gpu_type
        gpu_arch = _arch_for_gpu_type(gpu_type) or in_tree_sm_arch(gpu_type)
    if gpu_type and arch_accepts(gpu_arch or cfg_arch, arch):
        return gpu_type
    cat = cached_catalog()
    if cat is None:
        return gpu_type
    by_type = {g.get("gpu_type"): g.get("sm_arch") for g in cat.get("gpus") or []}
    if gpu_type and arch_accepts(by_type.get(gpu_type), arch):
        return gpu_type
    return gpu_for_arch(arch, catalog=cat) or gpu_type


def gpu_for_arch(arch: Optional[str], *also: Optional[str],
                 catalog: Optional[dict] = None) -> Optional[str]:
    """A selectable cached GPU loading `arch` and each arch in `also`, or None; no probe.
    ``catalog`` is the cached catalog when the caller has read it already.

    The catalog's default GPU wins when it fits, then the first fit in catalog order: H100 and
    H200 both load sm_90a, so on an install whose default is H200 an sm_90a run must not go to
    the H100 listed first."""
    cat = (catalog if catalog is not None else cached_catalog()) if arch else None
    if not cat:
        return None
    archs = [a for a in (arch, *also) if a]
    fits = [g["gpu_type"] for g in cat.get("gpus") or []
            if isinstance(g, dict) and g.get("selectable") is not False and g.get("gpu_type")
            and all(arch_accepts(g.get("sm_arch"), a) for a in archs)]
    default = cat.get("default_gpu_type")
    return default if default in fits else next(iter(fits), None)


def _named_gpu_arch(gpu_type: str, gpus) -> Optional[str]:
    """The canonical arch of the GPU ``gpu_type`` names in any letter case, as KernelBox reads a label
    (kerneltools.gpu_catalog.gpu_entry): the connected catalog's, else the in-tree one's, else None."""
    from rsi_core.arches import canonical_arch
    from ...kbox_shapes import in_tree_catalog
    from ..validate import _arch_for_gpu_type
    wanted = gpu_type.strip().lower()
    arch = next((g["sm_arch"] for g in gpus if g.get("sm_arch") and str(g["gpu_type"]).lower() == wanted),
                None) or _arch_for_gpu_type(gpu_type)
    if arch is None:
        try:
            arch = in_tree_catalog().gpu_entry(gpu_type)["sm_arch"]
        except (ImportError, ValueError):       # GpuCatalogError is a ValueError
            return None
    return canonical_arch(arch, alias=True)


def gpu_arch_lock_refusal(gpu_type: Optional[str], allowed_arches) -> Optional[tuple]:
    """Refuse a run that a plan's ``allowed_arches`` keeps off its GPU, or off every GPU of the connected catalog.

    Returns an HTTP 400 ``(status, payload)`` with ``code="gpu_arch_locked"`` and no ``rebuild``, since a locked
    plan cannot be rebuilt for another arch, or None. A named GPU whose arch nobody knows is refused too. A run that
    names no GPU goes to the catalog's default one. With no catalog either nothing says where it would go, so nothing
    is refused here: the cubin's own arch check (preflight_refusal) and KernelBox still are."""
    if not allowed_arches:
        return None
    from rsi_core.arches import canonical_arch
    allowed = list(dict.fromkeys(canonical_arch(a, alias=True) or a for a in allowed_arches))
    gpus = [g for g in cached_gpus() or [] if isinstance(g, dict) and g.get("gpu_type")]
    gpu_type = gpu_type or (cached_catalog() or {}).get("default_gpu_type")
    gpu_arch = _named_gpu_arch(gpu_type, gpus) if gpu_type else None
    lock = f"This plan is locked to {', '.join(allowed)}"
    if gpus and not any(g.get("selectable") is not False
                        and canonical_arch(g.get("sm_arch"), alias=True) in allowed for g in gpus):
        offered = ", ".join(f"{g['gpu_type']} ({g.get('sm_arch')})" for g in gpus)
        why = f"{lock}; none of this server's GPUs match ({offered})."
    elif not gpu_type or gpu_arch in allowed:
        return None
    elif gpu_arch is None:
        why = f"{lock}, and this server does not know which architecture {gpu_type!r} is."
    else:
        why = f"{lock}; {gpu_type} is {gpu_arch}."
    return 400, {"ok": False, "stage": "preflight", "code": "gpu_arch_locked", "allowed_arches": allowed,
                 "gpu_type": gpu_type, "gpu_arch": gpu_arch, "error": why}


def validated_gpu_type(body: dict, cfg: _OpConfig, *, cubin_path: Optional[str] = None):
    """The request's gpu_type or the server default; shape-checked only, the catalog decides.

    With `cubin_path` an absent gpu_type resolves to a GPU that can load it; an
    explicit pick is never overridden."""
    gt = body.get("gpu_type", None)
    if gt is None:
        return _gpu_for_cubin(cfg.gpu_type, cubin_path, getattr(cfg, "arch", None)), None
    if not isinstance(gt, str) or not gt.strip() or len(gt) > 64:
        return None, bad_request("'gpu_type' must be a short non-empty string (a GPU-catalog "
                                  "label, e.g. 'L4') or absent")
    return gt.strip(), None


def _worker_grid_symbols(allow_probe: bool = True) -> tuple:
    """The boundary's grid symbols or (): a hint, not the gate. `allow_probe=False`: cache only."""
    try:
        from ... import kbox_client
        if allow_probe:
            syms = kbox_client.capabilities().get("run_cubin_grid_symbols")
        else:
            p = kbox_client.cached_probe() or {}
            st = p.get("server_status")
            caps = st.get("capabilities") if isinstance(st, dict) else None
            syms = (caps or {}).get("run_cubin_grid_symbols")
    except Exception:
        return ()
    if not isinstance(syms, list):
        return ()
    return tuple(s for s in syms if isinstance(s, str))


def _resolve_symbolic_grid(mult: int, rest, gpu_type: Optional[str], *, allow_probe: bool = True,
                           exec_side: Optional[dict] = None):
    """One symbolic grid X -> (grid, info, None) or (None, None, refusal).

    The serve always resolves a number, since it sizes buffers and checks caps
    host-side; info["worker"] says whether the expression may ride the wire. Under the plan's
    ``[exec]`` (``exec_side``) the number is one locality domain's, as KernelBox resolves it."""
    expr = gridsym.wire(mult)
    ns, why = num_sms_for(gpu_type, exec_side=exec_side)
    worker_ok = gridsym.SYMBOL in _worker_grid_symbols(allow_probe)
    if ns is None and exec_side is not None:
        return None, None, (409, {"ok": False, "stage": "exec-side", "code": EXEC_NUM_SMS,
                                  "error": f"grid uses {expr!r}: {why}"})
    if ns is None:
        hint = ("the worker advertises run_cubin_grid_symbols, but this serve still sizes buffers "
                "and checks launch caps with the real number" if worker_ok else
                "the worker does not advertise run_cubin_grid_symbols "
                "either (a stale kernelbox deploy — redeploy it)")
        return None, None, bad_request(f"grid uses {expr!r}, but {why}; {hint}. Pass a literal "
                                        "grid, or add num_sms for this GPU to "
                                        "kerneltools/data/gpu_catalog.json")
    grid = (gridsym.resolve(mult, ns), int(rest[0]), int(rest[1]))
    return grid, {"expr": expr, "mult": mult, "num_sms": ns, "worker": worker_ok}, None
