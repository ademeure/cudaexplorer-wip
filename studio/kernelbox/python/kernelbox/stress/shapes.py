"""Occupancy shapes for the stress validator, by dynamic-shared-memory padding, never by changing
the grid, so one ``nvidia_mimicry`` reference per input judges every shape. The block is fixed too; a
shape it cannot reach is dropped or merged with the reason.

``w1``/``w2``/``w4``: 1, 2, 4 warps per SMSP, padding smem so exactly ``k = max(1, round(4*w /
warps_per_cta))`` CTAs fit (or another limit caps it, recorded). ``max``: natural occupancy, no
noise (GB202 has no room). ``half_nz``: about floor(max/2) cell CTAs beside proven noise,
unpadded (the noise holds its SM at its own carveout), the noise count chosen so other limits
cap the cell. Identical launches run once and record every shape they cover."""
from __future__ import annotations

import math

from . import plan as pl

SHAPE_WARPS = {"w1": 1, "w2": 2, "w4": 4}
QUIET_ORDER = ["w1", "w2", "w4", "max"]
ALL_ORDER = ["w1", "w2", "w4", "max", "half_nz"]


def per_block_smem_cap(arch: str) -> int:
    """The most dynamic smem one block may request: the SM budget less the per-CTA reservation."""
    lim = pl.limits(arch)
    return lim["smem"] - pl.CTA_SMEM_RESERVED


def _grid_total(grid) -> int:
    g = list(grid) + [1, 1]
    return int(g[0]) * int(g[1]) * int(g[2])


def _smem_fit_for_k(cuse_of, other_fit, k, task_smem_dyn, static, budget):
    """The smallest dynamic smem (>= ``task_smem_dyn``) seating exactly ``k`` CTAs per SM, or
    None (another limit caps below k, or a granule skips it). The caller enforces the per-block
    cap, so over-cap padding refuses rather than vanishes."""
    if other_fit < k:
        return None                       # another limit already caps below k
    dyn = task_smem_dyn
    # smem_fit only falls as dyn grows: walk up in SMEM_UNIT steps.
    while dyn <= budget["smem"]:
        f = pl.fits(cuse_of(dyn), budget)
        if f == k:
            return dyn
        if f < k:
            return None  # a granule jump skips k
        dyn += pl.SMEM_UNIT
    return None


def plan_shapes(block, grid, regcount, static_smem, task_smem_dyn, num_sms,
                arch=pl.DEFAULT_ARCH, *, shapes=ALL_ORDER, noise_res=None,
                per_block_cap=None):
    """The shape plan for one launch::

        {"arch", "num_sms", "block", "fixed_block": True,
         "launches": [{"names", "smem_dyn", "cell_ctas_per_sm", "cell_warps_per_smsp",
                        "grid_bound", "limited_by", "noise"}],
         "shapes": {name: {"covered_by" | "dropped": reason, ...}}}

    ValueError for padding past the per-block cap."""
    if block < 1 or grid is None:
        raise ValueError("block %r / grid %r" % (block, grid))
    lim = pl.limits(arch)
    nr = noise_res if noise_res is not None else pl.noise_resources(arch)
    cap = per_block_cap if per_block_cap is not None else per_block_smem_cap(arch)
    gtot = _grid_total(grid)
    grid_per_sm = int(math.ceil(gtot / float(num_sms)))
    warps_per_cta = int(math.ceil(block / 32.0))

    def cuse_of(dyn):
        return pl.cta_use(block, regcount, static_smem + dyn)

    # Every per-SM limit but shared memory (constant in dyn).
    no_smem = {k: v for k, v in lim.items() if k != "smem"}
    other_fit = pl.fits({k: v for k, v in cuse_of(0).items() if k != "smem"}, no_smem)
    nat_fit = min(pl.fits(cuse_of(task_smem_dyn), lim), grid_per_sm)  # the "max" residency
    nat_occ = pl.fits(cuse_of(task_smem_dyn), lim)                    # ignoring the grid

    out_shapes: dict = {}
    launches: list = []

    def _add(names, smem_dyn, resident, limited_by, grid_bound, noise=None):
        sig = (smem_dyn, bool(noise))
        for L in launches:
            if (L["smem_dyn"], bool(L["noise"])) == sig and L["grid_bound"] == grid_bound \
                    and L["cell_ctas_per_sm"] == resident and bool(noise) == bool(L["noise"]):
                L["names"].extend(names)
                for n in names:
                    out_shapes[n] = {"covered_by": L["names"][0]}
                return L
        cuse = cuse_of(smem_dyn)
        L = {"names": list(names), "smem_dyn": smem_dyn, "cell_ctas_per_sm": resident,
             "cell_warps_per_smsp": resident * cuse["warps"] / float(pl.SMSP_PER_SM),
             "grid_bound": grid_bound, "limited_by": limited_by, "noise": noise}
        launches.append(L)
        for n in names:
            out_shapes[n] = {"launch": len(launches) - 1}
        return L

    for name in [s for s in shapes if s in QUIET_ORDER]:
        if name == "max":
            _add(["max"], task_smem_dyn, nat_fit, None if nat_fit else "does not fit",
                 grid_bound=nat_fit < nat_occ)
            continue
        w = SHAPE_WARPS[name]
        k = max(1, int(round(4.0 * w / warps_per_cta)))
        if k >= nat_occ:
            # Cannot pad above natural: this shape is max.
            out_shapes[name] = {"dropped": "target %d CTAs/SM >= natural %d; merged into max" % (k, nat_occ)}
            _add([name], task_smem_dyn, nat_fit, None, grid_bound=nat_fit < nat_occ)
            continue
        dyn = _smem_fit_for_k(cuse_of, other_fit, k, task_smem_dyn, static_smem, lim)
        if dyn is None:
            out_shapes[name] = {"dropped": "cannot pad to exactly %d CTAs/SM at this block "
                                "(other limits allow %d, or the smem granule skips it)"
                                % (k, other_fit)}
            continue
        if dyn > cap:
            raise ValueError("%s: padding to %d B dynamic smem exceeds the per-block cap %d B "
                             "(fail closed)" % (name, dyn, cap))
        resident = min(k, grid_per_sm)
        limited_by = None if other_fit >= k else "threads/regs/ctas"
        _add([name], dyn, resident, limited_by, grid_bound=k > grid_per_sm)

    # half_nz, unpadded: a padded cell could not be seated beside noise holding the carveout
    # (silicon: padded, 7/7 runs unproven; unpadded, only run 0). The fewest noise CTAs that leave
    # room for at most floor(max/2) cells.
    if "half_nz" in shapes:
        k_half = max(1, nat_occ // 2)
        nuse = pl.cta_use(pl.NOISE_BLOCK, nr["noise"]["regcount"], nr["noise"]["smem_static"])
        cell = cuse_of(task_smem_dyn)
        best = None
        for noise_k in range(1, pl.fits(nuse, dict(lim)) + 1):
            c = pl.fits(cell, pl.take(dict(lim), nuse, noise_k))
            if c < 1:
                break
            best = (noise_k, c)
            if c <= k_half:
                break
        if best is None:
            out_shapes["half_nz"] = {"dropped": "no cell CTA fits beside even one noise CTA"}
        else:
            noise_k, c = best
            resident = min(c, grid_per_sm)
            pdef = pl.pdef_from(block, gtot, regcount, static_smem + task_smem_dyn, num_sms, arch,
                                noise_k=noise_k, cell_ctas=resident, noise_res=nr)
            _add(["half_nz"], task_smem_dyn, resident,
                 None if c == k_half else "target %d cells/SM; the noise CTA size gives %d" % (k_half, c),
                 grid_bound=c > grid_per_sm, noise=pdef)

    return {"arch": arch, "num_sms": num_sms, "block": block, "fixed_block": True,
            "regcount": regcount, "static_smem": static_smem,
            "grid_total": gtot, "grid_per_sm": grid_per_sm, "natural_ctas_per_sm": nat_fit,
            "launches": launches, "shapes": out_shapes}
