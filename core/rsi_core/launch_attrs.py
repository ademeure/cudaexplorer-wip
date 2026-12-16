"""A launch's cluster, L2 and shared-memory carveout attributes (KernelScope's plan keys, docs/LAUNCH_PLAN.md 1.5c, and
KernelBox's run_cubin@1 ``launch_attrs``): one vocabulary and one set of value checks, so the plan
check and the KernelBox router refuse the same values in the same words. Each check returns the
canonical value or raises :class:`LaunchAttrError`, whose ``code`` names the refusal. The tuples are
in cuda.h order, so a name's index is its enum value."""
from __future__ import annotations

from typing import List, Optional

#: CUclusterSchedulingPolicy 0..2; 3 (RUBIN_DSMEM_LOCALITY) is refused by name
CLUSTER_POLICIES = ("default", "spread", "load_balancing")
RUBIN_POLICY = "rubin_dsmem_locality"
#: CUlaunchAttributePortableClusterMode
PORTABLE_MODES = ("default", "require_portable", "allow_non_portable")
#: CUaccessProperty; a window's misses may be only normal or streaming (cuda.h, missProp)
HIT_PROPS = ("normal", "streaming", "persisting")
MISS_PROPS = ("normal", "streaming")
MAX_CLUSTER_CTAS = 16
#: the cluster size every GPU takes; above it a launch needs the non-portable opt-in
PORTABLE_CLUSTER_CTAS = 8
CLUSTER_KEYS = ("preferred_cluster", "cluster_policy", "portable_cluster_size")
KEYS = CLUSTER_KEYS + ("l2_window", "l2_persist_bytes", "smem_carveout")
#: smem_carveout's words for CU_SHAREDMEM_CARVEOUT_DEFAULT, _MAX_L1 and _MAX_SHARED (cuda.h)
CARVEOUT_WORDS = {"default": -1, "max_l1": 0, "max_shared": 100}
#: a window's keys besides the buffer it covers
WINDOW_KEYS = ("offset", "bytes", "hit_ratio", "hit_prop", "miss_prop")
#: the KernelBox capability that says the server takes run_cubin@1 launch_attrs
CAPABILITY = "run_cubin_launch_attrs"
#: the KernelBox capability that says its launch_attrs take smem_carveout
CARVEOUT_CAPABILITY = "run_cubin_smem_carveout"


class LaunchAttrError(ValueError):
    """A refused value; ``code`` names it."""

    def __init__(self, message: str, code: str = "bad_launch_attr"):
        super().__init__(f"{message} ({code})")
        self.code = code


def choice(v, key: str) -> str:
    """``cluster_policy``, ``portable_cluster_size``, ``hit_prop`` or ``miss_prop`` (by the key's
    last part)."""
    leaf = key.rsplit(".", 1)[-1]
    table = {"cluster_policy": CLUSTER_POLICIES, "portable_cluster_size": PORTABLE_MODES,
             "hit_prop": HIT_PROPS, "miss_prop": MISS_PROPS}[leaf]
    if leaf == "cluster_policy" and v == RUBIN_POLICY:
        raise LaunchAttrError(f"{key} {v!r} (CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY) is "
                              "for Rubin-class GPUs only", "cluster_policy_rubin_only")
    if leaf == "miss_prop" and v == "persisting":
        raise LaunchAttrError(f"{key} must be one of {list(MISS_PROPS)}: CUDA takes only normal or "
                              "streaming for a window's misses, got 'persisting'")
    if v not in table:
        raise LaunchAttrError(f"{key} must be one of {list(table)}, got {v!r}")
    return v


def nbytes(v, key: str, lo: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise LaunchAttrError(f"{key} must be an integer number of bytes >= {lo}, got {v!r}")
    return v


def smem_carveout(v, key: str = "smem_carveout") -> Optional[int]:
    """The preferred shared-memory carveout, a percentage of the maximum shared memory (0 is the
    most L1, 100 the most shared memory), or None for -1 or "default" (the driver chooses, which
    is what a launch without the key does)."""
    if isinstance(v, str) and v in CARVEOUT_WORDS:
        v = CARVEOUT_WORDS[v]
    if isinstance(v, bool) or not isinstance(v, int) or not -1 <= v <= 100:
        raise LaunchAttrError(f"{key} must be an integer from -1 to 100 (a percentage of the "
                              "maximum shared memory: 0 is the most L1, 100 the most shared "
                              "memory, -1 lets the driver choose) or one of "
                              f"{list(CARVEOUT_WORDS)}, got {v!r}", "bad_smem_carveout")
    return None if v == -1 else v


def preferred_cluster(v, key: str = "preferred_cluster") -> List[int]:
    if not (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in v)):
        raise LaunchAttrError(f"{key} must be [x, y, z] of integers >= 1, got {v!r}")
    v = [int(x) for x in v]
    if v[0] * v[1] * v[2] > MAX_CLUSTER_CTAS:
        raise LaunchAttrError(f"{key} {v} is {v[0] * v[1] * v[2]} blocks; a cluster holds at most "
                              f"{MAX_CLUSTER_CTAS}")
    return v


def preferred_vs_cluster(pref, cluster) -> Optional[str]:
    """Why ``pref`` cannot stand in for ``cluster`` (x and y multiples, the same z), or None."""
    if cluster is None:
        return None
    if pref[0] % cluster[0] or pref[1] % cluster[1] or pref[2] != cluster[2]:
        return (f"preferred_cluster {list(pref)} must be a multiple of the cluster {list(cluster)} "
                "in x and y, with the same z")
    return None


def preferred_vs_grid(pref, grid) -> Optional[str]:
    """Why ``pref`` does not divide ``grid`` (integer axes only), or None."""
    if not grid:
        return None
    return next((f"grid {list(grid)} is not a multiple of the preferred cluster {list(pref)} on "
                 f"axis {'xyz'[ax]}" for ax, (g, c) in enumerate(zip(grid, pref))
                 if isinstance(g, int) and not isinstance(g, bool) and g % c), None)


def window_policy(w: dict, key: str = "l2_window") -> dict:
    """A window's ``offset``, ``bytes`` (absent: the rest of the buffer), ``hit_ratio`` (default
    1), ``hit_prop`` (default persisting) and ``miss_prop`` (default streaming)."""
    out = {"offset": nbytes(w.get("offset", 0), f"{key}.offset", lo=0)}
    if w.get("bytes") is not None:
        out["bytes"] = nbytes(w["bytes"], f"{key}.bytes")
    hr = w.get("hit_ratio", 1.0)
    if isinstance(hr, bool) or not isinstance(hr, (int, float)) or not 0.0 <= float(hr) <= 1.0:
        raise LaunchAttrError(f"{key}.hit_ratio must be a number from 0 to 1, got {hr!r}")
    out["hit_ratio"] = float(hr)
    out["hit_prop"] = choice(w.get("hit_prop", "persisting"), f"{key}.hit_prop")
    out["miss_prop"] = choice(w.get("miss_prop", "streaming"), f"{key}.miss_prop")
    return out


def unknown_keys(value: dict, known, key: str) -> None:
    if unknown := sorted(set(value) - set(known)):
        raise LaunchAttrError(f"{key}: unknown key(s) {unknown} (known: {list(known)})", "unknown_key")


def check_common(value: dict, *, key: str = "") -> dict:
    """The keys besides ``l2_window``, checked and canonical: ``preferred_cluster``,
    ``cluster_policy``, ``portable_cluster_size``, ``l2_persist_bytes``, ``smem_carveout`` (left
    out when it is -1 or "default")."""
    pre = f"{key}." if key else ""
    out: dict = {}
    if value.get("preferred_cluster") is not None:
        out["preferred_cluster"] = preferred_cluster(value["preferred_cluster"],
                                                     f"{pre}preferred_cluster")
    for k in ("cluster_policy", "portable_cluster_size"):
        if value.get(k) is not None:
            out[k] = choice(value[k], f"{pre}{k}")
    if value.get("l2_persist_bytes") is not None:
        out["l2_persist_bytes"] = nbytes(value["l2_persist_bytes"], f"{pre}l2_persist_bytes")
    if value.get("smem_carveout") is not None:
        c = smem_carveout(value["smem_carveout"], f"{pre}smem_carveout")
        if c is not None:
            out["smem_carveout"] = c
    return out
