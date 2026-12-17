"""The sass-isa arch fleet and its two spellings: ``canonical_arch`` gives sm_103a, ``sm_token`` SM103a.
Neither guesses."""
from __future__ import annotations

import re
from typing import Optional, Type

from rsi_core.distribution import cuda_only

__all__ = ["COMPILER_ARCHS", "ALL_ARCHS", "DROPPED_ARCHS", "NEVER_GENERATED", "ARCH_ALIAS",
           "LOCALITY_ARCHES", "L2_SIDE_ARCHES", "KNOWN_SIDE_HASHES",
           "canonical_arch", "arch_accepts", "sm_token", "locality_capable", "locality_refusal",
           "l2_sides", "l2_sides_refusal", "known_side_hash", "device_sm_arch", "ur_max_index",
           "WARP_SLOTS"]

#: The fleet definition is also read by source tools without importing this module.
ALL_ARCHS = ["sm_75", "sm_80", "sm_89", "sm_90a",
             "sm_100a", "sm_103a", "sm_107a", "sm_120a"]

#: Capture the compiler targets before restricting the fleet to the available ISA data.
COMPILER_ARCHS = ALL_ARCHS.copy()
ALL_ARCHS[:] = [arch for arch in COMPILER_ARCHS if not cuda_only(arch)]

#: dropped from sass-isa; a schemas/<arch>/ or ALL_ARCHS entry for one is refused
DROPPED_ARCHS = ["sm_86", "sm_121a"]

#: must never be generated again (so they also leave the corpus generator). sm_86 is not
#: here: the corpus generator keeps a larger fleet. sm_121a is a measured twin of sm_120a.
NEVER_GENERATED = ["sm_121a"]

#: compatibility spellings (cubin headers, drivers) -> the fleet member
ARCH_ALIAS = {"sm_100f": "sm_100a", "sm_100": "sm_100a", "sm_103": "sm_103a",
              "sm_90": "sm_90a", "sm_107": "sm_107a", "sm_120": "sm_120a"}

#: the arches whose GPUs have two CUDA locality domains (two dies, each with its
#: own L2 and DRAM): the two-die Blackwell datacenter parts, where a buffer can
#: be placed on one side and a worker run on one side's SMs (kernelbox.locality,
#: driver API 13.4 or later). Every other GPU has one domain, so placement
#: refuses there before anything is asked of the driver.
LOCALITY_ARCHES = ("sm_100a", "sm_103a")

#: the arches whose GPUs have two L2 sides: an atomic to an address is served
#: by the L2 slice that owns it, and the far side answers measurably later.
#: Hopper (H100/H200/GH200: one die, two L2 partitions) and every two-die
#: part (LOCALITY_ARCHES). Only these may build a ``page_side`` table or measure a
#: ``side_hash`` (kernelbox ``pageside``). sm_80 (A100) also splits its L2 but
#: no measurement here backs it; sm_120a (one die, one L2) measured no gap.
L2_SIDE_ARCHES = ("sm_90a",) + LOCALITY_ARCHES

#: Side-hash masks measured before this repo measured any, keyed by the driver's device name (and
#: HBM size): the hash follows the memory configuration, not the arch. A listed chip measuring
#: another mask is refused; an unlisted one is measured and kept per chip UUID (PAGE_SIDE.md).
KNOWN_SIDE_HASHES = (
    {"device_name": "NVIDIA H100 80GB HBM3", "mask": 0xB3000,
     "source": "cuda-side-boost sideaware_alloc.cu FORCED_HASH (H100)"},
    {"device_name": "NVIDIA GH200 480GB", "mem_gib": (90, 100),
     "mask": 0xAB000,
     "source": "cuda-side-boost sideaware_alloc.cu FORCED_HASH (GH200 96GiB)"},
    {"device_name": "NVIDIA GB200", "mask": 0x1EF000,
     "source": "cuda-side-boost sideaware_alloc.cu FORCED_HASH (GB200)"},
    {"device_name": "NVIDIA B300 SXM6 AC", "mask": 0x1EF000,
     "source": "kernelbox.pageside on 4 chips, Modal 2026-10-01"},
    {"device_name": "NVIDIA B200", "mask": 0x1EF000,
     "source": "kernelbox.pageside on 2 chips, Modal 2026-10-01"},
)

_ARCH_RE = re.compile(r"sm_?([0-9]+)([a-z]?)", re.IGNORECASE)


def canonical_arch(value, *, alias: bool = False, suffixes: Optional[str] = None,
                   error: Optional[Type[Exception]] = None) -> Optional[str]:
    """"SM103a" / "sm_103A" -> "sm_103a"; None for anything that is not an sm arch name. alias maps
    sm_100 -> sm_100a; suffixes limits the feature letter."""
    arch = None
    if isinstance(value, str):
        m = _ARCH_RE.fullmatch(value.strip())
        if m and (suffixes is None or m.group(2).lower() in suffixes):
            arch = f"sm_{int(m.group(1))}{m.group(2).lower()}"
    if arch is None:
        if error is not None:
            raise error(f"not an sm architecture name: {value!r}")
        return None
    return ARCH_ALIAS.get(arch, arch) if alias else arch


# sm_100a, sm_103a and sm_120a encode 8 bits but fault from UR80.
_UR_MAX = {"sm_100a": 79, "sm_103a": 79, "sm_120a": 79}


def ur_max_index(arch) -> int:
    """The highest usable uniform register index of ``arch``, 62 for an unknown one."""
    canon = canonical_arch(arch, alias=True)
    if canon and canon.endswith("f"):
        canon = ARCH_ALIAS.get(canon[:-1], canon)
    return _UR_MAX.get(canon, 62)


#: Warp slots per SM (maxThreadsPerMultiprocessor / 32), keyed by the sm_NN digits, as a cubin header
#: gives them (120 for sm_120a). kerneltools' register budget (sassedit/regbudget.py) and
#: KernelScope's occupancy model (lineinfo_split/occupancy.py, which says which entries a device
#: corroborated) read it. ktime's register policy (ktime/regcount.py ``_SM_WARPS``) keeps its own
#: copy of its arches until a later change, and KernelScope's test_occupancy.py pins that copy
#: to this table. The values are the CUDA C Programming Guide's table. Arches outside the fleet keep their entries.
WARP_SLOTS = {70: 64, 72: 64, 75: 32, 80: 64, 86: 48, 87: 48, 89: 48, 90: 64,
              100: 64, 101: 64, 103: 64, 120: 48, 121: 48}


def arch_accepts(gpu_arch, cubin_arch) -> bool:
    """Can silicon ``gpu_arch`` load a cubin built for ``cubin_arch``?

    Forward-only within a major, and an ``a`` cubin needs exactly that silicon. This matches the
    worker (``kernelbox._run_gpu._check_cubin_arch``) and ``webui/boundary.js`` ``archAccepts``
    (KernelScope's ``tests/test_arch_spelling_parity.py``). Unknown names never accept."""
    def parts(value):
        arch = canonical_arch(value)
        if arch is None:
            return None, ""
        number = arch[3:]
        major, letter = (number[:-1], number[-1]) if number[-1].isalpha() else (number, "")
        return (major, letter) if 2 <= len(major) <= 3 else (None, "")
    gpu_major, gpu_letter = parts(gpu_arch)
    cubin_major, cubin_letter = parts(cubin_arch)
    if gpu_major is None or cubin_major is None:
        return False
    if cubin_letter:
        return gpu_major == cubin_major and cubin_letter == gpu_letter
    g, c = int(gpu_major), int(cubin_major)
    return g // 10 == c // 10 and c <= g


def sm_token(value, *, suffixes: Optional[str] = None,
             error: Type[Exception] = ValueError) -> str:
    """The oracle/corpus spelling: sm_90a -> SM90a; ``error`` for a non-arch."""
    return "SM" + canonical_arch(value, suffixes=suffixes, error=error)[3:]


def locality_capable(value) -> Optional[bool]:
    """True for a LOCALITY_ARCHES chip in any spelling, False for another arch, None for a non-arch
    (unknown is not no)."""
    if not isinstance(value, str):
        return None
    m = _ARCH_RE.fullmatch(value.strip())
    if not m:
        return None
    return f"sm_{int(m.group(1))}a" in LOCALITY_ARCHES


def locality_refusal(value, *, gpu: Optional[str] = None) -> Optional[str]:
    """The one sentence for die-side placement asked of a GPU with one locality domain, or None."""
    if locality_capable(value) is not False:
        return None
    arch = canonical_arch(value) or value
    what = f"{gpu} ({arch})" if gpu else arch
    return (f"{what} has one locality domain, so nothing can be placed on a die side: only "
            f"{', '.join(LOCALITY_ARCHES[:-1])} and {LOCALITY_ARCHES[-1]} GPUs "
            "(B200, B300) have two")


def l2_sides(value) -> Optional[bool]:
    """True for an L2_SIDE_ARCHES chip, False for another arch, None for a non-arch."""
    if not isinstance(value, str):
        return None
    m = _ARCH_RE.fullmatch(value.strip())
    if not m:
        return None
    return f"sm_{int(m.group(1))}a" in L2_SIDE_ARCHES


def l2_sides_refusal(value, *, gpu: Optional[str] = None) -> Optional[str]:
    """The sentence for page_side / side_hash on a GPU without two L2 sides, or None."""
    if l2_sides(value) is not False:
        return None
    arch = canonical_arch(value) or value
    what = f"{gpu} ({arch})" if gpu else arch
    return (f"{what} has no second L2 side to measure: page_side and "
            f"side_hash need one of {', '.join(L2_SIDE_ARCHES[:-1])} or "
            f"{L2_SIDE_ARCHES[-1]} (H100/H200/GH200, B200, B300)")


def known_side_hash(device_name, total_mem_bytes=None) -> Optional[dict]:
    """The KNOWN_SIDE_HASHES row for this board by exact device name (and memory range when given),
    or None."""
    if not isinstance(device_name, str):
        return None
    name = device_name.strip()
    for row in KNOWN_SIDE_HASHES:
        if row["device_name"] != name:
            continue
        rng = row.get("mem_gib")
        if rng is not None:
            if not isinstance(total_mem_bytes, int) or total_mem_bytes <= 0:
                continue
            gib = total_mem_bytes / float(1 << 30)
            if not (rng[0] <= gib <= rng[1]):
                continue
        return dict(row)
    return None


def device_sm_arch(name: str, major: int, minor: int) -> str:
    """A device name and compute capability -> the cubin target. Capabilities lack the ``a``
    suffix, so the name picks the arch-specific target for the parts that have one."""
    text = (name or "").upper()
    cap = f"{int(major)}{int(minor)}"
    if int(major) == 9 and int(minor) == 0:
        if any(token in text for token in ("H100", "H200", "H800", "H20")):
            return "sm_90a"
    if int(major) == 10 and int(minor) == 0:
        if any(token in text for token in ("B100", "B200", "GB200")):
            return "sm_100a"
    if int(major) == 10 and int(minor) == 3:
        if any(token in text for token in ("B300", "GB300")):
            return "sm_103a"
    if int(major) == 12 and int(minor) == 0:
        if any(token in text for token in ("RTX", "PRO", "BLACKWELL")):
            return "sm_120a"
    return f"sm_{cap}"
