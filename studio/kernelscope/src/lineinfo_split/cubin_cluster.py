"""Give a dispatched cubin compile-time cluster dims (docs/IMPORT_BINARY.md §8.7).

A CuTe DSL cluster is a runtime launch attribute the cubin lacks, and the KernelBox worker
launches a cluster only when the cubin requires one, so a captured launch with a cluster appends
``EIATTR_EXPLICIT_CLUSTER`` (0x3e) and ``EIATTR_CTA_PER_CLUSTER`` (0x3d, x y z) to the kernel's
``.nv.info`` section, moved to the file's end; the SASS is untouched (proven on the host and B200).

The tool of record is ``cuda-edit cluster-dims`` (it also edits the Mercury copy
``.nv.merc.nv.info.<kernel>``, as nvcc does); without it the serve refuses ``cluster_inject``.
:func:`oracle_inject` stays as the tests' oracle. :func:`check_injected` gates the output byte
for byte before dispatch; nothing goes out on the editor's word. Every copy decides: matching
dims in every copy dispatch the input as is, other dims refuse. :class:`ClusterError` codes:
``cluster_conflict``, ``cluster_grid`` (grid not a multiple), ``bad_cluster``, ``cluster_inject``.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

from rsi_core.elf_sections import Section, sections as elf_sections

EIATTR_CTA_PER_CLUSTER = 0x3D
EIATTR_EXPLICIT_CLUSTER = 0x3E
_EIFMT_NVAL = 0x01          # a record with no value (a 2-byte zero pad)
_EIFMT_SVAL = 0x04          # a record with a u16 size and that many bytes
MAX_CLUSTER_CTAS = 16       # CUDA's non-portable ceiling; the worker opts in
_CUDA_EDIT_TIMEOUT_S = 60
_CLUSTER_LINE = re.compile(r"^cluster-dims@1 (\{.*\})\s*$", re.M)


class ClusterError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# -- the ELF, read with the standard library
def _sections(b: bytes) -> Dict[str, Tuple[int, Section]]:
    """``{name: (index, header)}``; a repeated name keeps its last section. The table must be
    plain (64-byte entries and a plain count), as the driver reads the table it launches."""
    try:
        table = elf_sections(b, plain=True)
    except ValueError as e:
        raise ClusterError("cluster_inject",
                           f"the cubin's section table does not read: {e}") from None
    return {h.name: (i, h) for i, h in enumerate(table)}


def nvinfo_records(data: bytes) -> List[Tuple[int, int, bytes]]:
    """The format, attribute and payload of each record in an info section."""
    out, i = [], 0
    while i + 4 <= len(data):
        fmt, attr = data[i], data[i + 1]
        if fmt == _EIFMT_SVAL:
            size, = struct.unpack_from("<H", data, i + 2)
            out.append((fmt, attr, data[i + 4:i + 4 + size]))
            i += 4 + size
        else:
            out.append((fmt, attr, data[i + 2:i + 4]))
            i += 4
    return out


_MERC = ".nv.merc.nv.info."


def _info(b: bytes, kernel: str, prefix: str = ".nv.info.") -> bytes:
    return _info_bytes(b, _sections(b), prefix + kernel)


def _info_bytes(b: bytes, sections, name: str) -> bytes:
    ent = sections.get(name)
    if ent is None:
        raise ClusterError("cluster_inject", f"the cubin has no {name} section")
    h = ent[1]
    return bytes(b[h.offset:h.offset + h.size])


def declared_clusters(cubin: bytes, kernel: str,
                      prefix: str = ".nv.info.") -> List[List[int]]:
    """Every distinct ``CTA_PER_CLUSTER`` in one copy of ``kernel``'s info section (well-formed:
    at most one). A record that is not a 12-byte SVAL refuses ``corrupt_nv_info``, as cuda-edit does."""
    return _declared(nvinfo_records(_info(cubin, kernel, prefix)), prefix + kernel)


def _declared(records, name: str) -> List[List[int]]:
    out: List[List[int]] = []
    for fmt, attr, val in records:
        if attr != EIATTR_CTA_PER_CLUSTER:
            continue
        if fmt != _EIFMT_SVAL or len(val) != 12:
            raise ClusterError("corrupt_nv_info",
                               f"{name}: EIATTR_CTA_PER_CLUSTER is "
                               "not a 12-byte SVAL")
        v = list(struct.unpack_from("<III", val))
        if v not in out:
            out.append(v)
    return out


def required_cluster(cubin: bytes, kernel: str,
                     prefix: str = ".nv.info.") -> Optional[List[int]]:
    for fmt, attr, val in nvinfo_records(_info(cubin, kernel, prefix)):
        if attr == EIATTR_CTA_PER_CLUSTER and fmt == _EIFMT_SVAL \
                and len(val) >= 12:
            return list(struct.unpack_from("<III", val))
    return None


def explicit_cluster(cubin: bytes, kernel: str,
                     prefix: str = ".nv.info.") -> bool:
    return any(attr == EIATTR_EXPLICIT_CLUSTER
               for _f, attr, _v in nvinfo_records(_info(cubin, kernel, prefix)))


def has_mercury_info(cubin: bytes, kernel: str) -> bool:
    return (_MERC + kernel) in _sections(cubin)


def _copies(cubin: bytes, kernel: str) -> List[str]:
    """Prefixes of every copy of ``kernel``'s info section: primary, plus Mercury when present."""
    return [".nv.info."] + ([_MERC] if has_mercury_info(cubin, kernel)
                            else [])


def text_sections(cubin: bytes) -> Dict[str, bytes]:
    secs = _sections(cubin)
    return {n: bytes(cubin[h.offset:h.offset + h.size]) for n, (_i, h) in secs.items()
            if n.startswith(".text.")}


# -- the edit
def oracle_inject(cubin: bytes, kernel: str, dims,
                  prefix: str = ".nv.info.") -> bytes:
    """The tests' oracle, never the dispatch path: the spike's edit of one copy (``prefix``),
    moving its data plus the two records to the 4-aligned file end and re-pointing its header."""
    b = bytearray(cubin)
    secs = _sections(bytes(b))
    ent = secs.get(prefix + kernel)
    if ent is None:
        raise ClusterError("cluster_inject", f"no {prefix} for {kernel!r}")
    h = ent[1]
    data = bytes(b[h.offset:h.offset + h.size])
    recs = (struct.pack("<BBH", _EIFMT_NVAL, EIATTR_EXPLICIT_CLUSTER, 0)
            + struct.pack("<BBH3I", _EIFMT_SVAL, EIATTR_CTA_PER_CLUSTER, 12,
                          *[int(x) for x in dims]))
    new = data + recs
    off = (len(b) + 3) // 4 * 4
    b += b"\0" * (off - len(b)) + new
    struct.pack_into("<QQ", b, h.header + 0x18, off, len(new))    # sh_offset, sh_size
    return bytes(b)


_HAS_CLUSTER: Dict[tuple, bool] = {}       # (cuda-edit, its stat key) -> answer


def _cuda_edit_has_cluster_dims(exe: str) -> bool:
    from .statkey import stat_key
    key = (exe, stat_key(exe))
    if key in _HAS_CLUSTER:
        return _HAS_CLUSTER[key]
    try:
        p = subprocess.run([exe], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False                    # not kept: the next call asks again
    out = "cluster-dims" in (p.stdout or "") + (p.stderr or "")
    if key[1] is not None and stat_key(exe) == key[1]:
        _HAS_CLUSTER[key] = out
    return out


def _cuda_edit() -> Optional[str]:
    try:
        from ._extern import cuda_edit_path
        exe = cuda_edit_path()
    except Exception:                     # noqa: BLE001 - unresolved: no tool
        return None
    return exe if exe and os.path.isfile(exe) else None


def _inject_cuda_edit(exe: str, cubin: bytes, kernel: str, dims) -> bytes:
    with tempfile.TemporaryDirectory(prefix="kscope-cluster-") as d:
        src, dst = os.path.join(d, "in.cubin"), os.path.join(d, "out.cubin")
        with open(src, "wb") as f:
            f.write(cubin)
        try:
            p = subprocess.run([exe, "cluster-dims", src, kernel,
                                *[str(int(x)) for x in dims], dst],
                               capture_output=True, text=True,
                               timeout=_CUDA_EDIT_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ClusterError("cluster_inject",
                               f"cuda-edit cluster-dims did not run: {e}")
        out = (p.stdout or "") + (p.stderr or "")
        if p.returncode != 0:
            m = re.match(r"\s*error:\s*([a-z_]+):\s*(.*)", p.stderr or "",
                         re.S)
            code = m.group(1) if m else "cluster_inject"
            if code not in ("cluster_conflict", "bad_cluster"):
                code = "cluster_inject"
            raise ClusterError(code, "cuda-edit cluster-dims: "
                               + ((m.group(2) if m else out).strip()[:600]))
        m = _CLUSTER_LINE.search(p.stdout or "")
        if not m:
            raise ClusterError("cluster_inject", "cuda-edit cluster-dims "
                               "emitted no cluster-dims@1 line: "
                               + out[-400:])
        rec = json.loads(m.group(1))
        got = rec.get("cluster")
        if got is None or [int(x) for x in got] != [int(x) for x in dims] \
                or rec.get("kernel") != kernel:
            raise ClusterError("cluster_inject",
                               f"cuda-edit cluster-dims reports {rec}, not "
                               f"{kernel!r} with {list(dims)}")
        try:
            with open(dst, "rb") as f:
                return f.read()
        except OSError as e:
            raise ClusterError("cluster_inject",
                               f"cuda-edit cluster-dims wrote no cubin: {e}")


def check_cluster(dims) -> List[int]:
    if not (isinstance(dims, (list, tuple)) and len(dims) == 3
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1
                    for x in dims)):
        raise ClusterError("bad_cluster", "cluster must be [x, y, z] of ints "
                           ">= 1")
    if dims[0] * dims[1] * dims[2] > MAX_CLUSTER_CTAS:
        raise ClusterError("bad_cluster", f"cluster {list(dims)} is over "
                           f"{MAX_CLUSTER_CTAS} CTAs")
    return [int(x) for x in dims]


def cluster_records(dims) -> bytes:
    """The two appended records as cuda-edit writes them (EXPLICIT_CLUSTER, CTA_PER_CLUSTER)."""
    return (struct.pack("<BBH", _EIFMT_NVAL, EIATTR_EXPLICIT_CLUSTER, 0)
            + struct.pack("<BBH3I", _EIFMT_SVAL, EIATTR_CTA_PER_CLUSTER, 12,
                          *[int(x) for x in dims]))


def check_injected(before: bytes, after: bytes, kernel: str, dims) -> None:
    """The artefact check: ``after`` is ``before`` with exactly the injection (§8.7). The copies
    that grow are the primary and Mercury info sections less any already requiring ``dims``;
    every byte of ``before`` is unchanged except those copies' ``sh_offset`` / ``sh_size``; each
    grown copy holds its old data plus :func:`cluster_records` in the appended bytes, which hold
    nothing else but padding (nothing appended when nothing grows)."""
    dims = [int(x) for x in dims]
    secs0 = _sections(before)
    if ".nv.info." + kernel not in secs0:
        raise ClusterError("cluster_inject", f"the cubin has no .nv.info."
                           f"{kernel} section")
    names = [pre + kernel for pre in _copies(before, kernel)
             if required_cluster(before, kernel, pre) != dims]
    if len(after) < len(before):
        raise ClusterError("cluster_inject", "the edited cubin is shorter "
                           "than the one it was made from")
    free = sorted((secs0[n][1].header + 0x18, secs0[n][1].header + 0x28) for n in names)
    at = 0
    for lo, hi in free + [(len(before), len(before))]:
        if before[at:lo] != after[at:lo]:
            raise ClusterError("cluster_inject", "the edit changed bytes "
                               "outside the kernel's info section(s); "
                               "refusing to dispatch it")
        at = hi
    secs1 = _sections(after)
    tail = bytearray(after[len(before):])
    want = cluster_records(dims)
    for n in names:
        h0, (i1, h1) = secs0[n][1], secs1.get(n, (None, None))
        if i1 != secs0[n][0]:
            raise ClusterError("cluster_inject", f"the edit moved {n}")
        old = bytes(before[h0.offset:h0.offset + h0.size])
        new = bytes(after[h1.offset:h1.offset + h1.size])
        if new != old + want:
            got = required_cluster(after, kernel, n[:-len(kernel)])
            raise ClusterError("cluster_inject",
                               f"the edited cubin's {n} is not its data plus "
                               f"the two cluster records for {dims} "
                               f"(it requires cluster {got})")
        if h1.offset < len(before):
            raise ClusterError("cluster_inject", f"the edited {n} is not in "
                               "the bytes appended to the cubin")
        lo = h1.offset - len(before)
        tail[lo:lo + h1.size] = bytes(h1.size)
    if any(tail) or (not names and len(after) != len(before)):
        raise ClusterError("cluster_inject", "the edit appended bytes that are "
                           "not the kernel's info section(s)")


def _cluster_copies(cubin: bytes, kernel: str):
    """The required shape in each copy and whether the kernel needs a cluster at launch."""
    sections = _sections(cubin)
    names = [".nv.info." + kernel]
    if _MERC + kernel in sections:
        names.append(_MERC + kernel)
    have = {}
    explicit = False
    for name in names:
        records = nvinfo_records(_info_bytes(cubin, sections, name))
        explicit |= any(a == EIATTR_EXPLICIT_CLUSTER for _, a, _ in records)
        seen = _declared(records, name)
        if len(seen) > 1:
            raise ClusterError("cluster_conflict", f"{name} declares clusters {seen}")
        have[name] = seen[0] if seen else None
    return have, explicit


def _check_grid(dims, grid):
    if grid is not None:
        for ax, (g, c) in enumerate(zip(grid, dims)):
            if isinstance(g, int) and g % c:
                raise ClusterError(
                    "cluster_grid", f"grid {list(grid)} is not a multiple of "
                    f"the cluster {dims} on axis {'xyz'[ax]}")


def compiled_cluster(cubin: bytes, kernel: str, grid=None) -> Optional[List[int]]:
    """A fixed launch has to work without editing either copy of the kernel."""
    have, explicit = _cluster_copies(cubin, kernel)
    dims = next(iter(have.values()))
    if any(other != dims for other in have.values()):
        raise ClusterError("cluster_conflict", f"cluster declarations disagree: {have}")
    if dims is None:
        if explicit:
            raise ClusterError("bad_cluster", f"{kernel!r} needs a cluster shape at launch. "
                               "Compile it with a fixed __cluster_dims__(x, y, z).")
        return None
    dims = check_cluster(dims)
    _check_grid(dims, grid)
    return dims


def _conflict_words(kernel: str, compiled: List[int], asked: List[int]) -> str:
    """What a person reads when the kernel is compiled for another cluster than the launch asks for.
    Doubled brackets are the usual cause: ``__cluster_dims__((2, 1, 1))`` is one argument, whose value
    by C's comma operator is its last number, so nvcc compiles the kernel for cluster [1, 1, 1]."""
    x, y, z = asked
    words = (f"{kernel!r} is compiled for cluster {compiled} and the launch asks for {asked}. Make them "
             f"the same: set the plan's cluster to {compiled}, or compile its source with "
             f"__cluster_dims__({x}, {y}, {z}).")
    if compiled == [z, 1, 1]:
        words += (f" In the source, __cluster_dims__(({x}, {y}, {z})) with doubled brackets is one "
                  f"argument and compiles as __cluster_dims__({z}).")
    return words


def for_dispatch(cubin: bytes, kernel: str, dims, grid=None
                 ) -> Tuple[bytes, Optional[dict]]:
    """The bytes to dispatch -> ``(bytes, info)``; ``info`` None when the cubin already requires
    exactly ``dims``, else ``{"cluster", "by", "sha256"}``."""
    import hashlib
    dims = check_cluster(dims)
    _check_grid(dims, grid)
    have, _ = _cluster_copies(cubin, kernel)
    compiled = [required for required in have.values() if required is not None]
    if any(required != compiled[0] for required in compiled):
        # no plan can match both copies, so the refusal names them and not a shape to set
        raise ClusterError("cluster_conflict", f"cluster declarations disagree: {have}")
    if compiled and compiled[0] != dims:
        raise ClusterError("cluster_conflict", _conflict_words(kernel, compiled[0], dims))
    if all(required == dims for required in have.values()):
        return cubin, None
    exe = _cuda_edit()
    if exe is None or not _cuda_edit_has_cluster_dims(exe):
        raise ClusterError(
            "cluster_inject",
            "this serve's cuda-edit " + (f"({exe}) has no cluster-dims "
                                         "subcommand" if exe else
                                         "cannot be found")
            + ", which a launch with cluster dims needs: its operator "
            "must rebuild cudaparsers "
            "(cargo build --release) or point CUDA_EDIT at one that has it")
    out, by = _inject_cuda_edit(exe, cubin, kernel, dims), "cuda-edit"
    check_injected(cubin, out, kernel, dims)
    return out, {"cluster": dims, "by": by,
                 "sha256": hashlib.sha256(out).hexdigest()}


__all__ = ["ClusterError", "for_dispatch", "required_cluster",
           "nvinfo_records", "declared_clusters", "compiled_cluster",
           "explicit_cluster", "check_injected", "cluster_records",
           "text_sections",
           "check_cluster", "oracle_inject", "has_mercury_info"]
