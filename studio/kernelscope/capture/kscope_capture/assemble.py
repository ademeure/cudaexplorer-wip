"""Turn one fresh DSL build into an import bundle (contract §3, §4).

Every hook ends here with the cubin and what the DSL knows; this adds the line table's files,
read at build time (site/dist-packages files and the CUDA toolkit's headers ship as library files,
with package-relative and include-relative paths), the kernels' ``KPARAM_INFO`` layouts, block, cluster and static smem, the suffixed arch,
and the PTX when the DSL gave none. An unreadable or oversized file ships as a one-line
placeholder saying why, so the bundle still validates and the SASS still shows.
"""
from __future__ import annotations

import datetime
import linecache
import os
import platform
import re
from typing import Any, Iterable, Mapping

from . import bundle as B
from . import cubin as C

_LIB_DIRS = ("site-packages", "dist-packages")
_SECRETISH = re.compile(r"TOKEN|SECRET|PASS|KEY|AUTH|CRED|COOKIE", re.I)


def placeholder(origin: str, why: str) -> str:
    return (f"# kscope_capture: {origin} was not shipped: {why}.\n"
            "# Line numbers for this file have no text to show.\n")


def _is_library(origin: str) -> bool:
    parts = origin.split("/")
    return any(p in _LIB_DIRS for p in parts[:-1]) or bool(B.TOOLKIT_INCLUDE.search(origin))


def read_source(origin: str) -> tuple[str | None, str | None]:
    """``(text, None)`` or ``(None, why)``: the disk, then ``linecache`` (notebook cells)."""
    try:
        with open(origin, "rb") as fh:
            data = fh.read(B.MAX_SOURCE_BYTES + 1)
    except OSError as e:
        lines = linecache.getlines(origin)
        if lines:
            return "".join(lines), None
        return None, f"it could not be read ({e.strerror or type(e).__name__})"
    if len(data) > B.MAX_SOURCE_BYTES:
        return None, f"it is over the {B.MAX_SOURCE_BYTES >> 20} MiB per-file cap"
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, "it is not UTF-8 text"


def read_relative(origin: str, roots: Iterable[str]) -> tuple[str | None, str | None]:
    """A relative line-table path, as a build that keeps the paths it writes relative names its files, read from the
    one ``roots`` folder (``push --src-root``) that holds it: the line table does not say what the path is relative to,
    so the pusher names the folders, and a path two of them hold with different text is refused, never a guess. A
    path that leads out of every named folder (through ``..`` or a link) is refused too, so a person never reads
    another file's text as the kernel's source."""
    roots = list(roots)
    if not roots:
        return None, "it is a relative path, and no --src-root names the folder it is relative to"
    tops = [os.path.realpath(r) for r in roots]
    held = [r for r in roots if os.path.isfile(os.path.join(r, origin))]
    inside = [r for r in held
              if any(os.path.commonpath([os.path.realpath(os.path.join(r, origin)), t]) == t for t in tops)]
    if held and not inside:
        return None, ("it leads out of the --src-root folders (through .. or a link) to "
                      + os.path.realpath(os.path.join(held[0], origin)) + ", which none of them holds")
    found = {r: read_source(os.path.join(r, origin)) for r in inside}
    if not found:
        return None, "no --src-root folder holds it (" + ", ".join(roots) + ")"
    if len(set(found.values())) > 1:
        return None, "the --src-root folders " + " and ".join(found) + " hold different files under this path"
    return next(iter(found.values()))


def source_for(path: str, named: Iterable[str]) -> tuple[str | None, str | None]:
    """The line-table path that a ``push --source`` file (``path``, absolute) stands in for, or why none: the same path,
    else the one relative path that ``path`` ends in, else the one path with its file name. Two that fit alike are
    refused, never a guess: taking the first by file name shipped one file's text as another's."""
    named = list(named)
    fits = ([n for n in named if n == path]
            or [n for n in named if not os.path.isabs(n) and path.endswith(os.sep + os.path.normpath(n))]
            or [n for n in named if os.path.basename(n) == os.path.basename(path)])
    if len(fits) == 1:
        return fits[0], None
    if not fits:
        return None, "the cubin's line table names no such file"
    return None, ("the cubin's line table names more than one file it may be (" + ", ".join(sorted(fits)) +
                  "), so give a path that ends in its line-table spelling")


def line_table_sources(cubin: bytes, overrides: Mapping[str, str] | None = None, roots: Iterable[str] = ()
                       ) -> tuple[dict, dict, list[str]]:
    """The line table's files -> ``(sources {origin: text}, library {origin: (display, text)},
    notes)``; ``overrides`` gives an origin's text directly (``push --source``), and a relative
    origin is read under ``roots`` (``push --src-root``, read_relative)."""
    overrides = dict(overrides or {})
    sources: dict[str, str] = {}
    library: dict[str, tuple[str, str]] = {}
    notes: list[str] = []
    lib_total = 0
    for origin in sorted(B.line_table_files(cubin)):
        if origin in overrides:
            text, why = overrides.pop(origin), None
        elif origin.startswith("/"):
            text, why = read_source(origin)
        else:
            text, why = read_relative(origin, roots)
        if _is_library(origin):
            display = B.library_display_path(origin)
            if text is not None:
                n = len(text.encode())
                if len(library) >= B.MAX_LIBRARY_FILES or lib_total + n > B.MAX_LIBRARY_BYTES:
                    text, why = None, (f"the library files are over the {B.MAX_LIBRARY_FILES}"
                                       f"-file / {B.MAX_LIBRARY_BYTES >> 20} MiB cap")
            if text is None:
                text = placeholder(display, why)
                notes.append(f"{display}: {why}")
            lib_total += len(text.encode())
            library[origin] = (display, text)
        else:
            if text is not None and len(sources) >= B.MAX_SOURCES:
                text, why = None, f"the bundle already has {B.MAX_SOURCES} user files"
            if text is None:
                text = placeholder(origin, why)
                notes.append(f"{origin}: {why}")
            sources[origin] = text
    if overrides:
        notes.append("--source file(s) the line table does not name, left out: "
                     + ", ".join(sorted(overrides)))
    return sources, library, notes


def params_from_spec(spec: list[dict] | None, kparams: list[tuple]) -> list[dict]:
    """Lay a DSL spec over ``KPARAM_INFO`` (offsets and sizes from the cubin); a mismatched spec
    gives plain ``bytes`` params, never a guess."""
    raw = [{"kind": "bytes", "offset": off, "bytes": size} for _, off, size in kparams]
    if not spec or len(spec) != len(kparams):
        return raw
    out = []
    for s, (_, off, size) in zip(spec, kparams):
        want = s.get("bytes") or _abi_size(s)
        if want is not None and want != size:
            return raw
        out.append({**s, "offset": off, "bytes": size})
    return out


_SIZES = {4: ("i32", "u32", "fp32", "int32", "uint32", "float32"),
          8: ("i64", "u64", "fp64", "int64", "uint64", "float64")}


def _abi_size(p: Mapping) -> int | None:
    """The size a param of this kind must have, when it is certain."""
    if p.get("kind") == "ptr":
        return 8
    if p.get("kind") == "tensormap":
        return 128
    if p.get("kind") == "scalar":
        for n, elems in _SIZES.items():
            if p.get("elem") in elems:
                return n
    return None


def producer_env(prefixes: Iterable[str]) -> dict[str, str]:
    """The DSL's own environment knobs, never anything that looks secret."""
    return {k: v for k, v in sorted(os.environ.items())
            if any(k.startswith(p) for p in prefixes) and not _SECRETISH.search(k)}


def json_safe(v: Any, depth: int = 0) -> Any:
    if depth > 6:
        return repr(v)[:200]
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else repr(v)
    if isinstance(v, Mapping):
        return {str(k): json_safe(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [json_safe(x, depth + 1) for x in v]
    return repr(v)[:200]


def build(*, cubin: bytes, dsl: str, version: str, subject: str,
          kernel_meta: Mapping[str, Mapping] | None = None,
          ptx: str | None = None, ir: Iterable[tuple[str, str, str]] = (),
          options: Mapping | None = None, env_prefixes: Iterable[str] = (),
          source_overrides: Mapping[str, str] | None = None, source_roots: Iterable[str] = (),
          capture: str | None = None) -> tuple[dict[str, bytes], list[str]]:
    """Build and validate the bundle -> ``({path: bytes}, notes)``. ``kernel_meta``: ``{symbol:
    {name?, block?, cluster?, smem_dynamic?, spec?}}``; the cubin's own facts win."""
    from . import __version__
    facts = C.kernels(cubin)
    if not facts:
        raise B.BundleError("bad_cubin", "the cubin has no entry kernels")
    if ptx is None:
        ptx = C.ptx_text(cubin)
    kernel_meta = kernel_meta or {}
    kernels = []
    for sym in sorted(facts):
        f, meta = facts[sym], dict(kernel_meta.get(sym, {}))
        k: dict[str, Any] = {"symbol": sym}
        if meta.get("name"):
            k["name"] = meta["name"]
        k["block"] = f["block"] or meta.get("block")
        k["cluster"] = f["cluster"] or meta.get("cluster")
        k["smem_static"] = f["smem_static"]
        if meta.get("smem_dynamic") is not None:
            k["smem_dynamic"] = int(meta["smem_dynamic"])
        k["params"] = params_from_spec(meta.get("spec"), f["params"])
        for p in k["params"]:
            for key in ("buffer_bytes",):
                if key in p and p[key] is None:
                    del p[key]
        kernels.append({key: v for key, v in k.items() if v is not None})
    sources, library, notes = line_table_sources(cubin, source_overrides, source_roots)
    producer = {"dsl": dsl, "version": version,
                "capture": capture or f"kscope_capture {__version__}",
                "host": platform.node() or "unknown",
                "captured_at": datetime.datetime.now(datetime.timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%SZ")}
    if options:
        producer["options"] = json_safe(dict(options))
    env = producer_env(env_prefixes)
    if env:
        producer["env"] = env
    files = B.make_bundle_files(
        cubin=cubin, arch=C.arch(cubin, ptx), subject=subject, producer=producer,
        kernels=kernels, sources=sources, library=library or None, ptx=ptx,
        ir=[(s, d, t) for s, d, t in ir if t])
    return files, notes


#: what differs between the processes of one run for one build (the ranks under torchrun, a fork): the producer's
#: capture time, computer and environment, and how each process came by the build (Triton's cache, cuTile's temp-folder
#: poll). sinks.TarSink leaves them out when it tells its own file from another program's.
PER_PROCESS_PRODUCER = ("captured_at", "host", "env")
PER_PROCESS_OPTIONS = ("cache_hit", "captured_by")


def build_identity(manifest: Mapping) -> dict:
    """A bundle's ``bundle.json`` without its launch and without what differs between the processes of one run
    (PER_PROCESS_PRODUCER, PER_PROCESS_OPTIONS), so two ranks that captured one build give the same one."""
    m = {k: v for k, v in manifest.items() if k != "launch"}
    producer = {k: v for k, v in (m.get("producer") or {}).items() if k not in PER_PROCESS_PRODUCER}
    if isinstance(producer.get("options"), Mapping):
        producer["options"] = {k: v for k, v in producer["options"].items() if k not in PER_PROCESS_OPTIONS}
    m["producer"] = producer
    return m


_SUBJECT_BAD = re.compile(r"[^A-Za-z0-9_.\-]")
SUBJECT_MAX = 123                    # the serve names an import imp__<subject>, and a name has at most 128 characters


def subject(dsl: str, name: str, suffix: str | None = None) -> str:
    """``<dsl>.<kernel name>[.<suffix>]``, as the web page's Import dialog names loose files (cubinimport.js subjectFor).
    A character outside ``[A-Za-z0-9_.-]`` becomes ``_``, and a name over SUBJECT_MAX characters is cut. Either way the
    subject ends in an FNV-1a hash of the whole name, so two names that come out alike stay two kernels."""
    suffix = suffix if suffix is not None else os.environ.get("KSCOPE_SUBJECT_SUFFIX")
    whole = f"{dsl}.{name}" + (f".{suffix}" if suffix else "")
    clean = _SUBJECT_BAD.sub("_", whole)
    if clean == whole and len(whole) <= SUBJECT_MAX:
        return whole
    h, units = 0x811C9DC5, whole.encode("utf-16-le")
    for i in range(0, len(units), 2):
        h = ((h ^ int.from_bytes(units[i:i + 2], "little")) * 0x01000193) & 0xFFFFFFFF
    return f"{clean[:SUBJECT_MAX - 9]}_{h:08x}"
