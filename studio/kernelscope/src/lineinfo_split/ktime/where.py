"""Where a SASS row came from: its source file, line and inline chain, from the cubin's line
table (``nvdisasm -gi``, read once), for the rows a refusal or warning names; never for
planning. ``source_map`` returns ``{pc: Where}``; a row without a line-table entry is absent.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["Where", "source_map", "words", "at_user_lines", "UserSite", "user_site", "line_words",
           "NO_USER_LINE", "LINE_TABLE_LABEL"]

# The source lines are optional, so their -gi pass runs under bounds far below a build's: 1 GiB
# (or 32 MB per MiB of input) and 30 s (plus 10 s per MiB). A healthy -gi stays under 100 MB;
# a melting one reaches 1 GiB in about 6 s, where the default bound took 47 s and 8 GB.
COURTESY_VCAP_MB = 1024
COURTESY_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class Where:
    file: Optional[str]  # basename of the innermost frame
    line: Optional[int]
    # ((file, line), ...) deepest first; () without inlining.
    chain: Tuple[Tuple[str, int], ...] = ()
    # The line is the split source's and the user's own source has none for it.
    split_only: bool = False

    def words(self) -> str:
        return words(self)

    def record(self) -> dict:
        return {"file": self.file, "line": self.line,
                "chain": [[f, ln] for f, ln in self.chain]}


def words(w: Optional[Where]) -> str:
    """``kernel.cu:310`` or ``kernel.cu:310 (inlined: cp.h:12 < kernel.cu:310)``; empty without
    a line."""
    if w is None or w.line is None:
        return ""
    head = f"{w.file}:{w.line}" if w.file else f"line {w.line}"
    if getattr(w, "split_only", False):
        head += NO_USER_LINE
    if len(w.chain) > 1:
        outer = " < ".join(f"{f}:{ln}" for f, ln in w.chain[1:])
        return f"{head} (inlined from {outer})"
    return head


# What a row's words add when its line is the split source's only (glue, a synthetic part).
NO_USER_LINE = " (the split source's line: no line of yours)"
# What a line-table line shown beside the author's line adds: it numbers the compiled copy.
LINE_TABLE_LABEL = " [the compiled split copy's line table, not your file's line]"


def at_user_lines(w: Optional[Where], line_of) -> Tuple[Optional[Where], bool]:
    """``(w at the user's own lines, unmapped)``: every frame's split-source line through
    ``line_of(file, line)``; a frame it cannot map keeps the line table's, and ``unmapped`` is
    True when that is the row's own frame. A raising resolver counts as one that cannot say."""
    if w is None or line_of is None:
        return w, False

    def one(f, ln):
        try:
            got = line_of(f, ln)
        except Exception:  # noqa: BLE001
            got = None
        return (ln, True) if got is None else (int(got), False)
    line, missing = one(w.file, w.line) if w.line is not None else (None, False)
    chain = tuple((f, one(f, ln)[0]) for f, ln in w.chain)
    from dataclasses import replace
    return replace(w, line=line, chain=chain, split_only=missing), missing


@dataclass(frozen=True)
class UserSite:
    """Where a row sits in the user's own source (``user_site``)."""
    file: Optional[str]
    line: Optional[int]
    # the line table's line of ``file``: the split copy's in a serve capture
    table_line: Optional[int]
    # the header frame the row was inlined from, when ``file:line`` is its call site rather
    # than the row's own frame: ``{"file", "line"}``, or ``{"file", "split_line"}`` when
    # ``line_of`` cannot place the header's line; None otherwise
    inlined_from: Optional[dict]
    # ``line_of`` could not place ``table_line``: ``line`` is None
    unmapped: bool


def user_site(w: Optional[Where], line_of) -> Optional[UserSite]:
    """The row's place in the user's own files, or None without a line.

    A row inlined from a file outside the user's project (``__shfl_down_sync`` from CUDA's
    ``sm_30_intrinsics.hpp``) sits at its nearest call site in a project file, and
    ``inlined_from`` keeps the header's frame (its line 439 was named as a line of the
    user's 34-line file). With no such call site, or a ``line_of`` without
    ``in_project(file)`` (``provenance.line_resolver`` has one), the row's own frame stands, so
    ``file`` names the header. A frame of a project file stays the row's even when ``line_of``
    cannot place it (two project files share its basename): its line-table line is the split
    copy's, so ``unmapped`` says so. Every line goes through ``line_of`` as ``at_user_lines``
    maps it."""
    if w is None or w.line is None:
        return None
    frames = [(f, ln) for f, ln in w.chain if ln is not None] or [(w.file, w.line)]
    in_project = getattr(line_of, "in_project", None)
    pick = 0
    if callable(in_project) and not _project(in_project, frames[0][0]):
        pick = next((i for i, (f, _ln) in enumerate(frames) if _project(in_project, f)), 0)
    file, table_line = frames[pick]
    got = _placed(line_of, file, table_line)
    inlined_from = None
    if pick:
        hf, hl = frames[0]
        hgot = _placed(line_of, hf, hl)
        inlined_from = ({"file": str(hf), "line": hgot} if hgot is not None
                        else {"file": str(hf), "split_line": int(hl)})
    return UserSite(file, got, table_line, inlined_from, got is None)


def _placed(line_of, file, line) -> Optional[int]:
    try:
        got = None if line_of is None else line_of(file, line)
    except Exception:  # noqa: BLE001
        got = None
    return None if got is None else int(got)


def line_words(line, file=None, inlined_from=None) -> str:
    """A producer's line in words: ``line 7``, ``line 7 of k.cu``, or ``line 7 of k.cu, inlined
    from sm_30_intrinsics.hpp:439`` (``inlined_from`` the ``{file, line}`` record
    ``serve/ktime_refusals.py:user_producer_lines`` writes). Without a line it is ``inlined
    from sm_30_intrinsics.hpp:439`` when the header is known, else empty."""
    head = "" if line is None else f"line {line}" + (f" of {file}" if file else "")
    if isinstance(inlined_from, dict) and inlined_from.get("file") \
            and inlined_from.get("line") is not None:
        tail = f"inlined from {inlined_from['file']}:{inlined_from['line']}"
        return f"{head}, {tail}" if head else tail
    return head


def _project(in_project, file) -> bool:
    try:
        return file is not None and bool(in_project(file))
    except Exception:  # noqa: BLE001
        return False


def source_map(cubin: bytes, function: str, pcs: Iterable[int],
               workdir: Optional[str] = None, file_key=None) -> Dict[int, Where]:
    """The ``Where`` of each pc of ``function`` the line table names, from one (cached)
    ``nvdisasm -gi``. ``file_key`` names each frame's file from the line table's path (an
    imported artifact's display paths, ``import_artifact.display_key_for``); the default is
    the basename. Any failure answers {}: the lines are a courtesy and must never turn a
    refusal into a crash."""
    want = {int(p) for p in pcs}
    if not want:
        return {}
    path = None
    try:
        from .. import nvtools
        if not nvtools.has_line_table(cubin):
            return {}
        fd, path = tempfile.mkstemp(prefix="ktime_where_", suffix=".cubin",
                                    dir=workdir)
        with os.fdopen(fd, "wb") as fh:
            fh.write(cubin)
        # the -gi pass, for the inline chains: planning reads -g. CUDA 13.4's -gi can grow
        # without bound on a rewritten line table, so this optional pass gives up early, and a
        # cubin it gave up on is not tried again (each capture of a patched cubin paid ~4 s).
        mib = len(cubin) / (1 << 20)
        with nvtools.tighter_bounds(max(COURTESY_VCAP_MB, int(32 * mib)),
                                    COURTESY_TIMEOUT_S + 10 * mib):
            key = nvtools.refusal_key(hashlib.sha256(cubin).hexdigest(),
                                      tuple(nvtools.disasm_flags(inline_info=True)),
                                      *nvtools.nvdisasm_bounds(path))
            if nvtools.refused_before(key):
                return {}
            try:
                insns = nvtools.disasm(path, inline_info=True, only=function, file_key=file_key)
            except nvtools.DisasmError as e:
                nvtools.remember_refusal(key, e.bound)
                raise
        out: Dict[int, Where] = {}
        for ins in insns:
            if ins.func != function or ins.addr not in want or ins.line is None:
                continue
            chain = tuple((str(f), int(ln)) for f, ln in (ins.chain or ()))
            out[ins.addr] = Where(ins.file, int(ins.line), chain)
        return out
    except Exception:  # noqa: BLE001
        return {}
    finally:
        if path is not None:
            try:
                os.unlink(path)
            except OSError:
                pass
