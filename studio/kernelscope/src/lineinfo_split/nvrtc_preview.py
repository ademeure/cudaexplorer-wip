"""The NVRTC preview of a build's split tree: NVRTC's rows on the page before nvcc's (nvrtc_path, "the
preview", says which kernels may take one). It is off unless the serve runs with
KSCOPE_NVRTC_PREVIEW=on (nvrtc_path.PREVIEW_ENV); off, no build makes a Preview.

A build that wants one (pipeline.build_artifact's ``preview``) starts it the moment its first split tree is
written (verify_tree's trial). Its thread compiles the split's main file with the warm NVRTC beside nvcc's
compiles and builds a view of NVRTC's cubin marked ``preview``. It publishes that view only once the original
side's nvcc compile has landed, whose cubin a phase-A run reads and the pending marker hashes. The view is also
``partial``, so the page keeps waiting for nvcc's whole view (webui/livebuild.js), and it leaves out what only
nvcc's compiles give, the original's listing and the PTX, and the liveness flow and the latency model, which
cost as much as the listing and which nvcc's whole view brings (``sections_omitted``). A preview is shown
only until nvcc's whole view is published.

When nvcc's view of the same tree is ready, :meth:`Preview.check` compares the two: the code bytes of every
function, and every pane the page draws from the split, which holds each row's file, line and part. Only the
frames inside toolkit headers may differ, because NVRTC's line table names none of them. nvcc's view carries
the answer (``preview_check``). When it says ``same`` the page joins nvcc's rows in place, with the same text
and lines and nvcc's header frames, and otherwise it loads nvcc's view whole (webui/app.js adoptWhole). A preview that differs turns the kernel's
preview off (nvrtc_path.remember_no_preview), and so does a tree NVRTC could not compile once nvcc's view of
that tree shows that nvcc could: a typo neither compiler takes is the person's, and leaves the preview on. A preview that lands after nvcc's view is dropped, and so is
one whose tree a later trial replaced. Nothing the build keeps comes from NVRTC: the version, the cubin a
run reads and both sides of the proof are nvcc's, as without a preview.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
import uuid
from typing import Callable, Optional

from rsi_core import io as _rio

from . import nvrtc_path, stages

#: what nvcc's whole view brings to a preview it confirms: the original's listing and the PTX, which nvcc's
#: compiles alone make; the liveness flow and the latency model, which cost as much as the listing; and the
#: rows themselves, with the same text and source lines, because NVRTC's line table names no toolkit-header
#: frame (a row's inline_frames, deep_file and deep_line inside cuda_bf16.hpp, say), and nvcc's does
OMITTED = ("orig_insns", "ptx_insns", "flow", "latency")
TAKEN = OMITTED + ("split_insns",)
#: the panes compared besides each function's rows (recompile_persist._PANE_KEYS that come from the split;
#: the library files are the toolkit headers nvcc's line table names, which nvcc's view brings)
_COMPARED = ("files", "parts")
#: NVRTC's cubin of one build's preview, in the build's directory
CUBIN_PREFIX = "split.preview."
NOTE = ("NVRTC PREVIEW: NVRTC compiled the split while nvcc compiles it. nvcc's rows replace these when its "
        "code bytes or rows differ, and every byte the build keeps is nvcc's.")


class Preview:
    """One build's preview. ``make_view(tree, cubin)`` is the build's parts view of a split cubin
    (pipeline._parts_view_artifact) and ``publish(view)`` the build's ``on_parts_view``. NVRTC's cubin
    goes to a file of this build's own in ``build_dir``, so the next build's preview never lists into
    it. It is removed when it is checked or dropped, and at the latest when the build ends
    (:meth:`close`), whatever ended it; only one a crash left waits for a later build to remove it."""

    def __init__(self, src_path: str, build_dir: str, *, arch: str, extra, cancel,
                 make_view: Callable, publish: Callable):
        _remove_left(build_dir)
        self.cubin = os.path.join(build_dir, f"{CUBIN_PREFIX}{uuid.uuid4().hex[:12]}.cubin")
        self.src_path, self.arch, self.extra = src_path, arch, list(extra or [])
        self.cancel, self.make_view, self.publish = cancel, make_view, publish
        self._lock = threading.Lock()
        self._late = False
        self._tree = self._view = None
        # why NVRTC could not compile the tree, and the tree nvcc's view showed (check), which together
        # turn the preview off
        self._failed = self._nvcc_tree = None

    def start(self, tree, split_main: str, spelled: str, original=None) -> None:
        """The first split tree ``tree`` is written, its main file at ``split_main``, which nvcc's
        compile names ``spelled``; ``original`` is the future of the original side's nvcc compile,
        or None when it has ended."""
        self._tree = tree
        threading.Thread(target=contextvars.copy_context().run,
                         args=(self._run, tree, split_main, spelled, original),
                         daemon=True, name="kscope-nvrtc-preview").start()

    def _stopped(self) -> bool:
        return self._late or bool(self.cancel and self.cancel())

    def _run(self, tree, split_main, spelled, original) -> None:
        with contextlib.suppress(Exception):
            self._preview(tree, split_main, spelled, original)
        if self._view is None:
            self._remove_cubin()

    def _preview(self, tree, split_main, spelled, original) -> None:
        t0 = time.monotonic()
        plan, why = nvrtc_path.preview_plan(split_main, spelled, opt="-O3", extra=self.extra)
        if plan is None:
            stages.note(preview=f"none: {why}")
            return
        reply, why = nvrtc_path.compile_preview(plan, self.arch, cancel=self._stopped)
        if reply is None:
            stages.note(preview=f"none: NVRTC did not run ({why})")
            return
        if reply.get("rc") != 0 or not reply.get("is_cubin"):
            first = next((ln for ln in (reply.get("log") or "").splitlines() if ln.strip()), "no cubin")
            with self._lock:
                self._failed = f"NVRTC could not compile it ({first[:200]})"
                compiled = self._nvcc_tree is tree
            if compiled:
                nvrtc_path.remember_no_preview(self.src_path, self._failed)
            return
        _rio.atomic_write_bytes(self.cubin, reply["code"], fsync=False, create_mode=0o600, mkdir=True)
        compile_ms = round((time.monotonic() - t0) * 1000)
        if self._stopped():
            return
        view = self.make_view(tree, self.cubin)
        if not isinstance(view, dict):
            return
        # published only after the original's nvcc compile, whose cubin a phase-A run reads
        if original is not None and original.result().returncode != 0:
            return                          # the original's error is the build's answer
        view.update(partial={"functions": list(view.get("functions") or {}), "sections_omitted": list(TAKEN)},
                    preview={"compiler": "nvrtc", "compile_ms": compile_ms}, notes=[NOTE])
        # published under the lock, so nvcc's check and the build's end come wholly before it, and
        # then it is never published, or wholly after it
        with self._lock:
            if self._late:
                return
            self._view = view
            stages.note(preview=f"shown: NVRTC {compile_ms} ms")
            self.publish(view)

    def stop(self) -> None:
        """nvcc's whole view is about to be published: a preview not yet published stays unpublished."""
        with self._lock:
            self._late = True

    def check(self, tree, art: dict, split_cubin: str) -> None:
        """nvcc's whole view ``art`` of ``tree``, from ``split_cubin``, is ready: say in it whether the
        published preview showed the same, and turn the kernel's preview off when it did not, or when
        NVRTC could not compile the tree nvcc did."""
        with self._lock:
            self._late, self._nvcc_tree = True, tree
            failed = self._failed
        if failed and tree is self._tree:
            nvrtc_path.remember_no_preview(self.src_path, failed)
        if self._view is None:
            return
        try:
            why = ("a later split trial replaced the previewed tree" if tree is not self._tree
                   else difference(self._view, art, self.cubin, split_cubin))
        finally:
            self._remove_cubin()
        art["preview_check"] = {"same": why is None, **({"why": why} if why else {})}
        if tree is not self._tree:
            return
        if why:
            stages.note(preview=f"replaced: {why}")
            nvrtc_path.remember_no_preview(self.src_path, why)

    def close(self) -> None:
        """The build ended, published nvcc's view or not (cancelled, failed, or its split never
        compiled): no preview is shown from now on, and NVRTC's cubin goes. A thread still
        compiling sees the stop and removes the cubin it writes itself (``_run``)."""
        with self._lock:
            self._late = True
        self._remove_cubin()

    def _remove_cubin(self) -> None:
        with contextlib.suppress(OSError):
            os.unlink(self.cubin)


def difference(view: dict, art: dict, cubin: str, split_cubin: str) -> Optional[str]:
    """How the preview ``view`` of ``cubin`` differs from nvcc's ``art`` of ``split_cubin``, or None."""
    from .nvtools_disasm import text_sections
    with open(cubin, "rb") as fh:
        mine = text_sections(fh.read())
    with open(split_cubin, "rb") as fh:
        theirs = text_sections(fh.read())
    if not theirs or mine != theirs:
        fn = next((f for f in sorted(set(mine) | set(theirs)) if mine.get(f) != theirs.get(f)), "no code")
        return f"NVRTC's code bytes differ from nvcc's ({fn})"
    for key in _COMPARED:
        if view.get(key) != art.get(key):
            return f"its {key} differ from nvcc's"
    rows, want = view.get("functions") or {}, art.get("functions") or {}
    if list(rows) != list(want):
        return "its functions differ from nvcc's"
    project = {os.path.basename(f.get("path") or "") for f in art.get("files") or ()}
    for fn, row in want.items():
        for key, value in row.items():
            mine = rows[fn].get(key)
            if key == "split_insns":
                mine, value = _in_project(mine, project), _in_project(value, project)
            if key not in OMITTED and mine != value:
                return f"its {key} of {fn} differ from nvcc's" + _first_row(mine, value)
    return None


def _in_project(insns, project: set):
    """Rows as the project's files place them: each row's own line and part, and the frames of its
    inline chain in the project's files, without the toolkit-header frames only nvcc's line table has."""
    if not isinstance(insns, list):
        return insns
    out = []
    for row in insns:
        if not isinstance(row, dict):
            out.append(row)
            continue
        kept = {k: v for k, v in row.items() if k not in ("inline_frames", "deep_file", "deep_line")}
        frames = [f for f in row.get("inline_frames") or () if isinstance(f, dict) and f.get("file") in project]
        if len(frames) == 1 and (frames[0].get("file"), frames[0].get("line")) == (row.get("file"), row.get("line")):
            frames = []                 # a header function called right here: the chain is the row itself
        if frames:
            kept["inline_frames"] = frames
        if row.get("deep_file") in project:
            kept["deep"] = (row["deep_file"], row.get("deep_line"))
        out.append(kept)
    return out


def _first_row(mine, theirs) -> str:
    """Where two row lists first differ, for the note: `` (row 12: line 40 against 41)``."""
    if not (isinstance(mine, list) and isinstance(theirs, list)):
        return ""
    for i, (a, b) in enumerate(zip(mine, theirs)):
        if a != b:
            if isinstance(a, dict) and isinstance(b, dict):
                keys = [k for k in dict.fromkeys(list(a) + list(b)) if a.get(k) != b.get(k)]
                said = "; ".join(f"{k} {str(a.get(k))[:80]} against {str(b.get(k))[:80]}" for k in keys)
            else:
                said = f"{str(a)[:80]} against {str(b)[:80]}"
            return f" (row {i}: {said})"
    return f" ({len(mine)} rows against {len(theirs)})"


def wanted(src_path: str) -> bool:
    """May a build of ``src_path`` show a preview (nvrtc_path.preview_refusal)? A build whose split
    compiles with NVRTC anyway (auto on a source that includes nothing) needs none."""
    if nvrtc_path.preview_refusal(src_path) is not None:
        return False
    return nvrtc_path.plan(src_path, lineinfo=True, auto=True)[0] is None


def _remove_left(build_dir: str, older_than_s: float = 900.0) -> None:
    """Remove the preview cubins in ``build_dir`` that no build of the last 15 minutes still lists."""
    now = time.time()
    with contextlib.suppress(OSError):
        for name in os.listdir(build_dir):
            if name.startswith(CUBIN_PREFIX) and name.endswith(".cubin"):
                path = os.path.join(build_dir, name)
                with contextlib.suppress(OSError):
                    if now - os.stat(path).st_mtime > older_than_s:
                        os.unlink(path)
