"""``POST /api/guest_build``: a visitor's compile-only build (docs/VISITOR_PREVIEW.md "Compile only").

A visitor with no account may compile one CUDA file and see its SASS with lineinfo. The body is exactly
``{source, split, arch?, compiler?, cuda?, unroll?, share?, label?, req_id?}``: ``source`` is the file's text,
``split`` is ``"quick"`` or ``"off"``, ``arch`` is one of :data:`GUEST_ARCHES`, else the serve's own arch
(:func:`arch_of`, :func:`build_arch`), and ``unroll`` is null or one of launch_spec.UNROLL_MODES, the forced-unroll
build option a person's build record holds, applied to this build alone (:func:`_unrolled`). There is no
name, flag, include directory or GPU. :func:`refusal` refuses, each in one sentence with a stable code, any other key,
an arch not in GUEST_ARCHES, any other unroll, a source over 8 MiB, a NUL byte, text that is not UTF-8, any include but one of the
CUDA toolkit's own headers in ``<...>``, a ``#line`` marker, and any KernelScope build token but ``__sass__``, whose
inline SASS builds for the serve's own arch, and on the guest serve for up to N other arches (:func:`build_arch`), each
on an arch lane of its own whose worker loads that arch's scheduler at its first build (:func:`arch_lanes`).

Every serve answers the op, on two slot lanes of its own (lanes.GUEST_SLOTS), whose workers serve visitors' builds
one at a time for up to an hour each. Each is forked from the serve's warm parent, which never reads a visitor's bytes,
ahead of the build it serves: on a serve that keeps the guest lanes warm (the guest serve), as soon as a lane has
none, and elsewhere at the first build, after which it retires once idle for the lanes' usual 15 minutes. A worker
takes no build once it is :data:`LAST_BUILD_AGE_S` old, is renewed while idle at :data:`RENEW_AGE_S`, and ends itself
at :data:`LIFE_S` whatever the serve does (:func:`start_worker`), so nothing that read a visitor's bytes lives an hour.
Dispatch checks the body (:func:`refusal`) before it takes a slot, which is the one check: every transport reaches
the op only through dispatch. It answers an unchanged build from the serve's own memo of replies (:func:`remembered`),
without a worker.

That worker runs every compiler under the tool sandbox whatever the serve chose (op_worker._worker_main), so a toolkit
header's computed include, which a visitor's own macro can aim anywhere, can open only the toolkit, the system's
compiler directories, the worker's scratch root and /dev/null: no device that streams bytes (/dev/zero,
/dev/urandom), which a compiler would read until memory ran out (toolbox.DEV_FINITE). Each compiler nvcc starts may
also take at most the very busy box's memory (box_level.COMPILE_LIMITS), on every serve, and NVRTC compiles in a
server held to a memory budget of its own (kerneltools.nvrtc_compile). A compiler's message that it could not
open a file never says why, since "Permission denied" against "No such file or directory" would tell a visitor which
paths exist (:func:`_messages`). Every child the worker starts, our own programs too, runs under the launcher's
compiler guard (toolbox._guarded), which refuses setsid and the like, keeps every signal of the child's process group
inside that group, and ends the group with the child, so that a compiler a visitor's source took over leaves no process
to read or change a later build on the worker. The guard ends with the worker process, not with the thread that
started the child, so a child the worker keeps across builds outlives that thread (:func:`warm_engines`).

Each build keeps nothing (``rsi_core.serve_mode.request_scope(True, memory=True)``): it compiles in a directory of
its own under the worker's one scratch root, and it writes no product memo and no nvdisasm store row. The root stays
for the worker's life, so the tools' sandbox is the same for every build, and so are the nvdisasm pipe daemons it keys,
which inline SASS's word calls use (a daemon started cold took about 0.3 s a build; a plain build's listing of its
cubin always runs cold). In the guest serve the root is all the worker may write (guests.confine_build, from
:func:`start_worker`). Before a build answers, each child it left running is stopped with its group
(toolbox.stop_guarded), but those the worker keeps for its later builds (:func:`_kept_children`), and everything in
the root goes (toolbox.remove_tree). Should anything have been running or stay, which a compiler a visitor's source
took over could try, the reply asks the serve to retire the worker, so a bad build makes a later one wait for a fresh
worker but never fails it. The serve removes a retired worker's root (:func:`remove_scratch`), and a worker's start
removes the roots a serve that died left (:func:`_remove_stale_scratch`); a root that still cannot go stays until the
serve ends. What the worker keeps in RAM across builds is in tables that drop what no build used for
serve_mode.LAST_USE_S (serve_mode.LastUse): the nvdisasm memo, and for inline SASS its replies, its phase As, the patch
chain's tables and its dump bundles, each a tar of its files (patch._GUEST_BUNDLES), which a build's tools cannot
change, since they are in no file. NVRTC compiles a build when the source is eligible and an NVRTC
compiler is already running (nvrtc_path: a request that keeps nothing starts none).

"off" is basic lineinfo: phase A of a build (pipeline.build_artifact_unsplit), nvcc's statement lines with no PTX.
"quick" is :func:`quick_split`: S5's quick build of phase A's cubin, each SASS row on the sub-expression where one
compile of the split made the same instruction, with its split side beside phase A, its libclang parse in a child
forked for it, and phase A answering, saying why, when that side has not finished by twice phase A's time
(:data:`QUICK_WAIT_S` at least).
A build stops at :data:`WALL_S`, its wall clock, and the op's hard timeout is the hermetic tier's 60 s.

Reply: ``{ok: true, view, split, split_skipped, stages}``, where ``view`` is ``artifact_view.view_of`` of the build,
``split`` the split it shows and ``split_skipped`` null or ``{why}``; one from the memo has ``stages: {memo: true}``.
A refusal is ``{ok: false, code, error}``, and one whose ``error`` is a few words adds ``tip``, the reason, which the
page shows as that line's help tip. A build its wall clock stopped is ``{ok: false, stage: "timeout", code:
"guest_timeout", error, tip}``, whose error, "Hit the 20-second limit. Build again.", names the limit and the next
step, and whose tip says why a build can need more ("This preview gives a build 20 seconds. A busy server or heavy
code can need more.").
A compile error is ``{ok: false, stage: "compile", code: "guest_compile", error, stderr}``, as a build's compile error
reaches the page, so its error path draws it. Its messages name no server path (:func:`_messages`). Any other
failure, the server's own (an exception, a worker that died), reaches the visitor as :data:`FAILED`
(:func:`plain_failure`), and the serve's log keeps its words; the op log keeps only a failure's code
(server.log_op_failure).
"""
from __future__ import annotations

import base64
import errno
import functools
import glob
import hashlib
import json
import os
import posixpath
import re
import resource
import signal
import sys
import tempfile
import threading
import time
from typing import Optional, Tuple

from rsi_core import forksafe, nvdisasm, private_tmp, serve_mode

from .. import box_level, include_guard, library_sources, nvrtc_path, pipeline, toolbox
from ..artifact_view import view_of
from ..share_store import MAX_INFLATED_BYTES
from ..verify import BuildCancelled
from . import guests
# the arches a guest may name, which the self-host's release bake reads too (serve/guest_sched.py)
from .guest_sched import GUEST_ARCHES

#: the keys the op reads (req_id is a transport key every op takes, _arch the arch dispatch named;
#: share and label are handled by GuestServe.relay when creating a 7-day public share link for a visitor)
GUEST_BUILD_KEYS = frozenset({"source", "split", "arch", "compiler", "cuda", "unroll", "share", "label"})
SPLITS = ("quick", "off")
#: the largest source a guest build takes: whatever a share link can hold (share_store.MAX_INFLATED_BYTES), so a
#: visitor can build every link they can open (2026-12-16: a 244 KiB megakernel's link could not be built at 64 KiB).
#: The build itself stays bounded by WALL_S and its worker's memory, and the checks read the text a few times over.
#: Its JSON comes gzipped through the door when it is over 96 KiB, and the door and the front take it unpacked up to
#: the serve's whole body (guests.MAX_BUILD_BODY, 8 MiB).
MAX_SOURCE_BYTES = MAX_INFLATED_BYTES
#: the one file a guest build compiles, which its compiler messages name
MAIN = "kernel.cu"
#: the flags every guest build compiles with: a person's default math (rsi_core.mathmode.with_default_math)
FLAGS = ("--use_fast_math",)
#: a build stops here, at its compile wave or its disassembly, and answers guest_timeout
WALL_S = 20.0
#: a guest worker's scratch root is <temp dir>/kg-guest-<pid>-*, one per worker life (start_worker)
SCRATCH_PREFIX = "kg-guest-"
#: a guest worker's ages: renewed while idle at the first (worker_pool), given no build at the second (by the serve,
#: and by itself in op_worker._next_job), and ended by its own alarm before the third, the most it may live
RENEW_AGE_S, LAST_BUILD_AGE_S, LIFE_S = 55 * 60.0, 58 * 60.0, 60 * 60.0
#: a guest worker may map this much more than it held at its start (RLIMIT_DATA), and once its private memory passes
#: PRIVATE_MAX after a reply it ends before it takes another build (note_memory); a worker spawned without the
#: scheduler may map SCHEDULER_BYTES more, what loading it adds (1.1 GiB of sm_120a's)
DATA_HEADROOM, PRIVATE_MAX, SCHEDULER_BYTES = 1 << 30, 256 << 20, 1280 << 20
#: a guest worker's nvdisasm memo, against the 100 MiB a person's worker keeps
LISTINGS_MAX = 16 << 20
#: the bounds of each memo of replies (_put): the serve's, and a guest worker's own
REPLIES_MAX, REPLY_BYTES_MAX = 64, 16 << 20
#: a compile-only build takes at most this many __sass__ blocks and body rows. WALL_S bounds the scheduler's work, so
#: the rows let through any kernel a share link holds of the size people write: the Llama SASS megakernel's one block
#: has 2,201 rows, which the old 256 refused (2026-12-16)
MAX_BLOCKS, MAX_ROWS = 8, 1 << 16
#: what a visitor reads on a server whose patch chain or scheduler data is missing (the serve's log keeps why)
INLINE_OFF = ("Inline SASS is not available in this preview: this server has no scheduler data for it. Plain CUDA "
              "still builds.")
#: what a visitor reads in its place from a guest serve forked from the people front's cold template, which happens
#: only once the warm one failed or outwarmed the front's wait for it (people.PersonalFront._template), and whether
#: this process is one of its (personal_backend._bootstrap sets it before it forks anything); the reply's cause names
#: the part that is missing
INLINE_COLD = ("Inline SASS is not available in this preview: its engine did not start on this server. Plain CUDA "
               "still builds.")
FROM_COLD = False
#: once phase A is ready, a quick build's split side has twice as long as phase A took to finish, this long at least
#: (quick_split)
QUICK_WAIT_S = 0.5
#: the reply's words when a quick build shows nvcc's statement lines (the page adds ", so each SASS row links to its
#: statement"): its split side was cut or failed (quick_split), or its source has blocks (_inline_build)
QUICK_CUT = "The quick split took longer than this preview gives it"
QUICK_FAILED = "The quick split did not finish"
INLINE_NO_SPLIT = "A build with inline SASS shows NVCC's statement lines"
#: the split_skipped reasons that depend on the source and the server alone, never on timing or load, so a reply that
#: gives one may be kept (_keep)
CONTENT_SKIPS = frozenset({INLINE_NO_SPLIT})
#: an absolute path of two parts or more in a compiler message: a slash that starts a path, not one inside a relative
#: path, a // or a /*, nor a division (a /b) in a source line the compiler echoes
_ABS_PATH = re.compile(r"(?<![\w./-])/[\w.+-][^\s:()\"'<>,/]*/[^\s:()\"'<>,]*")
#: what a compiler message says in place of an absolute path that is neither this build's nor a library header's
OTHER_PATH = "(a path on the server)"
#: gcc's words for a file it could not open, "<where>: fatal error: <name>: <why>", where the why, one of open()'s
#: reasons, says whether the path exists, so a message keeps only the name (_messages); a fatal error for another
#: reason, the server's own (a full disk), keeps its words
_CANNOT_OPEN = re.compile(r"(fatal error: )(.+): (?:%s)$" % "|".join(
    re.escape(os.strerror(e)) for e in (errno.ENOENT, errno.EACCES, errno.ENOTDIR, errno.EISDIR, errno.ELOOP,
                                        errno.ENAMETOOLONG)), re.M)
#: what a visitor reads of a failure of the server's own (plain_failure)
FAILED = "The preview's compiler failed on this build. Try again in a few seconds."
#: the answer when no slot comes free in time (dispatch)
GUEST_BUSY = {"ok": False, "stage": "busy", "code": "guest_busy",
              "error": "The preview's compiler is busy. Try again in a few seconds."}


def _refuse(code: str, error: str, status: int = 400) -> Tuple[int, dict]:
    return status, {"ok": False, "stage": "request", "code": code, "error": error}


#: the host's C headers a guest's source may include besides the toolkit's own, by these names alone: the toolkit's
#: own headers include them (<cuda.h> reads <stdint.h> and <stdlib.h>), so they open no file a build of <cuda.h> does
#: not. The Llama megakernel's starting kernel and its reference include <stdint.h> (2026-12-16).
C_HEADERS = frozenset({"stdint.h", "stddef.h"})


def _toolkit_header(name: str) -> bool:
    """Whether ``<name>`` is one of the CUDA toolkit's own headers: a plain relative name found in the compiling
    toolkit's include directories or its CCCL directory (library_sources.roots), or one of C_HEADERS."""
    if name in C_HEADERS:
        return True
    if not name or name.startswith("/") or posixpath.normpath(name) != name or name.startswith(".."):
        return False
    return any(os.path.isfile(os.path.join(d, name)) for root, d, _label in library_sources.roots()
               if root in (library_sources.TOOLKIT, library_sources.CCCL))


def refusal(body) -> Optional[Tuple[int, dict]]:
    """The refusal of a guest build's body in one sentence with its code, or None when it may build."""
    if not isinstance(body, dict):
        return _refuse("guest_body_refused", "A compile-only build takes a JSON object with source and split.")
    extra = sorted(k for k in body if k not in GUEST_BUILD_KEYS and k != "req_id" and not str(k).startswith("_"))
    if extra:
        return _refuse("guest_key_refused", "A compile-only build takes only source, split, arch, compiler, cuda, "
                                            f"unroll, share and label, not {extra[0]}.")
    if "share" in body and not isinstance(body["share"], bool):
        return _refuse("guest_bad_request", "'share' must be a boolean.")
    if "label" in body and body["label"] is not None and not isinstance(body["label"], str):
        return _refuse("guest_bad_request", "'label' must be a string.")
    if body.get("share") is True:
        return _refuse("guest_share_unavailable",
                       "Share links from compile-only builds require the personal front's guest relay.")
    source, split = body.get("source"), body.get("split")
    if split not in SPLITS:
        return _refuse("guest_split_refused", 'A compile-only build\'s split is "quick" or "off".')
    # the unroll a person's build record may hold, checked here, before any parse or compile reads the source
    from .launch_spec import UNROLL_MODES
    unroll = body.get("unroll")
    if unroll is not None and not (isinstance(unroll, str) and unroll in UNROLL_MODES):
        return _refuse("guest_unroll_refused", "A compile-only build's unroll is null or one of "
                                               f"{', '.join(UNROLL_MODES)}.")
    # the compiler a person may pick, with the same words a person's build refuses with
    why = nvrtc_path.choice_error(body.get("compiler")) or nvrtc_path.release_error(body.get("cuda"),
                                                                                    body.get("compiler"))
    if why is not None:
        return _refuse("guest_compiler_refused", why)
    if "arch" in body and body["arch"] not in GUEST_ARCHES:
        return _refuse("guest_arch_refused", f"A compile-only build compiles for {', '.join(GUEST_ARCHES[:-1])} or "
                                             f"{GUEST_ARCHES[-1]}.")
    if not isinstance(source, str) or not source.strip():
        return _refuse("guest_source_refused", "A compile-only build takes the text of one CUDA file as source.")
    try:
        size = len(source.encode("utf-8"))
    except UnicodeEncodeError:
        return _refuse("guest_source_not_utf8", "The source is not valid UTF-8 text.")
    if size > MAX_SOURCE_BYTES:
        return _refuse("guest_source_too_large",
                       f"Too big to build here: {size >> 10} KiB of source, over {MAX_SOURCE_BYTES >> 20} MiB.")
    # the unroll transform first undoes the retired ks-unroll1 markers (unroll.undo_unroll1), which would turn a
    # comment the checks below pass into a directive they refuse
    if unroll is not None and RETIRED_MARK in source:
        return _refuse("guest_unroll_refused", f"The source holds {RETIRED_MARK}, a retired KernelScope marker, which "
                                               "a compile-only build with an unroll mode refuses.")
    return _source_refusal(source)


#: the word in each of the unroll transform's retired markers (unroll.MARK_INLINE, unroll._REWRITTEN_RE)
RETIRED_MARK = "ks-unroll1"


def _source_refusal(source: str) -> Optional[Tuple[int, dict]]:
    """:func:`refusal`'s checks of what a source holds, which the worker runs again on the text the unroll transform
    gives back (:func:`_unrolled`)."""
    with include_guard.one_reading():           # the three checks share one reading of the source, dropped after
        for line, keyword, operand in include_guard.operands(source):
            if keyword == "NUL":
                return _refuse("guest_source_nul",
                               f"Line {line} holds a NUL byte, which a compile-only build refuses.")
            if keyword != "#include" or not operand or operand[0] != "<" or not _toolkit_header(operand[1:-1]):
                what = f"{keyword} {operand}" if operand else keyword
                return _refuse("guest_include_refused",
                               f"Line {line} has {what}: a compile-only build is one file, which may include only "
                               "the CUDA toolkit's own headers, such as <cuda_fp16.h>, and <stdint.h> or <stddef.h>.")
        guard = include_guard.refusal({MAIN: source})
        if guard is not None:
            return _refuse("guest_include_refused", guard["error"])
        markers = include_guard.line_markers(source)
        if markers:
            return _refuse("guest_line_marker_refused",
                           f"Line {markers[0]} sets the line and file the compiler reports, which a compile-only "
                           "build refuses.")
    from ..inline_sass.rewrite import KSCOPE_TOKENS, TOKEN, has_code_token
    data = source.encode("utf-8")
    token = next((t for t in KSCOPE_TOKENS if t != TOKEN and has_code_token(data, file_label=MAIN, token=t)), None)
    if token is not None:
        return _refuse("guest_token_refused",
                       f"{token} is CUDA Explorer's syntax for a run, which a compile-only build does not take.")
    return None


def inline(body: dict) -> bool:
    """Whether a body that :func:`refusal` passed holds a ``__sass__`` block: such a build takes @guest1 alone
    (:func:`lane_of`), whose engines run warm for it."""
    from ..inline_sass.rewrite import TOKEN, has_code_token
    return has_code_token(body["source"].encode("utf-8"), file_label=MAIN, token=TOKEN)


def lane_of(body) -> str:
    """The guest lane a body takes first: @guest1 for inline SASS for the serve's own arch, which takes no other; the
    first arch lane for another arch's, which stands for the one dispatch picks (:func:`arch_lanes`), since dispatch
    names ``_other_arch`` (:func:`build_arch`); else @guest0, which gives way to @guest1 when it is busy."""
    from .lanes import GUEST_ARCH_LANES, GUEST_SLOTS
    try:
        if not inline(body):
            return GUEST_SLOTS[0]
        return GUEST_ARCH_LANES[0] if body.get("_other_arch") is True else GUEST_SLOTS[1]
    except Exception:            # a body refusal() refuses before it takes a slot (dispatch)
        return GUEST_SLOTS[0]


def take_arch_lanes(srv, n: int) -> None:
    """Give the guest serve ``srv`` its ``n`` arch lanes (person_cgroups.PersonCgroups.guest_arches), and as many
    shared op slots at its capacity gate as it has guest lanes in all, so a build that holds its lane never waits
    there: scheduler loads on arch lanes must not hold the slot a plain build needs, whatever KSCOPE_MAX_PARALLEL_OPS
    leaves the gate. The lanes are then the guest serve's only limit,
    and its cgroup caps their memory."""
    from .lanes import GUEST_SLOTS
    srv.guest_extra_arches = n
    more = max(0, len(GUEST_SLOTS) + n - srv.shared_ops)
    srv._active_ops.grow(more)
    srv.shared_ops += more


def _serving(w) -> bool:
    """Whether an arch lane's worker ``w`` can take a build: alive, with its pipe open (worker_pool._usable)."""
    return w is not None and w["proc"].is_alive() and not getattr(w.get("conn"), "closed", False)


def arch_lanes(srv, arch: str) -> list:
    """The arch lanes a build of inline SASS for ``arch``, not the serve's own, may take, in the order dispatch takes
    the first that is free within its wait: only the lanes meant for ``arch``, so one arch loads once, those whose
    worker can serve first; else the first ``srv.guest_extra_arches`` lanes, those with no worker first, then the
    others by their last build, the one used longest ago first. Two first builds for one arch at once may each take a
    lane, and later builds then take either. The build retires a lane's idle worker of another arch before its own
    forks (worker_pool.guest_arch_worker), so with every lane busy it waits, and hears the guest lanes are busy."""
    from .lanes import GUEST_ARCH_LANES
    lanes = [srv.lane_by_key(k) for k in GUEST_ARCH_LANES[:getattr(srv, "guest_extra_arches", 0)]]
    with srv._lanes_lock:
        meant = [ln for ln in lanes if ln.get("guest_want") == arch]
        if meant:              # a live worker with its pipe first: a dead or stuck one would reload or refuse
            return sorted(meant, key=lambda ln: not _serving(ln.get("worker")))
        return sorted(lanes, key=lambda ln: (ln.get("worker") is not None, ln.get("guest_used", 0.0)))


def loading(srv) -> list:
    """The arches whose scheduler a guest build waits for now, sorted: each arch lane running a build on a worker that
    has answered none yet, the build that loads it (_load_scheduler). The page shows it (POST /api/guest_status)."""
    from .lanes import GUEST_ARCH_LANES
    out = set()
    for key in GUEST_ARCH_LANES[:getattr(srv, "guest_extra_arches", 0)]:
        lane = srv.lane_by_key(key)
        with srv._lanes_lock:
            w, arch = lane.get("worker"), lane.get("guest_want")
            if arch and lane["lock"].locked() and not (w is not None and w.get("served")):
                out.add(arch)
    return sorted(out)


#: The guest page's live reading of the CUDA releases it may pick (cuda_releases_now): the newest result and the
#: thread that reads the next. No lock, so a serve forked from a template mid-reading starts its own: a thread does
#: not survive a fork, and two readings at once only write the same answer twice.
_RELEASES: dict = {"value": None, "thread": None}


def cuda_releases_now() -> Optional[dict]:
    """Status's cuda_releases (validate.cuda_releases) as this serve has its installs, for the guest page's live ask
    (POST /api/guest_status), or None before the first reading has ended. The preview snapshot's copy is
    the build box's, so the page repaints its compiler picker from this one. Judging every install takes seconds once
    per process (rsi_core.toolkit.frontend_root), longer than the guest front waits for the ask
    (guests.STATUS_TIMEOUT_S), so a reading runs in a thread: each ask returns the newest result and starts the next
    reading, which takes microseconds once the installs are judged."""
    thread = _RELEASES["thread"]
    if thread is None or not thread.is_alive():
        from .validate import cuda_releases

        def read():
            _RELEASES["value"] = cuda_releases()
        _RELEASES["thread"] = threading.Thread(target=read, daemon=True, name="kscope-guest-cuda-releases")
        _RELEASES["thread"].start()
    return _RELEASES["value"]


def _phase_a(src: str, arch: str, cancel, cubin: Optional[str] = None, on_original=None) -> Tuple[dict, dict]:
    """Basic lineinfo: phase A of ``src`` (nvcc's statement lines, no PTX) -> (artifact, stages), its cubin at
    ``cubin`` when given, and ``on_original`` called once it compiled. Its one file includes nothing of its own, so
    the dependency scan's answer is given (deps_hint) rather than run."""
    root = os.path.dirname(src)
    extra = tuple(pipeline.unsplit_compile_flags(list(FLAGS), "-O3", [root]))
    art, _original, stages = pipeline._build_artifact_unsplit(
        src, arch=arch, workdir=os.path.join(root, "work"), nvcc_flags=list(FLAGS), want_ptx=False,
        deps_hint=(arch, "-O3", extra, []), cancel=cancel, out_cubin=cubin, on_original=on_original)
    if art.get("compiled"):
        art["verbatim"] = True          # nvcc's own lines, final: no phase B follows
    return art, stages


def quick_split(src: str, arch: str, cancel) -> Tuple[dict, dict, Optional[dict]]:
    """``split: "quick"`` -> (artifact, stages, split_skipped): S5's quick build of phase A's cubin
    (pipeline.quick_split), whose split side (the parse, in a child forked for it, verify._tree_in_child, then the
    split's compile and its listing) runs beside phase A from the start, so the build takes the longer of the two
    sides, not their sum. The split side is cut once phase A is ready and has waited for it twice as long as phase A
    took (QUICK_WAIT_S at least), once phase A ends without its compile, or at the build's wall clock, and a cut holds
    from then on, so no part of the split it stopped is ever answered; stages'
    ``quick_cut`` says which and when. Whenever the split side was cut, failed, or answered a quick build whose own
    split did not compile or list (pipeline's ``quick_fallback``), a phase A that is ready answers, nvcc's statement
    lines, with split_skipped saying why (QUICK_CUT, QUICK_FAILED), a reply no memo keeps (_keep). The split side's
    own work after phase A, a listing and the artifact, took 0.15 to 0.83 s in one measurement, where phase
    A took 0.59 to 1.61 s, at most 0.8 times as long, so only a side far slower than that is cut, and a quick reply
    takes at most three times phase A's time."""
    root = os.path.dirname(src)
    cubin = os.path.join(root, "unsplit.cubin")
    t0, compiled, phase_a_done, cut = time.monotonic(), threading.Event(), threading.Event(), threading.Event()
    waits_until, cut_by, deciding = [0.0], [], threading.Lock()

    def stop_split() -> bool:
        # called from the side's threads and this one, so one decides at a time, and phase A's end is read before
        # its compile: phase A sets compiled before it ends, so a phase A that ended between the two reads is never
        # taken for one whose compile failed
        with deciding:
            if not cut.is_set():
                now, done = time.monotonic(), phase_a_done.is_set()
                why = ("the wall clock" if cancel() else
                       "phase A's compile" if done and not compiled.is_set()
                       else "the wait after phase A" if done and now > waits_until[0] else None)
                if why is not None:
                    cut_by.append((why, round((now - t0) * 1000, 1)))
                    cut.set()
        return cut.is_set()

    def split_side() -> dict:
        return pipeline.quick_split(src, cubin, None, workdir=os.path.join(root, "quick"), arch=arch,
                                    nvcc_flags=list(FLAGS), cancel=stop_split, original_ready=phase_a_done.wait)
    got: list = []
    # the cut reaches the side's listings too (nvdisasm, which looks at the op cancel carry_op hands it), not only the
    # split's compile, so the reply never waits out a listing the cut made pointless: one did, answering at 8.9 s a
    # build cut at 2.2 s
    with toolbox.op_cancel(stop_split):
        side = threading.Thread(target=toolbox.carry_op(lambda: got.append(_outcome(split_side))), daemon=True,
                                name="guest-quick-split")
    side.start()
    try:
        art, stages = _phase_a(src, arch, cancel, cubin, on_original=lambda record: record and compiled.set())
    finally:
        ready = time.monotonic()
        waits_until[0] = ready + max(QUICK_WAIT_S, 2 * (ready - t0))
        phase_a_done.set()
        side.join(waits_until[0] - ready)
        if side.is_alive():
            stop_split()                         # the cut, which ends the side at its next look
            side.join()
    quick, error = got[0] if got else (None, None)
    if not art.get("compiled"):
        return art, stages, None                # the compile's error is the answer
    stages["quick_ms"] = round((time.monotonic() - t0) * 1000, 1)
    if cut_by:
        stages["quick_cut"] = {"by": cut_by[0][0], "at_ms": cut_by[0][1]}
    if not cut.is_set() and quick is not None and quick.get("compiled") and not quick.get("quick_fallback"):
        return quick, stages, None
    if cut.is_set():
        _log(f"guest_build: the quick split was cut by {cut_by[0][0]} at {cut_by[0][1]} ms, so phase A answers")
    else:
        why = repr(error) if error is not None else "its own split did not compile or list"
        _log(f"guest_build: the quick split failed, so phase A answers: {why}")
    return art, stages, {"why": QUICK_CUT if cut.is_set() else QUICK_FAILED}


def _outcome(fn) -> tuple:
    """(fn's value, None), or (None, the exception it raised)."""
    try:
        return fn(), None
    except Exception as exc:            # noqa: BLE001 the caller answers without it
        return None, exc


def _messages(stderr: str, scratch: str) -> str:
    """The compiler's messages with no server path in them: this build's own files by their names (kernel.cu), a
    library header by its label (thrust/mr/memory_resource.h, library_sources.labeller), and any other absolute path
    as :data:`OTHER_PATH`; a file it could not open by its name alone, never why (_CANNOT_OPEN); and the compile's
    limits as a compile-only build's own, since a guest build takes the very busy box's whatever the box's level is
    (box_level.CompileLimits.said)."""
    label = library_sources.labeller()
    stderr = stderr.replace(scratch + os.sep, "")
    stderr = _ABS_PATH.sub(lambda m: (label(m.group()) or (None, OTHER_PATH))[1], stderr)
    stderr = stderr.replace(f" while the machine is {box_level.VERY_BUSY}", " in a compile-only build")
    stderr = stderr.replace(" Nothing else of yours was stopped.", "")
    return _CANNOT_OPEN.sub(r"\1\2 cannot be opened in a compile-only build.", stderr)


# ---- the worker's life: one scratch root, its age, its memory ----------------------------------------------------

#: this worker's pid, its start (time.monotonic), its scratch root (start_worker, _root), its private memory after its
#: last reply and what of it is its own warm state, which PRIVATE_MAX does not count (note_memory, _load_scheduler),
#: and whether its last build left a process running or what it could not remove (build)
_WORKER = {"pid": None, "born": 0.0, "root": None, "private": 0, "warm": 0, "left": False}


def start_worker(arch: Optional[str] = None) -> None:
    """A guest build's worker's first step, before it starts any thread (op_worker._worker_main). It runs below every
    other process of the box, as do the compilers it starts (guests.lower_priority), with a umask of 077; marks the
    process as a guest worker (serve_mode.mark_guest_worker), which turns on its tables' expiry and starts every child
    under the compiler guard (toolbox._guarded); dumps no core and lets no other process of its user read its memory,
    which holds the last hour's builds (RLIMIT_CORE, PR_SET_DUMPABLE), but in a tree that hands descriptors over by
    taking them (rsi_core.fdpull, the guest serve's), where its NVRTC server takes each build's channel from it, and
    the person filter and Landlock's scoping keep every other serve out; removes the scratch roots a serve that died
    left, then makes its own (_root); parses a public kernel for ``arch`` (_warm_parse); takes the fingerprint of the
    headers a build can read (header_fingerprint); may map at most DATA_HEADROOM more than it holds now, and
    SCHEDULER_BYTES more again when it was spawned without the scheduler, which an inline build then loads, or a
    compiler's own limit (RLIMIT_DATA); ends by SIGALRM's default action half a minute before LIFE_S, whatever its
    serve does; keeps its nvdisasm memo to LISTINGS_MAX; and in the guest serve may then write only its scratch root
    (guests.confine_build)."""
    import ctypes
    from rsi_core import fdpull
    guests.lower_priority()
    os.umask(0o077)                     # fixed from here in the guest serve, whose layer refuses umask (guests.py)
    serve_mode.mark_guest_worker()
    _WORKER.update(pid=os.getpid(), born=time.monotonic(), root=None, private=0, warm=0, left=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not fdpull.on():
        ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)      # PR_SET_DUMPABLE, 0
    _remove_stale_scratch(private_tmp.lasting_tempdir())
    _root()
    if arch:
        _warm_parse(arch)
    header_fingerprint(fresh=True)
    # never under a compiler's own limit, which its shell sets as both limits (rsi_core.proc.data_capped_argv)
    data = _status_kib("VmData") << 10
    _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    if data:
        cap = max(data + DATA_HEADROOM + (0 if _scheduler_held(arch) else SCHEDULER_BYTES),
                  box_level.COMPILE_LIMITS[box_level.VERY_BUSY][1])
        cap = cap if hard == resource.RLIM_INFINITY else min(hard, cap)
        resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, LIFE_S - 30)
    nvdisasm.MEMO_MAX = LISTINGS_MAX
    guests.confine_build(_root())


def _scheduler_held(arch: Optional[str]) -> bool:
    """Whether this worker holds a scheduler for ``arch`` (any, for none), which a fork inherits from the warm parent
    (inline_sass.resident.engine_loads): a worker of another arch, an arch lane's, loads its own at its first build
    (_load_scheduler), so start_worker gives it room for that."""
    if "sass_sched" not in sys.modules:
        return False
    if not arch:
        return True
    from ..inline_sass.resident import engine_loads
    return any(key.split("/")[0] == arch for key in engine_loads())


def _warm_parse(arch: str) -> None:
    """Parse a public one-line kernel in this worker's scratch root, before any thread or visitor: every quick
    split's child (verify._tree_in_child) then inherits libclang loaded and its toolkit header precompile found, which
    took about 0.2 s of each child's parse, while this process still parses no visitor's source. Best
    effort: without it a child parses cold."""
    from .. import clang_setup, splitter
    scratch = tempfile.mkdtemp(prefix="warm-", dir=_root())
    path = os.path.join(scratch, MAIN)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("__global__ void warm(float* y) { y[threadIdx.x] += 1.0f; }\n")
        splitter.prepare_tree_split(path, arch=int("".join(c for c in arch if c.isdigit())) * 10).release()
        clang_setup.parse_cache_forget(os.path.realpath(path))
    except Exception as exc:            # noqa: BLE001 a cold parse in each child instead
        _log(f"guest_build: the warm parse failed: {type(exc).__name__}: {exc}")
    finally:
        toolbox.remove_tree(scratch)


def past_last_build() -> bool:
    """Whether this guest worker is too old to start a build (LAST_BUILD_AGE_S): op_worker._next_job then ends it, a
    backstop for the serve, which gives no build to a worker that old (worker_pool)."""
    return _WORKER["pid"] == os.getpid() and time.monotonic() - _WORKER["born"] >= LAST_BUILD_AGE_S


def note_memory() -> bool:
    """After a reply has gone (op_worker._worker_loop), since its read of smaps_rollup takes about 35 ms on a worker
    of the warm parent's 2 GiB: note this guest worker's private memory, which its next reply tells the serve, whose
    pool cannot read a worker that is not dumpable -> whether it has passed PRIVATE_MAX over its warm state, when the
    worker ends before it takes another build, and its lane forks a fresh one. A worker that loaded the scheduler
    itself takes what it holds after the build that did as that warm state (_load_scheduler)."""
    try:
        with open("/proc/self/smaps_rollup") as f:
            private = sum(int(line.split()[1]) for line in f if line.startswith(("Private_Clean:", "Private_Dirty:")))
    except (OSError, ValueError, IndexError):
        return False
    _WORKER["private"] = private << 10
    if _WORKER["warm"] is None:
        _WORKER["warm"] = _WORKER["private"]
    return _WORKER["private"] > PRIVATE_MAX + _WORKER["warm"]


def _status_kib(field: str) -> int:
    try:
        with open("/proc/self/status") as f:
            return next((int(line.split()[1]) for line in f if line.startswith(field + ":")), 0)
    except (OSError, ValueError, IndexError):
        return 0


def _root() -> str:
    """This process's scratch root, <temp dir>/kg-guest-<pid>-*, made at its start and kept for its life, so the
    tools' sandbox is the same for every build (toolbox.op_scope) and so is the nvdisasm pipe daemon it keys; made
    again should it have gone, where the worker may (outside the guest serve)."""
    root = _WORKER["root"] or ""
    if not root.startswith(_scratch_prefix(os.getpid())) or not os.path.isdir(root):
        parent = private_tmp.lasting_tempdir()
        _WORKER["root"] = os.path.realpath(tempfile.mkdtemp(prefix=_scratch_prefix(os.getpid()), dir=parent))
    return _WORKER["root"]


def _scratch_prefix(pid: int) -> str:
    return os.path.join(os.path.realpath(private_tmp.lasting_tempdir()), f"{SCRATCH_PREFIX}{pid}-")


def remove_scratch(pid: int) -> None:
    """In the serve, once it has retired the guest worker ``pid`` (worker_pool._retire_worker), however it ended:
    remove that worker's scratch root, with whatever a build it was stopped in left there."""
    for path in glob.glob(glob.escape(_scratch_prefix(pid)) + "*"):
        toolbox.remove_tree(path)


def _remove_stale_scratch(parent: str) -> None:
    """Remove each guest scratch root in ``parent`` whose worker is gone or that is older than LIFE_S, which no worker
    lives to. Its one job is the roots of a serve that died before it retired its workers (an out-of-memory kill, a
    release's restart), since a serve removes each worker's root once it has retired it (remove_scratch). A root's age
    is its ctime's, which each build's directory in it moves: a compiler can set an mtime to any time, and so could
    have had a live worker's root taken (toolbox._sweep_old reads ages the same way). A root's pid counts only where this
    process sees every process (rsi_core.pidreclaim), since from a pid namespace of its own a live worker looks gone."""
    from rsi_core import pidreclaim
    old, sees_all = time.time() - LIFE_S, pidreclaim.sees_all_processes()
    for path in glob.glob(os.path.join(glob.escape(parent), SCRATCH_PREFIX + "*")):
        pid = os.path.basename(path)[len(SCRATCH_PREFIX):].split("-")[0]
        try:
            gone = sees_all and pid.isdigit() and not os.path.exists(f"/proc/{pid}")
            stale = gone or os.lstat(path).st_ctime < old
        except OSError:
            continue
        if stale and pid != str(os.getpid()):
            toolbox.remove_tree(path)


# ---- one build ------------------------------------------------------------------------------------------------------

class _Answer(Exception):
    """A build's answer before its end (a refusal of its blocks, the engine's), raised out of its scopes."""

    def __init__(self, code: int, reply: dict):
        super().__init__(reply.get("code"))
        self.code, self.reply = code, reply


def _unrolled(source: str, arch: str, mode: str, tmp: str, cancel) -> Tuple[str, dict]:
    """``source`` with the forced-unroll mode ``mode`` applied as a person's build applies it
    (unroll_view.apply_unroll1_files) -> (the text to compile, the part of the transform's record that :func:`build`
    then reads to give the artifact the visitor's own text back). The transform only inserts or rewrites
    ``#pragma unroll`` lines, so every line keeps its number. Its libclang parse (one, and a few more when a header
    needs a stand-in, clang_setup.parse_with_missing_header_stand_ins) runs in a child forked for it, as the quick
    split's does (verify._tree_in_child): the child keeps this worker's RLIMIT_DATA, the build's WALL_S (``cancel``)
    kills it, and a parser the source took over changes nothing the worker keeps for later visitors. Raises
    BuildCancelled at the wall clock, :class:`_Answer` with the checked fields of a directive refusal, and RuntimeError
    when the child gave no answer or its answer failed the guest checks."""
    from rsi_core.speculate import json_in_child
    from ..unroll import DirectiveError
    from .unroll_view import HiddenDirective, apply_unroll1_files

    def in_child():
        tempfile.tempdir = tmp
        with serve_mode.local_memo_scope(None, 0):
            try:
                out, info = apply_unroll1_files({MAIN: source}, MAIN, "kernel", arch, mode)
            except DirectiveError as exc:
                return {"refused": exc.refusal(), "status": 400 if isinstance(exc, HiddenDirective) else 200}
            return {"source": out[MAIN], "info": info}
    got = json_in_child(in_child, stop=cancel)
    if got is None:
        _in_time(cancel, "the unroll's parse")
        raise RuntimeError("the unroll's parse, in a process of its own, gave no answer")
    bad_answer = "the unroll's transform gave back text the guest checks refuse"
    if not isinstance(got, dict):
        raise RuntimeError(bad_answer)
    if "refused" in got:
        # A child whose parser the source took over could send a success or worker control keys in a refusal.
        status, refused = got.get("status"), got["refused"]
        if type(status) is not int or status not in (200, 400) or not isinstance(refused, dict) \
                or refused.get("ok") is not False:
            raise RuntimeError(bad_answer)
        reply = {"ok": False}
        for key in ("stage", "code", "error", "stderr", "hint"):
            if isinstance(refused.get(key), str):
                reply[key] = refused[key][:4000]
        raise _Answer(status, reply)
    # The worker repeats the source checks on the child's text, which a child whose parser the source took over could
    # make anything, so it compiles only text a visitor may post. Both texts must have the same line count and agree
    # on whether they contain any __sass__ blocks. The edits must account for the growth using only the four lengths
    # the transform can add.
    text, info = got.get("source"), got.get("info")
    edits = info.get("edits") if isinstance(info, dict) else None
    try:
        text.encode("utf-8")            # no text, or a lone surrogate, which no visitor's source holds (refusal)
    except (AttributeError, UnicodeEncodeError):
        text = None
    if text is None or text.count("\n") != source.count("\n") or not _edits_add_up(edits, len(source), len(text)) \
            or _source_refusal(text) is not None or inline({"source": text}) != inline({"source": source}):
        raise RuntimeError(bad_answer)
    # what unroll_view._restore_user_text reads (apply_unroll1_files's record of one file, no retired marker in it)
    return text, {"user_source": source, "edits": edits, "files": {MAIN: {"user_source": source, "edits": edits}}}


def _edits_add_up(edits, before: int, after: int) -> bool:
    """Check that the edits have rising positions in the input and add up to the change in character count.
    Each adds the length of an inline pragma or the head of a rewritten pragma line (unroll._apply_modes)."""
    from .. import unroll
    if not isinstance(edits, list):
        return False
    added = {len(unroll.INLINE), len(unroll.INLINE_FULL),                      # an inline _Pragma before a loop
             len(b"#pragma unroll 1  // was: "), len(b"#pragma unroll  // was: ")}    # a rewritten pragma's head
    last = -1
    for e in edits:
        pos, delta = (e.get("pos"), e.get("delta")) if isinstance(e, dict) else (None, None)
        if type(pos) is not int or type(delta) is not int or not last < pos <= before or delta not in added:
            return False
        last = pos
    return sum(e["delta"] for e in edits) == after - before


def build(source: str, split: str, arch: str, data_dir: Optional[str] = None, *,
          compiler: Optional[str] = None, release: Optional[str] = None,
          unroll: Optional[str] = None) -> Tuple[int, dict]:
    """Compile ``source`` keeping nothing, in a directory of the worker's scratch root that goes before this returns
    -> (code, reply). It first drops what the worker's tables have not used for serve_mode.LAST_USE_S. A source
    with ``__sass__`` blocks is :func:`_inline_build`'s, and the worker answers one it built in that time from its
    own memo (the serve's cannot name the engines it would key on); otherwise it loads the scheduler first in a
    worker that lacks one (_load_scheduler), before the build's WALL_S starts. ``compiler`` and ``release`` are the
    body's (refusal passed them): the first compile's choice and CUDA release, auto on the pinned one when absent; a
    build that names another than that keeps no reply. ``unroll``, the body's too, compiles the source with that
    forced-unroll mode (:func:`_unrolled`), inside WALL_S, and the view shows the visitor's own text."""
    serve_mode.sweep()
    blocks = inline({"source": source})
    preset = _preset(data_dir)
    key = (_inline_reply_key(source, split, arch, preset, unroll)
           if blocks and _picked_default(compiler, release) else None)
    kept = _hit(_KEPT, key)
    if kept is not None:
        return 200, dict(json.loads(kept), stages={"memo": True})
    if blocks and _inline_off() is None:
        refused = _unprepared(arch, preset)
        if refused is not None:
            return refused
        _load_scheduler(arch, preset)
    deadline = time.monotonic() + WALL_S
    cancel = lambda: time.monotonic() > deadline          # noqa: E731
    root = _root()
    scratch = tempfile.mkdtemp(prefix="b-", dir=root)
    level = box_level.current()
    unrolled = None
    try:
        src = os.path.join(scratch, MAIN)
        tmp = os.path.join(scratch, "tmp")
        os.mkdir(tmp, 0o700)
        if unroll is not None:
            source, unrolled = _unrolled(source, arch, unroll, tmp, cancel)
        with open(src, "w", encoding="utf-8") as f:
            f.write(source)
        box_level.begin_op(box_level.VERY_BUSY)         # its compilers take the very busy box's limits, as its own op
        with serve_mode.request_scope(True, memory=True), nvrtc_path.using(compiler or "auto", release), \
                toolbox.op_scope(read_dirs=[root], write_dirs=[root], tmpdir=tmp, devices=toolbox.DEV_FINITE):
            if blocks:
                art, stages, skipped = _inline_build(src, split, arch, cancel, preset)
            elif split == "quick":
                art, stages, skipped = quick_split(src, arch, cancel)
            else:
                (art, stages), skipped = _phase_a(src, arch, cancel), None
            # what compiled a build that picked its compiler, for the page's "Built with" line; none for the rest,
            # whose reply stays as it was
            made = None if _picked_default(compiler, release) else nvrtc_path.build_record(src)
    except BuildCancelled:
        # The limit and the next step in six words that stand without the help tip, which a visitor with help tips off
        # or on a touch screen never sees, and in the tip why a build can need more, promising nothing (liveedit.js
        # guestBuild). They say which limit the build hit, not how long it ran, since the page's clock also counts
        # the lane wait and the scheduler's load, which come before WALL_S starts.
        return 200, {"ok": False, "stage": "timeout", "code": "guest_timeout",
                     "error": f"Hit the {WALL_S:.0f}-second limit. Build again.",
                     "tip": f"This preview gives a build {WALL_S:.0f} seconds. "
                            "A busy server or heavy code can need more."}
    except _Answer as answer:
        return answer.code, answer.reply
    finally:
        box_level.set_current(level)
        # each child the build left running first, so nothing writes in the root while it is emptied, but those the
        # worker keeps across builds
        stopped = toolbox.stop_guarded(keep=_kept_children()) if _WORKER["pid"] == os.getpid() else False
        _WORKER["left"] = not _emptied(root) or stopped
    if not art.get("compiled"):
        stderr = _messages(str(art.get("compile_stderr") or ""), scratch)
        first = next((ln.strip() for ln in stderr.split("\n") if "error" in ln), "the compiler gave no message")
        return 200, {"ok": False, "stage": "compile", "code": "guest_compile",
                     "error": f"The compile failed: {first}", "stderr": stderr}
    if unrolled is not None:
        # the visitor's own text and its offsets back, the part of unroll_view.unroll1_restore_view the view keeps: it
        # holds neither the build's notes nor its unroll1 stamp, whose list of kernelscope: comments would run the
        # demangler outside the build's scopes and keep the symbols past the worker's sweep
        from .unroll_view import _restore_user_text
        _restore_user_text({"src_path": src}, art, unrolled)
    reply = {"ok": True, "view": view_of(art), "split": "off" if skipped else split, "split_skipped": skipped,
             "stages": stages}
    if made is not None:
        reply["compiler"] = made
    _keep(_KEPT, key, 200, reply)
    return 200, reply


def _kept_children() -> set:
    """The pids of the children a guest worker keeps across builds on purpose, all of them our own programs: the
    nvdisasm pipe daemons of inline SASS's word calls (rsi_core.nvdisasm.pipe_pids) and the ``sass serve`` engines
    that its warm kick and its binds start (sass_client.live_servers, :func:`warm_engines`)."""
    engines = getattr(sys.modules.get("sass_client"), "live_servers", None)
    return nvdisasm.pipe_pids() | {pid for _path, pid in (engines() if engines is not None else ())}


def _emptied(root: str) -> bool:
    """Remove everything in ``root``, where a build's compilers may write anywhere -> whether nothing stays."""
    try:
        names = os.listdir(root)
    except OSError:
        return False
    return all([toolbox.remove_tree(os.path.join(root, name)) for name in names])


# ---- inline SASS -----------------------------------------------------------------------------------------------------

def _inline_build(src: str, split: str, arch: str, cancel, preset: str) -> Tuple[dict, dict, Optional[dict]]:
    """``src``, a source with ``__sass__`` blocks -> (artifact, stages, split_skipped), its pure steps in order: the
    pre-pass's rewrite of its one file (inline_sass_build.rewrite_file, as a build's), phase A of the marked bytes
    (:func:`_marked_phase_a`), the authored text back on its artifact (inline_sass_build.inline_sass_restore_view),
    the patch in the preset the warm parent loaded, its oracle gate inline (driver.match_and_patch), and the
    analysis of the patched bytes on that artifact (edit._snapshot_cubin_variant), whose liveness listing runs
    beside the gate (patch.beside_apply). Before phase A it starts the engines a quiet spell stopped
    (:func:`warm_engines`), so that phase A covers them. Raises :class:`_Answer` for a refusal: of the blocks'
    syntax, of more than MAX_BLOCKS blocks, MAX_ROWS rows or a block's sched(...) of another preset, of a server
    without the scheduler's data (INLINE_OFF), or the engine's."""
    from . import inline_sass_build as prepass
    from .edit import _snapshot_cubin_variant
    from .inline_sass_ops import split_line_translation_of
    from .. import nvtools
    from ..inline_sass import driver, patch
    from ..inline_sass.errors import STAGE_CODES
    t0, scratch = time.monotonic(), os.path.dirname(src)
    with open(src, "rb") as f:
        data = f.read()
    rr, why = prepass.rewrite_file(data, MAIN, 0)
    if why is not None:
        raise _Answer(200, _engine_words(why[1].get("code", "syntax"), why[0], why[1].get("line"), scratch))
    manifest = rr.manifest.to_json()
    _check_blocks(manifest.get("blocks") or [], preset)
    info = prepass.new_prepass_info(MAIN)
    prepass.add_prepass_file(info, MAIN, data, rr, manifest)
    prepass_ms = round((time.monotonic() - t0) * 1000, 1)
    off = _inline_off()
    if off is not None:
        _log(f"guest_build: inline SASS is off on this server: {off[1]}")
        raise _Answer(200, {"ok": False, "stage": "inline-sass", "code": "guest_inline_sass_off",
                            "error": INLINE_COLD if FROM_COLD else INLINE_OFF, "cause": off[0]})
    kicks = warm_engines(arch)
    cubin = os.path.join(scratch, "unsplit.cubin")
    try:
        art, stages = _marked_phase_a(src, rr.marked, arch, cancel, cubin)
        stages["prepass_ms"] = prepass_ms
        if not art.get("compiled"):
            return art, stages, None
        prep = {"inline_sass": info, "arch": arch}
        prepass.mark_compiled_out(prep, art, cubin)
        art = prepass.inline_sass_restore_view(prep, art)
        skipped = {"why": INLINE_NO_SPLIT} if split == "quick" else None
        if not info["blocks"]:
            return art, stages, skipped        # every block compiled out: a plain build

        # beside the gate, the analysis's liveness listing of the patched bytes (-plr), which the view then reads from
        # the RAM memo. The EXIT drain check's listing (patch_cubin's -g -hex, about 0.4 s) stays after the gate: run
        # beside it too, it took the gate's nvdisasm slot, and the gate grew by what the drain saved
        plr = functools.partial(nvtools.warm_disasm, flags=nvtools.PLR_FLAGS)

        def patched():
            with patch.beside_apply(plr):
                return driver.match_and_patch(cubin, manifests=info["manifests"], arch=arch, mode=preset,
                                              workdir=os.path.join(scratch, "isass"), verify="inline",
                                              line_translation=split_line_translation_of(art),
                                              report_mode_diff=False)
        # the kicks end before the bind, whose assembler check would otherwise find the pipe daemon busy with the
        # kick's word and decode its own cold (about 0.3 s): a body-only edit's phase A, from the memo, covers nothing
        for thread in kicks:
            thread.join(max(0.0, WALL_S - (time.monotonic() - t0)))
        _in_time(cancel, "the patch")
        res = patched()
        if not res.ok and res.code == STAGE_CODES["unavailable"]:
            _in_time(cancel, "the patch's second try")
            res = patched()                    # a dead engine starts again at its next use
        stages["patch"] = dict(res.timings_ms)
        if not res.ok:
            raise _Answer(200, _engine_words(res.code, res.reason, res.detail.get("line"), scratch))
        _in_time(cancel, "the patched view")
        out = os.path.join(scratch, "patched.cubin")
        with open(out, "wb") as f:
            f.write(res.cubin_b)
        stages["view"] = {}
        art, _evidence = _snapshot_cubin_variant(None, "", out, label="", alias=[], lineage={"kind": "inline-sass"},
                                                 timings=stages["view"], analysis_only=True, base=art)
    finally:
        for thread in kicks:
            thread.join(max(0.0, WALL_S - (time.monotonic() - t0)))
    art = prepass.patched_view(art)
    stages["inline_ms"] = round((time.monotonic() - t0) * 1000, 1)
    return art, stages, skipped


#: the (arch, preset) pairs whose scheduler this worker found loadable from the fast-load cache (_unprepared)
_PREPARED: set = set()


def _unprepared(arch: str, preset: str) -> Optional[Tuple[int, dict]]:
    """The refusal of an inline build for ``arch`` in ``preset`` when this worker holds no such scheduler and the
    box's fast-load cache holds no tables and R/W tier to load it from (resident.fastload_ready, which builds
    nothing), else None. Building them takes about 7 GB and minutes (docs/release/HOT_UPDATE.md "The fast-load
    bake"), past a guest worker's memory limit and the op's 60 s, and the worker may write no cache, so it never
    tries: the visitor reads why in a few words at once, and plain CUDA for that arch builds as before. An arch
    lane's worker meets it where the release baked only the box's own arch's tables (docs/VISITOR_PREVIEW.md)."""
    from ..inline_sass import resident
    if (arch, preset) in _PREPARED or resident.scheduler_resident(arch, preset):
        return None
    if resident.fastload_ready(arch, preset):
        _PREPARED.add((arch, preset))
        return None
    _log(f"guest_build: the fast-load cache holds no {arch} {preset} tables, so its inline SASS is refused")
    # answered as INLINE_OFF is (_inline_tools): the server's state, never the visitor's source
    return 200, {"ok": False, "stage": "inline-sass", "code": "guest_arch_unprepared",
                 "error": f"Inline SASS for {arch} unavailable here.",
                 "tip": f"This server lacks {arch}'s scheduler tables. Plain CUDA still builds for {arch}."}


def _load_scheduler(arch: str, preset: str) -> None:
    """Load the scheduler in a worker spawned while the warm parent was not ready, or on a serve whose warm parent is
    off: about 4 to 6 s and 1.1 GiB, which its data limit leaves room for (start_worker), outside the build's WALL_S,
    since it is the worker's warm-up and not the visitor's build. The worker keeps it, so only its first inline
    build is slower, and what it holds after that build is its warm state, which its memory budget does not count
    (note_memory). A load that fails leaves the build's own steps to say why."""
    from ..inline_sass import resident
    if resident.scheduler_resident(arch, preset):
        return
    _log(f"guest_build: this worker holds no {arch} {preset} scheduler, so it loads one")
    try:
        resident.prewarm(arch, preset)
        _WORKER["warm"] = None
    except Exception as exc:            # noqa: BLE001 the patch answers in words
        _log(f"guest_build: the scheduler did not load: {type(exc).__name__}: {exc}")


def _in_time(cancel, before: str) -> None:
    """Raise BuildCancelled, which answers guest_timeout, once the build's WALL_S has passed."""
    if cancel():
        raise BuildCancelled(f"the build's wall clock, before {before}")


def _marked_phase_a(src: str, marked: bytes, arch: str, cancel, cubin: str) -> Tuple[dict, dict]:
    """Phase A of the marked bytes, written over ``src``, its cubin at ``cubin`` -> (artifact, stages). The worker
    keeps each as plain bytes (its artifact taken before any later step changes it, and its cubin), so a body-only
    edit, whose marked bytes are the same, reads a fresh copy and compiles nothing."""
    key = _content_key(arch, ["phase A", hashlib.sha256(marked).hexdigest()])
    kept = _hit(_KEPT, key)
    if kept is not None:
        entry = json.loads(kept)
        with open(cubin, "wb") as f:
            f.write(base64.b64decode(entry["cubin"]))
        return entry["artifact"], {"phase_a": "memo"}
    with open(src, "wb") as f:
        f.write(marked)
    t0 = time.monotonic()
    art, stages = _phase_a(src, arch, cancel, cubin)
    stages["phase_a_ms"] = round((time.monotonic() - t0) * 1000, 1)
    if art.get("compiled") and _whole(art):
        with open(cubin, "rb") as f:
            entry = {"artifact": art, "cubin": base64.b64encode(f.read()).decode()}
        _put(_KEPT, key, json.dumps(entry, separators=(",", ":")).encode())
    return art, stages


def warm_engines(arch: str) -> list:
    """Start what an inline build's bind uses that a fork or five idle minutes stopped, each on a thread of its own
    -> the threads: the resident assembler's ``sass serve`` (inline_sass_warm.start_assembler, which @guest1 also
    runs at its start, op_worker._prewarm_phases) and, inside the build's tool roots, the nvdisasm pipe daemon that
    the assembler's oracle check calls (one public word). Each inline build runs it before its phase A."""
    from rsi_core import nvdisasm
    from .inline_sass_warm import start_assembler
    return [_started(lambda: start_assembler(arch)), _started(lambda: nvdisasm.words([0], arch, cache=False))]


def _started(job) -> threading.Thread:
    def run():
        try:
            job()
        except Exception:               # noqa: BLE001 warm work only: the build's own step says what failed
            pass
    thread = threading.Thread(target=toolbox.carry(run), daemon=True, name="guest-inline-warm")
    thread.start()
    return thread


def _check_blocks(blocks: list, preset: str) -> None:
    """Refuse, in one sentence each, more than MAX_BLOCKS blocks, more than MAX_ROWS body rows, and a block whose
    sched(...) names a preset other than the guests' one."""
    from ..inline_sass.syntax import canonical_mode
    rows = sum(len(b.get("body") or []) for b in blocks)
    other = next((b for b in blocks if (b.get("options") or {}).get("sched") not in (None, preset)
                  and canonical_mode((b.get("options") or {}).get("sched")) != canonical_mode(preset)), None)
    if len(blocks) > MAX_BLOCKS:
        raise _Answer(*_refuse("guest_inline_sass_refused", f"The source has {len(blocks)} __sass__ blocks, over "
                                                            f"the {MAX_BLOCKS} a compile-only build takes."))
    if rows > MAX_ROWS:
        raise _Answer(*_refuse("guest_inline_sass_refused", f"The __sass__ blocks hold {rows} rows, over the "
                                                            f"{MAX_ROWS} a compile-only build takes."))
    if other is not None:
        raise _Answer(*_refuse("guest_inline_sass_refused",
                               f"Line {other['line']} asks for sched({other['options']['sched']}), but a "
                               f"compile-only build schedules every block with {preset}."))


def _engine_words(code, error, line, scratch: str) -> dict:
    """A refusal of the rewriter or the engine as a visitor reads it: its code and words, which name no server path
    (_messages), and the line it names."""
    return {"ok": False, "stage": "inline-sass", "code": str(code), "error": _messages(str(error or ""), scratch),
            **({"line": line} if isinstance(line, int) else {})}


def _inline_off() -> Optional[Tuple[str, str]]:
    """Why this server cannot patch a block, as (cause, the log's words), or None: the patch chain's missing part
    (inline_sass/patch.py unavailable), then "scheduler_data" for the scheduler's bundle (schedule.sched_available).
    The cause holds no path, so a visitor's refusal names it: the worker's log goes nowhere in the guest serve, and an
    outside check must tell the causes apart."""
    from .. import schedule
    from ..inline_sass import patch
    off = patch.unavailable()
    if off is not None:
        return off
    ok, why = schedule.sched_available()
    return None if ok else ("scheduler_data", why)


def _preset(data_dir: Optional[str]) -> str:
    """The preset a guest's blocks are scheduled with: the one the warm parent loaded for the serve whose data dir
    is ``data_dir`` (sched_setting.warm_preset, its settings or KG_SCHED_DEFAULT), so a guest sees what a signed-in
    person's default build shows there."""
    from .sched_setting import warm_preset
    return warm_preset(data_dir)


def _inline_tools(arch: str, preset: str) -> Optional[list]:
    """What a patch reads besides the source, for the worker's memo key: the preset, the engine's and cuda-edit's
    identities, the schema's digest, and the stat signatures of the scheduler bundle's files (rsi_core.identity);
    None when one cannot be read, which keeps and finds nothing."""
    from rsi_core import identity, paths
    from .. import schedule
    try:
        bundle = schedule.stall_modules("sass_sched")["sass_sched"].ArtifactBundle(data_dir=paths.sched_data_dir())
        return [preset, identity.tool(paths.sass_bin()), identity.tool(paths.cuda_edit()),
                identity.stat_digest(paths.schema_path(arch))[1],
                [identity.file_sig(p) for p in bundle.required_files(optional=True)]]
    except Exception:                   # noqa: BLE001 an unreadable input keys nothing
        return None


def _inline_reply_key(source: str, split: str, arch: str, preset: str, unroll: Optional[str]) -> Optional[str]:
    tools = _inline_tools(arch, preset)
    return None if tools is None else _content_key(arch, ["reply", source, split, *_unroll_part(unroll), tools])


def _unroll_part(unroll: Optional[str]) -> list:
    """What a reply's key adds for a build's ``unroll``: nothing for none, so a build without one keys as before."""
    return [] if unroll is None else ["unroll", unroll]


def _whole(art) -> bool:
    """Whether every function of a built artifact has its flow, which a listing that failed or hit a bound leaves
    out, so a memo never keeps a degraded build. A worker's reply is data, so a view that is no artifact is not whole."""
    functions = (art.get("functions") or {}) if isinstance(art, dict) else None
    return isinstance(functions, dict) and all(isinstance(f, dict) and f.get("flow") is not None
                                               for f in functions.values())


def _log(line: str) -> None:
    try:
        print(line, flush=True)
    except (OSError, ValueError):               # a serve whose log reader is gone still answers
        pass


# ---- the memos of replies: the serve's, and a worker's for inline SASS ----------------------------------------------

#: each kept reply of a plain build, by its content key (_reply_key), in the serve: shared by both lanes, so an
#: unchanged Build, or the example every visitor builds first, is answered with no worker, queue or busy refusal. The
#: serve outlives every worker, so an entry also goes LIFE_S after it was made, however often it is used
_REPLIES = forksafe.fresh(serve_mode.LastUse(lock=forksafe.fresh(threading.Lock()), timed=True, max_age=LIFE_S))
#: a guest worker's own: each inline build's reply and phase A (_marked_phase_a)
_KEPT = forksafe.fresh(serve_mode.LastUse(lock=forksafe.fresh(threading.Lock())))


def _hit(table, key: Optional[str]) -> Optional[bytes]:
    """The plain bytes ``table`` keeps under ``key``, a use of them, or None. A hit is the caller's to copy."""
    if key is None:
        return None
    with table.lock:
        return table.hit(key)


def _put(table, key: Optional[str], data: bytes) -> None:
    """Keep ``data`` in ``table``, the newest of at most REPLIES_MAX entries and REPLY_BYTES_MAX bytes."""
    if key is not None and len(data) <= REPLY_BYTES_MAX:
        with table.lock:
            table.put(key, data, max_items=REPLIES_MAX, max_bytes=REPLY_BYTES_MAX)


def arch_of(cfg) -> str:
    """The serve's own arch, which a guest build naming none compiles for: the arch a request naming none gets
    (validate._validated_arch), else cfg.arch."""
    from .validate import _validated_arch
    arch, err = _validated_arch({}, cfg)
    return arch if err is None and arch else cfg.arch


def build_arch(body: dict, own: str, extra: int = 0) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """The arch a body that :func:`refusal` passed compiles for, which dispatch names so its memo key holds it ->
    (arch, None) or (None, the refusal): the body's ``arch``, else ``own``, the serve's (:func:`arch_of`). A source
    with ``__sass__`` blocks builds for ``own``, the one arch whose scheduler the warm parent holds, and for another
    only on a serve with ``extra`` arch lanes (srv.guest_extra_arches, the guest serve's N), each of which adds about
    SCHEDULER_BYTES (docs/VISITOR_PREVIEW.md "Compile only"). Another arch this box's nvcc does not build
    (validate.compile_arches) is refused too, rather than failing in the compile."""
    arch = body.get("arch") or own
    from rsi_core.distribution import advanced_refusal
    if (why := advanced_refusal(arch)) and inline(body):
        return None, _refuse("cuda_only_arch", why)
    if arch != own and not extra and inline(body):
        return None, _refuse("guest_inline_sass_arch", f"Inline SASS builds only for this box's arch, {own}.")
    if arch != own and _built_arches() and arch not in _built_arches():
        return None, _refuse("guest_arch_unbuilt", f"This box's compiler does not build for {arch}.")
    # a release this box lacks, or one too old for the arch, as a person's build refuses it
    from .validate import release_refusal
    refused = release_refusal(body.get("cuda"), body.get("compiler"), arch)
    if refused is not None:
        return None, refused
    return arch, None


#: the arches this serve's nvcc builds, asked once in this process (_built_arches): None until asked
_BUILT_ARCHES: list = [None]
_BUILT_LOCK = threading.Lock()


def _built_arches() -> frozenset:
    """The arches this serve's nvcc builds (validate.compile_arches), asked once in this process under a lock, an
    answer of none included, which leaves the compile to decide. validate asks again after a failed ask, each time with
    a nvcc run of up to 10 s, and dispatch asks before a slot, so asking there for each build would run outside the
    guest lanes' limits."""
    with _BUILT_LOCK:
        if _BUILT_ARCHES[0] is None:
            from .validate import compile_arches
            _BUILT_ARCHES[0] = frozenset(compile_arches())
        return _BUILT_ARCHES[0]


def _content_key(arch: str, parts: list) -> Optional[str]:
    """The key of what a build reads: ``arch`` itself, ``parts``, the flags, the build memo's request-free inputs for
    ``arch`` (buildmemo.static_material: the compilers', nvdisasm's and the header libraries' identities, the
    toolchain's environment and the package's code, each re-read when its files' stat moves), and the headers a guest
    source can reach (header_fingerprint). None, which keeps and finds nothing, while a tool cannot say who it is, a
    header root cannot be read, or that environment adds an include directory, whose files no key holds."""
    import shlex
    from ..toolchain_identity import UNREADABLE
    from .buildmemo import memoizable, static_material
    tools, headers = static_material(arch), header_fingerprint()
    env = tools["toolchain_env"]
    if headers is None or UNREADABLE in json.dumps(tools) \
            or any(env.get(v) for v in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH")) \
            or not all(memoizable(shlex.split(env.get(v) or ""))[0] for v in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")):
        return None
    # the arch by name: its inputs above name it only through a fingerprint of its latency tables,
    # which two arches with the same tables share, and a guest build names any
    # of GUEST_ARCHES
    blob = json.dumps([arch, *parts, FLAGS, tools, headers], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8", "surrogatepass")).hexdigest()


#: the fingerprint of the headers a guest build can reach, as this process last took it (header_fingerprint)
_HEADERS = {"pid": None, "print": None}


def header_fingerprint(fresh: bool = False) -> Optional[str]:
    """A fingerprint of every file in the include trees a guest source's compile searches, the toolkit's (its CCCL
    inside) and the host compiler's (library_sources.roots), by path, size, mtime, ctime and inode: what a toolkit
    header includes is a build input that nvcc's identity does not cover. Its
    walk of about 8,000 files takes about 55 ms, so a process takes it once (a guest worker at its start, the serve at
    its first guest build) and again with ``fresh``: the serve at each upkeep turn while visitors build (upkeep), and a
    worker told the serve's moved (_op_guest_build). A header edited in place is therefore seen by the next upkeep
    turn, within 10 s. -> its hex, or None when a root cannot be read."""
    if fresh or _HEADERS["pid"] != os.getpid():
        _HEADERS.update(pid=os.getpid(), print=_walk_headers())
    return _HEADERS["print"]


def _walk_headers() -> Optional[str]:
    def fail(exc):
        raise exc
    tops = sorted({d for root, d, _label in library_sources.roots()
                   if root in (library_sources.TOOLKIT, library_sources.HOST)})
    digest, seen = hashlib.sha256(), set()
    try:
        for top in tops:
            for d, dirs, names in os.walk(top, onerror=fail, followlinks=True):
                if os.path.realpath(d) in seen:
                    dirs[:] = []
                    continue
                seen.add(os.path.realpath(d))
                dirs.sort()
                for name in sorted(names):
                    st = os.stat(os.path.join(d, name))
                    digest.update(os.fsencode(os.path.join(d, name)) + b"\0%d %d %d %d\n" % (
                        st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino))
    except OSError:
        return None
    return digest.hexdigest() if tops else None


def _picked_default(compiler: Optional[str], release: Optional[str]) -> bool:
    """Whether a guest build compiles as every guest build did before the compiler pick: ``auto`` on the pinned
    release. Only such a build's reply is kept, because the memo's key names the pinned toolkit's tools alone."""
    from rsi_core import toolkit
    return (compiler or "auto") == "auto" and (release or toolkit.RELEASE) == toolkit.RELEASE


def _reply_key(body: dict) -> Optional[str]:
    """The content key of a plain guest build: its source, its split, its unroll and the arch dispatch named
    (build_arch). None, so nothing is kept or found, for a build that picked its compiler (_picked_default)."""
    if not _picked_default(body.get("compiler"), body.get("cuda")):
        return None
    return _content_key(body["_arch"], [body["source"], body["split"], *_unroll_part(body.get("unroll"))])


def remembered(body: dict) -> Optional[dict]:
    """The reply a plain build of the very same content gave in the last serve_mode.LAST_USE_S, as a fresh copy
    whose ``stages`` says it came from the memo, or None (dispatch, before it takes a slot). A build with blocks is
    its worker's to answer (build). It stamps the body with the key its inputs have now (``_key``), the one
    :func:`remember` keeps the reply under: a header that moves while the build runs, and that the serve's upkeep
    takes before the reply is kept, leaves the reply under the inputs it was built from, never under the new
    ones."""
    _LAST_BUILD[0] = time.monotonic()
    serve_mode.sweep()
    body["_key"] = key = None if inline(body) else _reply_key(body)
    data = None if not _REPLIES or key is None else _hit(_REPLIES, key)
    return None if data is None else dict(json.loads(data), stages={"memo": True})


#: when this serve last took a guest build (remembered)
_LAST_BUILD: list = [None]


def upkeep(arch: Optional[str], warm: bool) -> None:
    """The serve's guest upkeep at each turn of its maintenance loop (worker_pool.tend_guest_lanes): its memo drops
    what no build used for serve_mode.LAST_USE_S, and while it keeps the guest lanes warm (``warm``) or took a guest
    build in that time, it reads the memo key's inputs for ``arch`` here rather than first in a visitor's dispatch,
    and the headers' fingerprint afresh (header_fingerprint). A serve no visitor uses reads neither, so it never loads
    libclang for them."""
    serve_mode.sweep()
    last = _LAST_BUILD[0]
    if arch and (warm or (last is not None and time.monotonic() - last < serve_mode.LAST_USE_S)):
        from .buildmemo import static_material
        static_material(arch)
        header_fingerprint(fresh=True)


def remember(body: dict, code: int, reply) -> None:
    """Keep a plain build's reply for :func:`remembered` (dispatch, after the build), by :func:`_keep`'s rule,
    under the key remembered took before the build (``_key``; none, so nothing is kept, without it). Only a 200 is
    ever kept, so any other answer returns before ``source`` is read: the key gate's 400 answers a body that may
    have none."""
    if code == 200 and not inline(body):
        _keep(_REPLIES, body.get("_key"), code, reply)


def _keep(kept: serve_mode.LastUse, key: Optional[str], code: int, reply) -> None:
    """Keep a built reply in ``kept``: only a whole one, never one that depends on timing or load (a split skipped
    for any reason outside CONTENT_SKIPS, a function without its flow), a compile error, a refusal, a timeout or a
    failure, nor one from a memo, one over REPLY_BYTES_MAX or one whose tools cannot say who they are."""
    if code != 200 or not isinstance(reply, dict) or reply.get("ok") is not True:
        return
    skipped, stages = reply.get("split_skipped"), reply.get("stages")
    if (skipped is not None and (skipped or {}).get("why") not in CONTENT_SKIPS) or (stages or {}).get("memo") \
            or not _whole(reply.get("view") or {}):
        return
    _put(kept, key, json.dumps({k: reply.get(k) for k in ("ok", "view", "split", "split_skipped")},
                               separators=(",", ":")).encode())


#: a build whose worker died in it runs once more only within this long of its start, so that the second try, with a
#: WALL_S of its own, still answers inside the door's 60 s (S6c's HOP_TIMEOUT_S)
RETRY_WITHIN_S = 30.0
#: the content whose build a worker died in, in the serve (retry_after_death), at most REPLIES_MAX of them
_CRASHED = forksafe.fresh(serve_mode.LastUse(lock=forksafe.fresh(threading.Lock()), timed=True))


def retry_after_death(body: dict, code: int, reply, elapsed_s: float) -> bool:
    """Whether dispatch runs a build once more, on a fresh worker, after the worker it ran on died in it: only when
    that worker had served an earlier build (op_runner says so, WORKER_SERVED), which points at what it kept rather
    than at this source; only within RETRY_WITHIN_S; and never for content a worker died in before, so a source that
    kills its worker on purpose costs one worker, not two. The content is noted either way."""
    from .op_worker import WORKER_SERVED
    served = reply.pop(WORKER_SERVED, None) if isinstance(reply, dict) else None
    if code != 500 or served is None:
        return False
    key = hashlib.sha256(json.dumps([body.get("source"), body.get("split"), body.get("unroll")])
                         .encode("utf-8", "surrogatepass")).hexdigest()
    with _CRASHED.lock:
        before = key in _CRASHED
        _CRASHED.put(key, True, max_items=REPLIES_MAX)
    return served is True and not before and elapsed_s < RETRY_WITHIN_S


def plain_failure(code: int, reply) -> Tuple[int, dict]:
    """A guest build's answer as the visitor reads it (dispatch): a reply of this op's own (a build, a refusal, a
    compile error, the wall clock, a busy compiler, each coded guest_*) and any answer under 500 as it is, and any
    other failure, whose words are the server's (an exception's type and text, a worker's exit code), as
    :data:`FAILED`. The serve's log keeps those words."""
    if code < 500 or not isinstance(reply, dict) or str(reply.get("code") or "").startswith("guest_"):
        return code, reply
    _log(f"guest_build: answered {code} as FAILED for: {reply.get('error')}")
    return code, {"ok": False, "stage": "internal", "code": "guest_failed", "error": FAILED}


def _op_guest_build(cfg, body: dict) -> Tuple[int, dict]:
    """Compile one CUDA file for a visitor's compile-only preview, keeping nothing, and answer its SASS with lineinfo
    as a view the page draws (the web page's op: agents build with propose_version). Dispatch refused a body that
    may not build (refusal), answered one it had built in the last LAST_USE_S, and named the arch, before this worker
    took it, with the fingerprint of the headers as the serve last took it (``_headers``): one other than this
    worker's has it take its own again (header_fingerprint). Its reply tells the serve the private memory the worker
    held after its last one (note_memory), and asks the serve to retire the worker after it when this build left a
    process running or what it could not remove (build)."""
    from .op_worker import RETIRE_WORKER, WORKER_PRIVATE
    if body.get("_headers") not in (None, header_fingerprint()):
        header_fingerprint(fresh=True)
    code, reply = build(body["source"], body["split"], body.get("_arch") or arch_of(cfg), cfg.data_dir,
                        compiler=body.get("compiler"), release=body.get("cuda"), unroll=body.get("unroll"))
    if _WORKER["pid"] == os.getpid():
        reply[WORKER_PRIVATE] = _WORKER["private"]
        if _WORKER["left"]:
            reply[RETIRE_WORKER] = "a guest build left a process running or what its worker cannot remove"
    return code, reply
