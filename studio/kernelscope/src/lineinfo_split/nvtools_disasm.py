"""Every nvdisasm pass, through the door rsi_core.nvdisasm (nvtools.py:nvdisasm_raw and disasm): the
bounds each pass runs under, the listings derived from another pass over the same bytes, the listings of a
build's twin cubins and of a cubin that differs only in scheduling bits, which are rendered instead of run,
and the memo of parsed -gi listings. nvtools.py re-exports every name here.

Tests patch names on nvtools.py, so the code here reads each name a test patches, and refusal_key,
refused_before, remember_refusal and _sassedit, which nvtools.py keeps, through :func:`_nv` when it runs.
"""
from __future__ import annotations

import collections
import concurrent.futures as _cf
import contextlib
import contextvars
import functools
import hashlib
import os
import re
import stat
import sys
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from rsi_core import cudaparsers_native as _cp_native
from rsi_core import forksafe
from rsi_core import nvdisasm as _nvd
from rsi_core.elf_sections import sections as elf_sections

from . import operation_budget as budget_clock, stages, toolbox, twin_listing
from .nvtools_parse import DisasmError, Insn


def _nv():
    """nvtools.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import nvtools
    return nvtools


# ---- the bounds every nvdisasm pass runs under ------------------------------------------------
# A pass that grows without bound (CUDA 13.4's -gi on some line tables that cuda-edit's line-map
# rewrote) once ran for 1 h 48 min in a serve worker and reached 9 GB, which pushed the serve's
# cgroup over memory.high and stalled every process in it. Its only bounds were the op's budget,
# which for ktime is a GPU dispatch deadline, and the door's default cap (32 GiB on a big box).
# The address-space bound is the kernel's own limit on the child, so it holds even while a
# throttled cgroup delays every timer; the wall bound is the pass's own, apart from the op's.

VCAP_ENV = "KSCOPE_NVDISASM_VCAP_MB"
TIMEOUT_ENV = "KSCOPE_NVDISASM_TIMEOUT_S"
_VCAP_MB_MAX = 8192
_VCAP_RAM_SHARE = 0.5
_VCAP_MB_FLOOR = 256
# TE.26's one-function -gi pass over an 84 MB library cubin took well under a minute
_TIMEOUT_BASE_S = 60.0
_TIMEOUT_S_PER_MIB = 10.0

#: an allocation the address-space bound refused, in nvdisasm's words (the door's)
ALLOC_FAILED_RE = _nvd.process.ALLOC_FAILED_RE

# An unbudgeted pass may wait this long for a box-wide nvdisasm slot before its run starts: the
# run has its own bound (run_timeout), and a busy box once queued a build for 139 s.
_ADMISSION_WAIT_S = 300.0

#: what a bound breach of a -gi pass adds: the cause seen so far, and what still reads the cubin
GI_MELT_WORDS = ("CUDA 13.4's nvdisasm -gi grows without bound on some line tables that "
                 "cuda-edit's line-map rewrote (an inline-call marker at an address that has no "
                 "row of its own); the plain -g pass reads the same cubin, with its source lines "
                 "but without inline chains")


def nvdisasm_vcap_mb() -> int:
    """The address-space bound of one nvdisasm run in MB: $KSCOPE_NVDISASM_VCAP_MB, else
    min(8192 MB, half of the hard memory limit or RAM), at least 256 MB. memory.high throttles
    but bounds no address space."""
    env = os.environ.get(VCAP_ENV)
    if env:
        try:
            v = int(env)
            if v > 0:               # 0 or less would turn the bound off: the default instead
                return v
        except ValueError:
            pass
    try:
        from rsi_core import proc as _rproc
        ram = int(_rproc.effective_ram_bytes(soft=False))
    except Exception:       # noqa: BLE001 — a broken read keeps the fixed bound
        ram = 0
    if ram <= 0:
        return _VCAP_MB_MAX
    return max(_VCAP_MB_FLOOR, min(_VCAP_MB_MAX, int(ram * _VCAP_RAM_SHARE) >> 20))


def nvdisasm_timeout_s(cubin) -> float:
    """The wall bound of one nvdisasm run over ``cubin`` (a path or the bytes):
    $KSCOPE_NVDISASM_TIMEOUT_S, else 60 s plus 10 s per MiB of input."""
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    if raw:
        try:
            v = float(raw)
            if 0 < v < float("inf"):
                return v
        except ValueError:
            pass
    try:
        size = len(cubin) if isinstance(cubin, (bytes, bytearray)) else os.path.getsize(cubin)
    except (OSError, TypeError, ValueError):
        size = 0
    return _TIMEOUT_BASE_S + _TIMEOUT_S_PER_MIB * size / (1 << 20)


_TIGHTER: "contextvars.ContextVar[Optional[Tuple[int, float]]]" = \
    contextvars.ContextVar("nvdisasm_tighter_bounds", default=None)


@contextlib.contextmanager
def tighter_bounds(vcap_mb: int, timeout_s: float):
    """Passes inside run under at most these bounds: for a pass whose answer is optional (a
    refusal's source lines), which should give up long before a pass a build needs."""
    token = _TIGHTER.set((int(vcap_mb), float(timeout_s)))
    try:
        yield
    finally:
        _TIGHTER.reset(token)


def nvdisasm_bounds(cubin: str) -> Tuple[int, float]:
    """``(address-space MB, wall s)`` of one pass over ``cubin``."""
    vcap_mb, limit_s = _nv().nvdisasm_vcap_mb(), nvdisasm_timeout_s(cubin)
    tight = _TIGHTER.get()
    if tight is not None:
        vcap_mb, limit_s = min(vcap_mb, tight[0]), min(limit_s, tight[1])
    return vcap_mb, limit_s


def bounded_pass(cubin: str, ask: Tuple[str, ...], data: Optional[bytes] = None,
                 exe: Optional[str] = None, fresh: bool = False):
    """One nvdisasm run through the door under KernelScope's bounds -> ``(outcome, bound,
    vcap_mb, limit_s)``; ``bound`` is "memory", "time" or None. The wall bound is the run's own
    (run_timeout), never spent by the wait for a slot; the call as a whole stops at the op's
    budget, and its expiry raises BudgetExpired. ``data``: the cubin's bytes, already read, which
    the run reads instead of the path; ``exe``: the nvdisasm to run instead of the configured one.
    A stall-only variant's listing is rendered instead of run when it can be, by the door's producer
    (_ctrl_maker), which the door tries on a miss before the run. ``fresh``: nvdisasm runs whatever the door holds, with no producer, and nothing is
    kept: a check of a listing made some other way (_run_check) must be nvdisasm's own run, and the
    door files a producer's text under the same key as a run's. Raises
    rsi_core.nvdisasm.Unavailable."""
    vcap_mb, limit_s = _nv().nvdisasm_bounds(cubin)
    gen = stages.generation()               # a run counts in the op it began in
    o = _nvd.disasm(cubin if data is None else data, *ask, exe=exe,
                    timeout=budget_clock.left(limit_s + _nv()._ADMISSION_WAIT_S),
                    run_timeout=limit_s, mem_cap=vcap_mb << 20, soft=True, cache=not fresh,
                    make=None if fresh else _ctrl_maker(cubin, ask, data))
    _count_run(ask, o, gen)
    if o.error in ("timeout", "admission-timeout"):
        budget_clock.left()                  # the op's budget ran out: that is the failure
    # a run-timeout is the run's own bound, whatever the budget did meanwhile; a run that met its memory cap exits
    # ("exit:1", Memory allocation failure) or aborts on std::bad_alloc ("signal:-6")
    bound = ("time" if o.error == "run-timeout"
             else "memory" if (o.error or "").startswith(("exit:", "signal:")) and _memory_breach(o)
             else None)
    return o, bound, vcap_mb, limit_s


def lists_clean(src) -> bool:
    """Whether the version snapshot's -gi -hex pass lists ``src`` (a path or the bytes) with exit 0 and no
    error line, under the snapshot's bounds and under the door key its pass asks for. The inline SASS oracle
    gate takes this answer (edit_cli.gate_listing), because -gi decodes every word as -g does, so the
    snapshot's listing is already there. A pass that fails or hits a bound answers False, and the gate
    then runs its own -g -hex pass, so a line table that melts -gi still gets the snapshot's refusal. A bound
    the pass hit is kept, so the next apply of those bytes does not wait for it again, and a pass whose nvdisasm
    binary was replaced while it ran answers False, as the gate's own pass refuses then. The answer is the
    door's -gi -hex pass over the whole cubin: nvdisasm's run, or, for bytes that differ only in scheduling bits
    from bytes the gate accepted, the door's stall-only rendering from their listing (_ctrl_maker, as in
    release r16). An instruction variant's rendered listing (variant_listing_on) is only compared with it."""
    ask = disasm_flags(encodings=True, inline_info=True)
    if isinstance(src, (bytes, bytearray)):
        data = src
    else:
        with open(src, "rb") as f:
            data = f.read()
    budget_clock.left()     # raises BudgetExpired: a remembered refusal must not start the gate's own pass past it
    key = _nv().refusal_key(hashlib.sha256(data).hexdigest(), ask, *_nv().nvdisasm_bounds(src))
    refused = _nv().refused_before(key)
    budget_clock.left()     # hashing, oracle identity and the refusal read spend the same budget
    if refused:
        return False
    rendered = _render_variant(data)
    binary = _nvd.identity_key()        # raises Unavailable: the gate's own pass then says no binary judged
    o, bound, _vcap_mb, _limit_s = _nv().bounded_pass(src, ask)
    _nv().remember_refusal(key, bound)
    if o.error is None and _same_binary_since(binary) is False:
        return False                    # replaced mid-pass: the gate's own pass judges under the binary now
    if rendered is not None:
        _compare_rendering(rendered, o)
    if o.error is None and variant_listing_on() and (se := sys.modules.get("kerneltools.sassedit")) is not None:
        # The gate keeps bytes for their variants only when it judges bytes, but a gate handed a path (one with
        # no memfd) does not, so the bytes this pass listed are kept here, from the door's listing.
        se.ctrl_keep_listed(data)
        _warm_words(se, data, o.text)
    return o.error is None


def _same_binary_since(binary) -> bool:
    """Whether the nvdisasm in use is still the one whose identity key was ``binary``; False when it cannot be
    read now either."""
    try:
        return _nvd.identity_key() == binary
    except _nvd.Unavailable:
        return False


# An inline SASS patch that changes an instruction but not the cubin's length makes an instruction variant of
# the build or patch before it. Its -gi -hex listing can be rendered from that cubin's listing and one
# word-mode call (kerneltools ctrl_render_variant). Such a rendering once let the oracle gate accept the bytes
# by their words while nvdisasm's own pass checked it in the background, but every record of the patch (the
# history's "passed", the verification store, KernelBox's verdict store, the version) was then written before
# that pass ended, so the gate now always waits for nvdisasm's own pass, and the rendering is only compared
# with it (docs/perf/EDIT_LOOP.md, section 13). $KSCOPE_VARIANT_LISTING=1 turns that comparison on, with the
# warm-up of the word decoder the next variant's rendering reads with; it is off by default.
VARIANT_ENV = "KSCOPE_VARIANT_LISTING"


def variant_listing_on() -> bool:
    """Whether instruction variants are rendered beside the gate's pass ($KSCOPE_VARIANT_LISTING=1)."""
    return os.environ.get(VARIANT_ENV) == "1"


def _render_variant(data: bytes) -> Optional[str]:
    """The -gi -hex listing of ``data`` rendered as an instruction variant of bytes the gate accepted before,
    from their listing as the door holds it, or None. The gate's own pass runs anyway and decides, so this
    only gives _compare_rendering something to compare."""
    if not variant_listing_on() or (se := _nv()._sassedit()) is None \
            or len(data) > _nv()._DERIVE_MAX_CUBIN_BYTES:
        return None
    key, _exe = _derived_key(data, _GI_HEX, _scope())
    if key is None or _nvd.stored(data, *_GI_HEX, tag=key[1], touch=False) is not None:
        return None                         # nothing kept, or the door answers the pass itself

    def held(other: bytes) -> Optional[str]:
        return _nvd.stored(other, *_GI_HEX, tag=key[1], max_bytes=_nv()._DERIVED_MAX_BYTES // 4, touch=False)
    return se.ctrl_render_variant(data, key[1], held)


def _compare_rendering(text: str, o) -> None:
    """Count how a rendering of an instruction variant compared with nvdisasm's own pass ``o`` over the same
    bytes, under ``counters.nvdisasm["-gi -hex"]``: "render-agreed", "render-differed" (the pass listed them
    otherwise) or "render-refused" (the pass refused bytes whose words word mode read as legal). Only the
    pass's own listing and verdict are ever used."""
    how = ("render-refused" if o.error is not None else "render-agreed" if o.text == text
           else "render-differed")
    _note_pass(_GI_HEX, how, stages.generation())
    if how != "render-agreed":
        print(f"[nvtools] an instruction variant's rendered listing {how[7:]} from nvdisasm's own pass",
              file=sys.stderr, flush=True)


def _warm_words(se, data: bytes, text: str) -> None:
    """Start the word decoder the next variant's rendering reads with (kerneltools ctrl_warm_words) on a
    thread of its own, outside the op's timings, with the op's tool roots."""
    def run():
        with stages.detached(), contextlib.suppress(Exception):
            se.ctrl_warm_words(data, text)
    threading.Thread(target=toolbox.carry(run), daemon=True, name="lis-warm-words").start()


def _note_pass(flags: Tuple[str, ...], how: str, gen: int, total: Optional[str] = None) -> None:
    """Count one nvdisasm pass in the timings of the op whose generation is ``gen``, under
    ``counters.nvdisasm[flags][how]``. When the door answered, the row is the flags it was asked
    for, which are the flags nvdisasm runs (a plain -g pass runs as -g -hex); otherwise it is the
    pass's own. The door's answers are "run", "failed" (nvdisasm ran and failed) and "not run"
    (the call failed before nvdisasm started), counted where the door was asked (bounded_pass)
    with every run added to ``counters.nvdisasm_runs``; and "memo" or "store" when the door held
    the listing, or "borrowed" when that listing was a twin original's run. A pass answered
    without the door is "derived" (from another listing of the same bytes), "rendered" (from
    the other twin's listing, or a cubin's that differs in scheduling bits alone) or "kept" (one
    derived or rendered earlier, which nvtools keeps), "checked" (a twin's listing that nvdisasm's own
    pass checked: the rendering it agreed with, or its own listing that replaced it); "render-agreed", "render-differed" and
    "render-refused" say how an instruction variant's rendering compared with the gate's own pass
    (_compare_rendering), which ran anyway. The pass that checks a twin rendering (_run_check) is a
    run like any other. Only
    passes through nvtools count: a memo above nvdisasm_raw that keeps parsed rows (sassflow's
    liveness tables, the parsed -gi rows) answers without asking, and the oracle gate's own -g -hex
    pass and the raw-word decodes call the door themselves. The counts are exact for a synchronous build,
    whose one reply covers both phases, and a lower bound for a phased one, because the runs phase
    B starts after the phase-A reply land in neither reply."""
    stages.tally("nvdisasm", " ".join(flags) or "(plain)", how, gen=gen, total=total)


def _count_run(ask: Tuple[str, ...], o, gen: int) -> None:
    """Count the door's answer to ``ask`` when nvdisasm ran for it, or when the call failed
    before it started. A listing with error lines ran to exit 0, so it is a run; the door's memo
    and store answers are counted by the pass that asked."""
    how = _nvd.answered_by()
    if how == "failed" and o.error == "error-lines":
        how = "run"
    if how in ("run", "failed"):
        _note_pass(ask, how, gen, total="nvdisasm_runs")
    elif how == "made":
        _note_pass(ask, "rendered", gen)
    elif how is None and o.error is not None:
        _note_pass(ask, "not run", gen)


def _memory_breach(o) -> bool:
    """Did the run die on the address-space bound? Only nvdisasm's own words say so: a bare
    abort or fault can be any crash."""
    return bool(ALLOC_FAILED_RE.search(str(o.stderr or "")))


def _bound_words(bound: str, ask: Tuple[str, ...], cubin: str, o, vcap_mb: int,
                 limit_s: float) -> str:
    shown = " ".join(ask)
    if bound == "memory":
        first = (str(o.stderr or "").strip().splitlines() or ["no stderr"])[0][:200]
        words = (f"nvdisasm {shown} on {cubin!r} hit CUDA Explorer's {vcap_mb} MB address-space "
                 f"bound and stopped (exit {o.returncode}: {first}); {VCAP_ENV} raises the bound")
    else:
        words = (f"nvdisasm {shown} on {cubin!r} ran past CUDA Explorer's {limit_s:g} s bound and "
                 f"was killed; {TIMEOUT_ENV} raises the bound")
    return words + (". " + GI_MELT_WORDS if "-gi" in ask else "")


def warm_disasm(cubin: str, flags: Tuple[str, ...]) -> None:
    """One nvdisasm pass into the door's store and memo, swallowing every failure. It runs the
    pass nvdisasm_raw would ask for but not the hex strip, whose text nobody reads here (on a
    26k-row megakernel that was 52 MB of regex per warmed pass)."""
    with contextlib.suppress(Exception):
        if os.path.isfile(cubin):
            _nv().bounded_pass(cubin, _ask_of(tuple(flags)))


def prefetch_disasm(jobs: Iterable[Tuple[str, Tuple[str, ...]]],
                    max_workers: int = 8) -> None:
    """Run several nvdisasm passes concurrently into the door's store and memo. The pool is joined,
    so each pass runs under the op's budget and cancel (toolbox.carry_op, one per pass)."""
    jobs = [(c, tuple(f)) for c, f in jobs if os.path.isfile(c)]
    if len(jobs) < 2:
        return
    with _cf.ThreadPoolExecutor(max_workers=min(len(jobs),
                                                max_workers)) as ex:
        for c, f in jobs:
            ex.submit(toolbox.carry_op(_nv().warm_disasm), c, f)


#: plain passes whose text is the ``-hex`` pass minus its hex comments
_PLAIN_OF_HEX = (("-g",), ("-gi",))
_HEX_COMMENT_TAIL_RE = re.compile(r"\s*/\*\s*0x[0-9a-fA-F]+\s*\*/$")
_HEX_COMMENT_ONLY_RE = re.compile(r"^\s*/\*\s*0x[0-9a-fA-F]+\s*\*/\s*$")


def _ask_of(flags: Tuple[str, ...], twin: bool = True) -> Tuple[str, ...]:
    """The flags nvdisasm runs for a pass: a plain -g/-gi pass runs as its -hex twin."""
    return flags + ("-hex",) if twin and flags in _PLAIN_OF_HEX else flags


def _strip_hex(text: str) -> str:
    """``-g[i] -hex`` text -> ``-g[i]`` text, byte-identical to nvdisasm's own (pinned by
    tests/test_pipeline_parallel.py). Both patterns need the comment's closing ``*/``, so a line
    without one is kept as is: -gi's inline-info rows, 4 in 5 of a deep kernel's 270k lines."""
    out = []
    for ln in text.split("\n"):
        if "*/" in ln:
            if _HEX_COMMENT_ONLY_RE.match(ln):
                continue
            ln = _HEX_COMMENT_TAIL_RE.sub("", ln)
        out.append(ln)
    return "\n".join(out)


#: -g passes that the -gi pass of the same cubin also answers (plain_of_inline)
_PLAIN_OF_INLINE = {("-g",): ("-gi",), ("-g", "-hex"): ("-gi", "-hex")}
# The derivation is Python over every row (0.4 s for the llama1b megakernel's 2 MB cubin), while a
# -g run of its own is a process beside the -gi one. A small cubin's runs are almost all
# nvdisasm's start-up, so that is where one run fewer pays.
_DERIVE_MAX_CUBIN_BYTES = 1 << 20
_LINE_ROW = "\t//## File "
_FILE_ROW_PATH = re.compile(r'"([^"\n]*)", line \d+')


def line_table_paths(listing: str) -> set:
    """Every source path a -gi listing's "//## File" rows name, each "inlined at" frame's too,
    since project-first attribution moves a row onto any frame of its inline chain. A #line can
    name any path, so a reader resolves each through toolbox.visible_path, and one a person's read
    jail hides reads as a missing file would (pipeline_rows._path_keys, verify's proof)."""
    out: set = set()
    for line in listing.splitlines():
        if "//## File" in line:
            out.update(_FILE_ROW_PATH.findall(line))
    return out


#: -gi text -> -g text (the door's own, which the oracle gate shares)
plain_of_inline = _nvd.plain_of_inline


_GI_HEX = ("-gi", "-hex")
#: the passes that a -gi -hex listing of the same bytes answers (derive_listing)
_FROM_GI_HEX = frozenset({("-g",), ("-g", "-hex"), ("-gi",), ()})


def _derive_listing_py(text: str, want: Tuple[str, ...]) -> Optional[str]:
    if want == ("-gi",):
        return _strip_hex(text)
    if want == ("-g", "-hex"):
        return plain_of_inline(text)
    g = plain_of_inline(_strip_hex(text))
    if want == ("-g",) or g is None:
        return g
    rows = g.split("\n")
    if any("//##" in ln and not ln.startswith(_LINE_ROW) for ln in rows):
        return None
    return "\n".join(ln for ln in rows if not ln.startswith(_LINE_ROW))


def derive_listing(text: str, have: Tuple[str, ...], want: Tuple[str, ...]) -> Optional[str]:
    """nvdisasm's ``want`` listing of a cubin, derived from its ``have`` listing (only -gi -hex is
    a source), or None when this does not know how, or a line-info row has a shape it does not
    know; the caller then runs the pass itself. -gi is -gi -hex without the hex comments, -g is
    plain_of_inline's, and the plain pass (no flags) is -g without its line-info rows.
    Byte-identical to nvdisasm's own, which tests/test_plain_of_inline.py checks over real
    cubins."""
    want = tuple(want)
    if tuple(have) != _GI_HEX or want not in _FROM_GI_HEX | {_GI_HEX}:
        return None
    if want == _GI_HEX:
        return text
    return _cp_native.choose("nvtools.derive_listing", lambda: _cp_native.derive_listing(text, want),
                             lambda: _derive_listing_py(text, want))


def _regular_bytes(cubin: str, limit: Optional[int]) -> Optional[bytes]:
    """The bytes of a regular file of at most ``limit`` bytes (None: any size), read once without
    blocking, else None."""
    if (fd := _open_regular(cubin)) is None:
        return None
    try:
        return _nv()._read_regular(fd, limit)
    finally:
        os.close(fd)


def _open_regular(path: str) -> Optional[int]:
    """A read-only descriptor of a regular file, opened without blocking (a FIFO never hangs the
    caller), or None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return fd
    except OSError:
        pass
    os.close(fd)
    return None


def _read_regular(fd: int, limit: Optional[int]) -> Optional[bytes]:
    """The rest of ``fd``'s file when it holds at most ``limit`` bytes (None: any size), else
    None."""
    try:
        if limit is not None and os.fstat(fd).st_size > limit:
            return None
        chunks, size = [], 0
        while limit is None or size <= limit:
            chunk = os.read(fd, (1 << 24) if limit is None else limit + 1 - size)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
            size += len(chunk)
        return None                     # it grew past the bound while it was read
    except OSError:
        return None


# -g listings derived from a -gi run, by the bytes that run read. A later -g pass over the same
# bytes is answered here, since the door never ran that pass and would run it cold: inline SASS's
# warm-up decodes the build's cubin again right after the build.
_DERIVED: "collections.OrderedDict[tuple, str]" = forksafe.fresh(collections.OrderedDict())
_DERIVED_LOCK = forksafe.fresh(threading.Lock())
_DERIVED_MAX_BYTES = 64 << 20


class _OpKept:
    """One batch's derived listings and twin records in a process that keeps no process memo. They
    live in its open batch memo, so the next batch starts with none and a fork has none, and a call
    keeps the one it began with (_scope), so it never reads or writes the next batch's. A call that
    outlives its batch reads and writes nothing more there (closed)."""
    __slots__ = ("derived", "twins", "lock", "batch")

    def __init__(self, batch):
        self.batch = batch
        self.derived: "collections.OrderedDict[tuple, str]" = collections.OrderedDict()
        self.twins: "collections.OrderedDict[str, Tuple[str, str, str]]" = collections.OrderedDict()
        self.lock = threading.Lock()

    def open(self) -> bool:
        return self.batch.get("scope") is self

    def closed(self, table) -> bool:
        """Whether this op has ended; ``table``, one of its own, is emptied when it has. The
        caller holds self.lock, so no read or write of the table runs after the op's end was
        seen."""
        if self.open():
            return False
        table.clear()
        return True


#: the scope of a process that keeps listings: the module's own tables (_DERIVED, _TWINS)
_PROCESS = "process"


def _scope():
    """Where a call keeps and reads derived listings and twin records: the process's own tables
    (_PROCESS) when it keeps listings (rsi_core.nvdisasm.cache_on); where a serve owner's process
    memos are off, the open batch's (_OpKept), which its batch memo holds until the batch ends; else
    None, and nothing is kept. A call takes it once, when it begins, and carries it in its keys
    (_derived_key)."""
    from rsi_core import serve_mode
    if not serve_mode.process_memos():
        batch = serve_mode.memo("nvtools.owned-listings", None)
        if batch is None:
            return None
        if "scope" not in batch:
            batch["scope"] = _OpKept(batch)
        return batch["scope"]
    return _PROCESS if _nvd.cache_on() else None


def _derived_table(scope):
    return (_nv()._DERIVED, _DERIVED_LOCK) if scope is _PROCESS else (scope.derived, scope.lock)


def _twin_table(scope):
    return (_nv()._TWINS, _TWINS_LOCK) if scope is _PROCESS else (scope.twins, scope.lock)


def _derived_key(data: bytes, flags: Tuple[str, ...], scope) -> Tuple[Optional[tuple], Optional[str]]:
    """(key, oracle): the key of this pass's listing of these bytes under the oracle configured
    now, with the call's scope (_scope, taken when the call began) as its last item, and that
    oracle's path, which a run filed under the key must run; (None, None) when nothing may be
    kept or there is no oracle."""
    if scope is None:
        return None, None
    try:
        ident = _nvd.identity()
    except Exception:  # noqa: BLE001 - no oracle: the pass itself says so
        return None, None
    return (hashlib.sha256(data).hexdigest(), ident.tag, flags, scope), ident.path


def _oracle_tag(exe: str) -> Optional[str]:
    """The tag of the binary at ``exe`` now (rsi_core.nvdisasm hashes it again when it changed)."""
    try:
        return _nvd.identity(exe).tag
    except Exception:  # noqa: BLE001 - gone or unreadable: nothing is kept
        return None


def _derived_get(key: tuple) -> Optional[str]:
    table, lock = _derived_table(key[3])
    with lock:
        if key[3] is not _PROCESS and key[3].closed(table):
            return None
        text = table.get(key)
        if text is not None:
            table.move_to_end(key)
        return text


def _derived_put(key: tuple, text: str) -> None:
    if len(text) > _nv()._DERIVED_MAX_BYTES // 4:
        return                          # a listing that would crowd out the rest is not kept
    table, lock = _derived_table(key[3])
    with lock:
        if key[3] is not _PROCESS and key[3].closed(table):
            return                      # an op that ended keeps nothing more
        table[key] = text
        table.move_to_end(key)
        total = sum(len(t) for t in table.values())
        while total > _nv()._DERIVED_MAX_BYTES and len(table) > 1:
            total -= len(table.popitem(last=False)[1])


def _from_inline(cubin: str, data: bytes, flags: Tuple[str, ...], twin: bool,
                 exe: Optional[str], scope) -> Optional[str]:
    """The -g pass's text derived from a -gi run of ``exe`` (None: the configured nvdisasm) over
    ``data``, the cubin's bytes, for a call whose scope is ``scope``, or None."""
    inline = _PLAIN_OF_INLINE[flags]
    ask = _ask_of(inline, twin)
    o = None
    with contextlib.suppress(_nvd.Unavailable):     # the -g pass reports it
        o = _nv().bounded_pass(cubin, ask, data, exe=exe)[0]
    # a listing with nvdisasm's error lines is not derived: -g may not print the same ones
    if o is None or o.error is not None:
        return None
    return plain_of_inline(_strip_hex(o.text) if ask != inline else o.text)


def _from_stored(data: bytes, flags: Tuple[str, ...], key: tuple, exe: str) -> Optional[str]:
    """The pass's text derived from a -gi -hex listing of ``data`` that the door already holds,
    made by the binary the derived key names (the one at ``exe`` whose tag is in ``key``), or
    None. A build, inline SASS and a text edit run that pass on the cubin they write, and ktime,
    the SASS diff and the editor's views ask other passes of it next. Nothing is run here, so no
    caller gets a -gi run it did not ask for (CUDA 13.4's -gi melts on some rewritten line
    tables)."""
    text = _held_gi_hex(data, key[1], exe, key[3])
    return None if text is None else derive_listing(text, _GI_HEX, flags)


def _held_gi_hex(data: bytes, tag: str, exe: Optional[str], scope) -> Optional[str]:
    """The -gi -hex listing of ``data`` that the door already holds, made by the binary at
    ``exe`` whose tag is ``tag``, or None; in an op's scope, only while that op is open. Nothing
    is run."""
    return _nvd.stored(data, *_GI_HEX, exe=exe, tag=tag, max_bytes=_nv()._DERIVED_MAX_BYTES // 4)


#: nvdisasm's liveness pass (sassflow.disasm_plr, the parts view)
PLR_FLAGS = ("-c", "-plr", "-lrm", "narrow")

# A build's original and split cubins are twins when every non-debug section is byte-identical
# (twin_listing.check_twins). One twin's listings are then rendered from the other's -gi -hex
# listing: the original's from the split's run, or the split's from the original's when the door
# already holds that one, because an unsplit first view ran it. The split's liveness pass is the
# original's, which starts first, so a build runs one -gi pass and one liveness pass. Each twin's
# entry is keyed by the sha256 of its bytes and holds which twin it is ("original" or "split"),
# the other twin's path and that file's sha256. Only bytes are trusted, so once the other file
# changes the pair are no twins.
_TWINS: "collections.OrderedDict[str, Tuple[str, str, str]]" = forksafe.fresh(collections.OrderedDict())
_TWINS_LOCK = forksafe.fresh(threading.Lock())
_TWINS_MAX = 64


def declare_twins(original: str, split: str) -> bool:
    """Record ``original`` and ``split`` as twins and return True when both are cubins of at most
    1 MiB, their non-debug sections are byte-identical, and something may be kept (_scope).
    Otherwise record nothing and return False."""
    if _scope() is None:
        return False
    a = _regular_bytes(original, _nv()._DERIVE_MAX_CUBIN_BYTES)
    b = _regular_bytes(split, _nv()._DERIVE_MAX_CUBIN_BYTES)
    return a is not None and b is not None and _judge(original, split, a, b)[0]


def code_twins(original: str, split: str) -> Tuple[bool, Optional[Tuple[bytes, bytes]]]:
    """(declared, judged) for a compiled pair, from one read and one check of each cubin. judged:
    the two cubins' bytes when every non-debug section is byte-identical and laid out alike
    (twin_listing.check_twins), at any size and whatever this process keeps, so their
    instructions are the same bytes and an identity proof needs no listing of either; else None.
    A proof reads its section maps from these bytes, never from the paths again, and a path that
    no longer names the file read (another writer replaced it) makes the pair no twins.
    declared: declare_twins' record as well, so one twin's listings are rendered from the
    other's, which it keeps only within its 1 MiB bound."""
    fds = [_open_regular(p) for p in (original, split)]
    try:
        if None in fds:
            return False, None
        was = [os.fstat(fd) for fd in fds]
        a, b = (_nv()._read_regular(fd, None) for fd in fds)
        # the paths must still name the files read, unchanged since before the read: one
        # replaced or rewritten meanwhile takes the row-by-row proof, which reads what the path
        # names now. Linux stamps mtime and ctime from a coarse clock (one tick, up to a few ms),
        # so a same-size rewrite in place within the tick of the first fstat goes unseen, as any
        # change after this check does: main's proof has the same window between its listings.
        for st, path in zip(was, (original, split)):
            now = os.stat(path)
            if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) != \
                    (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns):
                return False, None
    except OSError:
        return False, None
    finally:
        for fd in fds:
            if fd is not None:
                os.close(fd)
    if a is None or b is None:
        return False, None
    declared, same = _judge(original, split, a, b)
    return declared, ((a, b) if same else None)


def _judge(original: str, split: str, a: bytes, b: bytes) -> Tuple[bool, bool]:
    """(declared, twins) for a pair read as ``a`` and ``b``: twins by twin_listing.are_twins, and
    declared when the pair is recorded in the twin table, which only a pair of distinct cubins of
    at most 1 MiB is, while something is kept (_scope). A pair the table already holds by both
    cubins' sha256 was found twins on these very bytes, so a build's two askers (pipeline's
    declare_twins and the proof's code_twins) parse it once between them. The hashes are taken
    only once the code is found identical, so a changed kernel costs none."""
    scope = _scope()
    if scope is None or a == b or max(len(a), len(b)) > _nv()._DERIVE_MAX_CUBIN_BYTES:
        return False, twin_listing.are_twins(a, b)
    table, lock = _twin_table(scope)
    hashes: List[str] = []

    def judged() -> bool:
        # are_twins asks this before it says yes, so the record below has the hashes
        hashes[:] = (hashlib.sha256(x).hexdigest() for x in (a, b))
        ha, hb = hashes
        with lock:
            return table.get(ha) == ("original", split, hb) \
                and table.get(hb) == ("split", original, ha)
    if not twin_listing.are_twins(a, b, judged):
        return False, False
    ha, hb = hashes
    with lock:
        if scope is not _PROCESS and scope.closed(table):
            return False, True          # the op ended while the bytes were read
        table[ha] = ("original", split, hb)
        table[hb] = ("split", original, ha)
        for h in (ha, hb):
            table.move_to_end(h)
        while len(table) > _TWINS_MAX:
            table.popitem(last=False)
    return True, True


def may_have_twin(original: str) -> bool:
    """Can a build's split of this compiled original be its twin (declare_twins)? Not when the
    process keeps no listings, the cubin is unreadable or over 1 MiB, or its symbol names say the
    split will differ (twin_listing.split_differs). Among 89 build pairs from live and private
    serves, that last test named all 26 non-twins and none of the 63 twins."""
    if _scope() is None or (data := _regular_bytes(original, _nv()._DERIVE_MAX_CUBIN_BYTES)) is None:
        return False
    try:
        return not twin_listing.split_differs(twin_listing.read_elf(data))
    except twin_listing.Refuse:
        return False


# The -gi -hex passes over compiled originals that a build's warm-up runs while the split compiles
# (verify_equiv._warm_original_side), by the sha256 of the original's bytes. A likely twin's split
# waits for its original's pass in flight and renders its listings from it
# (_rendered_from_original), so no cold listing of the split follows the split compile.
_ORIGINAL_WARMING: Dict[str, threading.Event] = forksafe.fresh({})


def warm_original_listing(original: str) -> None:
    """Run the -gi -hex pass of a compiled original into the door, marked in flight for the
    split's listing to wait for (_join_original_warm). A failure is dropped: the split then
    runs its own pass, as it did before."""
    data = _regular_bytes(original, _nv()._DERIVE_MAX_CUBIN_BYTES)
    if data is None:
        return
    h = hashlib.sha256(data).hexdigest()
    done = threading.Event()
    with _TWINS_LOCK:
        if h in _ORIGINAL_WARMING:
            return
        _ORIGINAL_WARMING[h] = done
    try:
        with contextlib.suppress(Exception):
            _nv().bounded_pass(original, _GI_HEX, data)
    finally:
        with _TWINS_LOCK:
            _ORIGINAL_WARMING.pop(h, None)
        done.set()


def _join_original_warm(original: bytes) -> None:
    """Wait for the warm-up's -gi -hex pass over these original bytes, when one is in flight, until
    it ends, this thread's op stops, or the pass's own wall bound passes."""
    done = _ORIGINAL_WARMING.get(hashlib.sha256(original).hexdigest())
    if done is None:
        return
    deadline = time.monotonic() + nvdisasm_timeout_s(original)
    while not done.wait(0.05):
        if _op_stopped() or time.monotonic() >= deadline:
            return


def renders_split(original: str) -> bool:
    """Render now the -gi -hex listing of this compiled original's declared twin split from the
    original's listing, when the door already holds that one or the warm-up's pass over it is in
    flight (warm_original_listing), and say whether it did (_rendered_from_original). The rendering
    is kept only once nvdisasm's own pass agreed with it (_twin_rendering); outside
    provisional_twin_listings this waits for that check. A build's prefetch then leaves out the
    split's listings, which all read this rendering, so it never drops a pass that a refused
    rendering would then run on demand."""
    if (scope := _scope()) is None \
            or (data := _regular_bytes(original, _nv()._DERIVE_MAX_CUBIN_BYTES)) is None \
            or (other := _counterpart(data, "original", scope)) is None:
        return False
    path, split = other
    key, exe = _derived_key(split, _GI_HEX, scope)
    return key is not None and _rendered_from_original(path, split, _GI_HEX, key, exe) is not None


def _counterpart(data: bytes, role: str, scope) -> Optional[Tuple[str, bytes]]:
    """(path, bytes) of the other twin when these bytes were declared as ``role`` ("original" or
    "split") in ``scope`` (_scope), read once now and still the bytes declared; else None."""
    if scope is None:
        return None
    table, lock = _twin_table(scope)
    with lock:
        if scope is not _PROCESS and scope.closed(table):
            return None
        got = table.get(hashlib.sha256(data).hexdigest())
    if got is None or got[0] != role:
        return None
    other = _regular_bytes(got[1], _nv()._DERIVE_MAX_CUBIN_BYTES)
    if other is None or hashlib.sha256(other).hexdigest() != got[2]:
        return None
    return got[1], other


def _rendered_from_split(data: bytes, flags: Tuple[str, ...], key: tuple,
                         exe: Optional[str]) -> Optional[str]:
    """The pass's text for the original cubin ``data``, rendered from its twin split's -gi -hex
    listing (the build's one -gi run, joined when it is in flight), or None. A failed split run or
    a rendering refused is None, and the original then runs its own pass. So is an original whose
    own -gi -hex listing the door holds, which then answers it, and the split's passes are
    rendered from it instead (_rendered_from_original). The rendering is checked against
    nvdisasm's own pass before anyone but a first view reads it (_twin_rendering)."""
    other = _counterpart(data, "original", key[3])
    if other is None or _held_gi_hex(data, key[1], exe, key[3]) is not None:
        return None
    path, split = other
    gi_key = (key[0], key[1], _GI_HEX, key[3])

    def render() -> Optional[str]:
        o = None
        with contextlib.suppress(_nvd.Unavailable):
            o = _nv().bounded_pass(path, _GI_HEX, split, exe=exe)[0]
        if o is None or o.error is not None:
            return None
        return twin_listing.render_listing(o.text, data, split)
    # the path the original was declared at, which the check's pass is bounded by
    own = _counterpart(split, "split", key[3])
    text = _twin_rendering(own[0] if own is not None else None, data, gi_key, exe, render)
    return None if text is None else derive_listing(text, _GI_HEX, flags)


def _rendered_from_original(cubin: str, data: bytes, flags: Tuple[str, ...], key: tuple,
                            exe: Optional[str]) -> Optional[str]:
    """The pass's text for the split cubin ``data`` at ``cubin``, from its twin original's -gi -hex
    listing when the door already holds that listing, or None. An unsplit first view (a
    synchronous recompile, KSCOPE_SPLIT_FIRST=0, a manual verify) runs that pass on the original
    for itself. A synchronous build's phase B compiles the split beside phase A's disassembly, but
    with an original that may have a twin (may_have_twin) its proof reads no listing until that
    disassembly returns (PhasedBuild._original_listed), so its split always finds the listing
    held; a manual verify's side build runs beside phase A and finds it only when phase A
    was first. The split's -gi -hex rendering is kept once nvdisasm's own pass of the split agreed
    with it, so its other passes derive from it (_twin_rendering). A split whose own listing the
    door holds reads that instead. So a split-first build, which never lists the original, still
    runs the split's one -gi pass."""
    other = _counterpart(data, "split", key[3])
    if other is None:
        return None
    gi_key = (key[0], key[1], _GI_HEX, key[3])
    text = _derived_get(gi_key)
    if text is None:
        if _held_gi_hex(data, key[1], exe, key[3]) is not None:
            return None
        original = other[1]

        def render() -> Optional[str]:
            _join_original_warm(original)
            held = _held_gi_hex(original, key[1], exe, key[3])
            # render_listing renders its first cubin's listing from its second's, whichever twin each is
            return None if held is None else twin_listing.render_listing(held, data, original)
        text = _twin_rendering(cubin, data, gi_key, exe, render)
        if text is None:
            return None
    return derive_listing(text, _GI_HEX, flags)


# A twin's listing rendered from the other twin's (twin_listing.render_listing) is not a proof from
# the bytes. The instruction lines are the other twin's, and those come from byte-identical code
# sections, but the //## line-info rows and the debug-section dumps are re-derived by printing rules
# that were learned from nvdisasm's output. render_listing checks that its rules reproduce the
# listing it renders from, and twin_render_sweep.py found every pair of the shipped sources equal,
# yet a line table of a shape that no sweep met could still print otherwise in nvdisasm. So each
# rendering is checked by nvdisasm's own -gi -hex pass of the rendered cubin, run through the door,
# whose store then holds nvdisasm's listing and never the rendering. Until that pass agrees, the
# rendering is kept nowhere and answers only a first view, which the page shows as pending
# (provisional_twin_listings); every other reader waits for the check. A pass that lists something
# else replaces the rendering and is reported, in the serve's log and the build's notes
# (settle_twin_listings); a pass that fails leaves the rendering unread, and the reader runs its own.
# With more than two CPUs the pass starts as the rendering is made, beside the rest of the first view;
# with two or fewer, where it would slow that view, once the view is out (start_twin_checks). Either
# way the first reader that waits starts it if nothing did.
TWIN_CHECK_THREAD = "lis-check-twin"


@functools.lru_cache(maxsize=1)
def _spare_cpus() -> bool:
    """Whether this process may run on more than two CPUs (its affinity and its cgroup's quota)."""
    from rsi_core import proc
    return proc.effective_cpu_count() > 2


class _TwinCheck:
    """A twin cubin's rendered -gi -hex listing and the nvdisasm pass that checks it."""
    __slots__ = ("cubin", "data", "exe", "key", "text", "done", "started", "real", "report")

    def __init__(self, cubin: Optional[str], data: bytes, exe: Optional[str], key: tuple, text: str):
        self.cubin, self.data, self.exe, self.key, self.text = cubin, data, exe, key, text
        self.done = threading.Event()
        self.started = False
        self.real: Optional[str] = None       # nvdisasm's own listing, once its pass ran clean
        self.report: Optional[str] = None     # why the rendering was replaced or left unread


#: by the rendered pass's derived key, which holds the bytes' sha256, the nvdisasm's tag and the scope
_TWIN_CHECKS: "collections.OrderedDict[tuple, _TwinCheck]" = forksafe.fresh(collections.OrderedDict())
_PROVISIONAL: "contextvars.ContextVar[bool]" = contextvars.ContextVar("lis_twin_provisional", default=False)
# A list that a reader keeping what it parses (_parsed_listing) sets around its nvdisasm_raw call:
# _twin_rendering appends to it when it answers with a rendering nvdisasm has not checked, and the
# reader then keeps nothing, so no later reader of the same bytes gets rows of that rendering.
_SERVED_UNCHECKED: "contextvars.ContextVar[Optional[list]]" = \
    contextvars.ContextVar("lis_twin_served_unchecked", default=None)


@contextlib.contextmanager
def _watch_unchecked():
    """A list that fills with the keys of twin renderings served unchecked inside the block, which
    an outer watch also gets, so a parse and the pass count each see what the other's call served."""
    outer, seen = _SERVED_UNCHECKED.get(), []
    token = _SERVED_UNCHECKED.set(seen)
    try:
        yield seen
    finally:
        _SERVED_UNCHECKED.reset(token)
        if outer is not None:
            outer.extend(seen)


# The checks a build started, which its end joins (owned_twin_checks), so none outlives it.
_CHECK_OWNER: "contextvars.ContextVar[Optional[_CheckOwner]]" = contextvars.ContextVar("lis_twin_owner", default=None)


@contextlib.contextmanager
def provisional_twin_listings():
    """Inside it, a twin's rendered listing answers before nvdisasm's own pass has checked it: for a
    build's first view, which the page shows as pending until the proof and the save, and for the
    proof's question whether the split renders (renders_split). Nothing read inside it is kept."""
    token = _PROVISIONAL.set(True)
    try:
        yield
    finally:
        _PROVISIONAL.reset(token)


def _twin_rendering(cubin: Optional[str], data: bytes, key: tuple, exe: Optional[str],
                    render: Callable[[], Optional[str]]) -> Optional[str]:
    """The -gi -hex text of the twin cubin ``data`` (at ``cubin``) under ``key``, rendered by
    ``render()`` once, or None: inside provisional_twin_listings the rendering while its check
    runs, else what the check found (the rendering when nvdisasm agreed, nvdisasm's own listing
    when it did not, None when its pass failed)."""
    with _TWINS_LOCK:
        check = _nv()._TWIN_CHECKS.get(key)
    if check is None:
        text = render()
        if text is None:
            return None
        with _TWINS_LOCK:
            check = _nv()._TWIN_CHECKS.setdefault(key, _TwinCheck(cubin, data, exe, key, text))
            _nv()._TWIN_CHECKS.move_to_end(key)
            while len(_nv()._TWIN_CHECKS) > _TWINS_MAX:
                _nv()._TWIN_CHECKS.popitem(last=False)
        if _spare_cpus():
            _start_check(check)
    if _PROVISIONAL.get() and not check.done.is_set():
        if (served := _SERVED_UNCHECKED.get()) is not None:
            served.append(check.key)
        return check.text
    return _settled(check)


def _caller_stopped() -> bool:
    """Has the calling op stopped: _op_stopped, or the build's cancel that toolbox.op_cancel bound,
    which carry_op hands the check's thread."""
    return _op_stopped() or toolbox.op_cancelled()


def _start_check(check: _TwinCheck) -> None:
    """Start the check on a thread of its own, which carries the calling op's stop and budget
    (toolbox.carry_op) and, when a build owns the caller, that build's end too (owned_twin_checks).
    Nothing starts for an op that has stopped: a later reader's own op starts it then."""
    if _caller_stopped():
        return
    with _TWINS_LOCK:
        if check.started:
            return
        check.started = True
    owner = _CHECK_OWNER.get()
    with toolbox.op_cancel(owner.stop.is_set) if owner is not None else contextlib.nullcontext():
        run = toolbox.carry_op(_run_check)
    thread = threading.Thread(target=run, args=(check,), daemon=True, name=TWIN_CHECK_THREAD)
    try:
        thread.start()
    except RuntimeError:                # no thread to be had: the check runs here
        _run_check(check)
        return
    if owner is not None:
        owner.threads.append(thread)


class _CheckOwner:
    """The checks one build started (owned_twin_checks), and the stop its end sets."""
    __slots__ = ("threads", "stop")

    def __init__(self):
        self.threads: list = []
        self.stop = threading.Event()


@contextlib.contextmanager
def owned_twin_checks(join_s: float = 2.0):
    """Within it, the twin checks a thread starts belong to the block. Its exit stops those still
    running, whose passes then end as a stopped op's do (the next reader runs the check again), and
    joins them for up to ``join_s``: a finished build has settled its checks before its final
    artifact, so this ends only the checks of a build that stopped or failed first. No check runs
    on after it."""
    owner = _CheckOwner()
    token = _CHECK_OWNER.set(owner)
    try:
        yield
    finally:
        _CHECK_OWNER.reset(token)
        owner.stop.set()
        deadline = time.monotonic() + join_s
        for thread in owner.threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in owner.threads):
            print("[twin] a twin check's pass did not end within %.0f s of its build's end" % join_s,
                  file=sys.stderr, flush=True)


def _run_check(check: _TwinCheck) -> None:
    """nvdisasm's own -gi -hex pass of the rendered cubin, through the door, against the rendering. A
    pass that the op's stop or budget ended decides nothing: the check is left to run again for the
    next reader, which may belong to another op. Anything else that goes wrong, an error this code
    did not foresee included, is a failed check, never one left unfinished."""
    try:
        o = None
        with contextlib.suppress(_nvd.Unavailable, budget_clock.BudgetExpired):
            # a fresh run: neither a producer's text nor one the door filed from a producer checks it
            o = _nv().bounded_pass(check.cubin or check.data, _GI_HEX, check.data, exe=check.exe,
                                   fresh=True)[0]
    except Exception as e:              # noqa: BLE001 - said in the report, never left hanging
        o = _nvd.Outcome(None, f"{type(e).__name__}: {e}")
    if (o is None or o.error is not None) and _caller_stopped():
        with _TWINS_LOCK:
            check.started = False
        return
    try:
        name = os.path.basename(check.cubin or "") or check.key[0][:12]
        if o is None or o.error is not None:
            check.report = (f"the -gi -hex listing of {name} rendered from its twin was not used, because "
                            f"nvdisasm's own pass that checks it failed ({'unavailable' if o is None else o.error})")
        elif o.text != check.text:
            check.real = o.text
            line = next((i for i, (a, b) in enumerate(zip(o.text.splitlines(), check.text.splitlines()), 1)
                         if a != b), min(o.text.count("\n"), check.text.count("\n")) + 1)
            check.report = (f"the -gi -hex listing of {name} rendered from its twin differed from nvdisasm's "
                            f"own from line {line}, so nvdisasm's own listing replaced it")
        else:
            check.real = o.text
        with contextlib.suppress(Exception):
            if check.real is not None and _oracle_tag(check.exe) == check.key[1]:
                _nv()._derived_put(check.key, check.real)   # kept only when that binary was not replaced meanwhile
                # and in the door, for later ops in other processes, where it holds nothing yet
                real, tag = check.real, check.key[1]
                _nvd.disasm(check.data, *_GI_HEX, exe=check.exe, soft=True,
                            make=lambda t, d: real if t == tag else None)
            if check.report:
                print(f"[twin] {check.report}", file=sys.stderr, flush=True)
    finally:
        check.done.set()


def _settled(check: _TwinCheck) -> Optional[str]:
    """Wait for the check (started now if it was not, or again if a stopped op ended its pass),
    bounded as its pass is -> what it found, or None when this op stopped first."""
    deadline = time.monotonic() + nvdisasm_timeout_s(check.data) + _ADMISSION_WAIT_S
    while True:
        if _caller_stopped() or time.monotonic() >= deadline:
            return None
        _start_check(check)
        if check.done.wait(0.05):
            return check.real


def _checks_of(cubins) -> List[_TwinCheck]:
    scope, out = _scope(), []
    for cubin in cubins:
        data = _regular_bytes(cubin, _nv()._DERIVE_MAX_CUBIN_BYTES) if cubin else None
        key = _derived_key(data, _GI_HEX, scope)[0] if data is not None else None
        with _TWINS_LOCK:
            check = _nv()._TWIN_CHECKS.get(key) if key is not None else None
        if check is not None:
            out.append(check)
    return out


def start_twin_checks(*cubins: str) -> None:
    """Start the checks of these cubins' twin renderings (a build's first view is out)."""
    for check in _checks_of(cubins):
        _start_check(check)


def settle_twin_listings(*cubins: str) -> List[str]:
    """Wait for the checks of these cubins' twin renderings, before a build records, saves or
    shows their listings as final -> the reports of renderings nvdisasm's own pass replaced or left
    unread, for the build's notes."""
    reports = []
    for check in _checks_of(cubins):
        _settled(check)
        if check.report:
            reports.append(check.report)
    return reports


# A cubin that differs from another only in the scheduling bits of some words (the stall, yield,
# barrier and wait fields; kerneltools ctrl_delta) has the other's listings, the -hex ones with
# those words' high halves in their place, once nvdisasm's word mode reads each changed word as
# legal and as the instruction it was. An inline SASS edit that only moves stall counts makes such
# a cubin from the build before it, so its version snapshot renders the -gi -hex and liveness
# listings instead of waiting for both to run cold. The other cubin is one this session's oracle
# gate accepted (kerneltools ctrl_render, which the oracle gate's own -g -hex pass uses too), and a
# rendering reads only that cubin's own listing, held by its bytes, and word readings the door's
# store holds, so it runs nothing.
# tests/test_ctrl_listing.py checks renderings against nvdisasm's own listings over real cubins.
# A rendering is the door's producer for that pass (rsi_core.nvdisasm.disasm make=, built by
# bounded_pass), tried before the run: the door answers from its memo or store first, shares one
# producer between the calls for the same key, and keeps the text as it keeps a run, so the version
# snapshot stores it inside its op and another process reads it as on main, and a warm pass over
# such a cubin takes no nvdisasm slot (FINDINGS.md).
_CTRL_PASSES = frozenset({_GI_HEX, PLR_FLAGS})   # the others derive from a held -gi -hex


def _ctrl_maker(cubin: str, ask: Tuple[str, ...], data: Optional[bytes]):
    """The door's producer (rsi_core.nvdisasm.disasm make=) of ``ask``'s listing of the cubin at
    ``cubin`` (its bytes are ``data`` when the caller read them), for a pass the door would
    otherwise run: on a miss it renders the listing when the cubin differs only in scheduling bits
    from one the oracle gate accepted (_ctrl_rendered), and answers None otherwise, or when the
    bytes the door read are not these. None when no rendering can serve the pass."""
    if ask not in _CTRL_PASSES or _nv()._sassedit() is None:
        return None
    if data is None and isinstance(cubin, (bytes, bytearray)):
        data = bytes(cubin)                 # lists_clean passes the bytes themselves, not a path
    scope = _scope()                        # the op this call belongs to, taken first thing

    def make(tag: str, digest: bytes) -> Optional[str]:
        got = data if data is not None else _regular_bytes(cubin, _nv()._DERIVE_MAX_CUBIN_BYTES)
        if got is None or hashlib.sha256(got).digest() != digest:
            return None
        return _ctrl_rendered(got, ask, tag, scope)
    return make


def _ctrl_rendered(data: bytes, flags: Tuple[str, ...], tag: str, scope) -> Optional[str]:
    """``flags``'s listing of ``data``, rendered from a cubin the oracle gate accepted that differs
    from it in scheduling bits alone, every changed word read as alike under the binary whose tag is
    ``tag`` and none with stall 0 (kerneltools ctrl_render); or None. That cubin's listing of
    ``flags`` must be held for the same binary, kept here or in the door, and is read without a
    write (touch=False)."""
    if (se := _nv()._sassedit()) is None:
        return None

    def held(other: bytes) -> Optional[str]:
        sha = hashlib.sha256(other).hexdigest()
        return (scope is not None and _derived_get((sha, tag, flags, scope))) or _nvd.stored(
            other, *flags, tag=tag, max_bytes=_nv()._DERIVED_MAX_BYTES // 4, touch=False)
    return se.ctrl_render(data, tag, held, hexed="-hex" in flags)


#: the door's soft failure tags that carry no nvdisasm words of their own
DOOR_WHY = {"timeout": "nvdisasm ran past its deadline",
           "run-timeout": "nvdisasm ran past its run bound",
            "admission-timeout": "no nvdisasm slot freed before the deadline (the box is busy)"}


def nvdisasm_raw(cubin: str, flags: Tuple[str, ...], twin: bool = True,
                 from_inline: bool = False, strict: bool = False) -> str:
    """nvdisasm's stdout for one pass, through the door. A plain ``-g``/``-gi`` pass is its
    ``-hex`` twin minus the hex comments, so one run serves both (builds ran 6-7); ``twin`` False
    runs the plain pass itself. ``from_inline`` serves a -g pass over a cubin of at most 1 MiB
    from the -gi listing of the same cubin (plain_of_inline), for a caller that runs that -gi pass
    anyway, so one run serves both (a build's first view waited on five cold runs), and a later -g
    pass over the same bytes gets that text too; a -gi run that fails, or one the derivation does
    not know, runs the -g pass itself. A -g, -g -hex, -gi or plain pass over such a cubin is also
    answered, with no run, from a -gi -hex listing of the same bytes that the door already holds
    (_from_stored). When a build's original and split are twins (declare_twins), the original's
    -g, -g -hex, -gi, -gi -hex and plain passes are rendered from the split's -gi -hex listing,
    or the split's from the original's when the door already holds that one, and the split's
    liveness pass (PLR_FLAGS) is the original's. Every run is
    bounded (nvdisasm_vcap_mb, nvdisasm_timeout_s, and the op's budget when that is shorter).
    'nvdisasm error' lines at exit 0 keep their listing, unless ``strict``, for a caller that must
    not read a partly decoded listing as whole (static_audit.py); any other failure is a DisasmError,
    whose ``bound`` names a bound the run hit (a run the op's budget ended is its BudgetExpired),
    and never a second run of the pass asked for. Every listing answered without a run of its own
    (kept, derived, rendered or the door's) came from a run with no error lines."""
    flags = tuple(flags)
    gen = stages.generation()
    scope = _scope()                        # the op this call belongs to, taken first thing
    if (flags in _FROM_GI_HEX or flags == _GI_HEX) \
            and (data := _regular_bytes(cubin, _nv()._DERIVE_MAX_CUBIN_BYTES)) is not None:
        # the bytes are read once: the key hashes them and the -gi run reads them, not the path
        # and the -gi run is the binary whose tag the key names, whatever $NVDISASM says meanwhile
        key, exe = _derived_key(data, flags, scope)
        if key is not None and (text := _derived_get(key)) is not None:
            _note_pass(flags, "kept", gen)
            return text
        if (key is not None and flags != _GI_HEX
                and (text := _nv()._from_stored(data, flags, key, exe)) is not None):
            _nv()._derived_put(key, text)         # stored() answered for that binary or not at all
            _note_pass(flags, "derived", gen)
            return text
        with _watch_unchecked() as served:
            text = _rendered_from_split(data, flags, key, exe) if key is not None else None
        if text is not None:
            # kept only once checked (never inside provisional_twin_listings), and only when that
            # binary was not replaced while it ran
            if not served and _oracle_tag(exe) == key[1]:
                _nv()._derived_put(key, text)
            _note_pass(flags, "rendered" if served else "checked", gen)
            return text
        with _watch_unchecked() as served:
            text = _rendered_from_original(cubin, data, flags, key, exe) if key is not None else None
        if text is not None:
            if not served:
                _nv()._derived_put(key, text)     # stored() answered for that binary or not at all
            _note_pass(flags, "rendered" if served else "checked", gen)
            return text
        if (from_inline and flags in _PLAIN_OF_INLINE
                and (text := _from_inline(cubin, data, flags, twin, exe, scope)) is not None):
            # kept only when that binary was not replaced while it ran
            if key is not None and _oracle_tag(exe) == key[1]:
                _nv()._derived_put(key, text)
            _note_pass(flags, "derived", gen)
            return text
    run_on, run_data = cubin, None
    if flags == PLR_FLAGS and (data := _regular_bytes(cubin, _nv()._DERIVE_MAX_CUBIN_BYTES)) is not None \
            and (original := _counterpart(data, "split", scope)) is not None:
        # A twin split's liveness pass is its original's, which the build started first. Their
        # non-debug bytes are the same, so that run's failure is this pass's, and the split
        # never runs it a second time.
        run_on, run_data = original
    ask = _ask_of(flags, twin)
    cmd = ("nvdisasm", *ask, cubin)
    try:
        o, bound, vcap_mb, limit_s = _nv().bounded_pass(run_on, ask, run_data)
    except _nvd.Unavailable as e:
        raise DisasmError(cubin, None, str(e), cmd) from e
    how = _nvd.answered_by()
    if how in ("memo", "store"):            # a run (this split's too) is counted where it ran
        _note_pass(ask, "borrowed" if run_on != cubin else how, gen)
    if o.error is not None and (strict or o.error != "error-lines"):
        raise DisasmError(cubin, o.returncode, o.stderr or DOOR_WHY.get(o.error, o.error), cmd,
                          bound=bound,
                          why=_bound_words(bound, ask, cubin, o, vcap_mb, limit_s)
                          if bound else None)
    return _strip_hex(o.text) if ask != flags else o.text


def disasm_flags(encodings: bool = False,
                 inline_info: bool = False) -> Tuple[str, ...]:
    """The exact ``nvdisasm`` flags :func:`disasm` would run."""
    return ("-gi" if inline_info else "-g",) + (("-hex",) if encodings else ())


def disasm(cubin: str, include_labels: bool = False,
           encodings: bool = False,
           inline_info: bool = False,
           file_key: Optional[Callable[[str], str]] = None,
           only: Optional[str] = None, from_inline: bool = False,
           strict: bool = False) -> List[Insn]:
    """Disassemble a cubin with line info and parse it. -gi adds inlining context and works on
    plain -lineinfo cubins (CUDA 13.4). ``from_inline``: nvdisasm_raw's, for the whole-cubin
    pass. ``strict`` (with ``only``): nvdisasm_raw's, so error lines raise DisasmError.

    ``only`` names one function: its rows alone, from the plain ``-g`` pass (``-gi`` with
    ``inline_info``), and its encodings from its own section's bytes, which -hex prints. A -hex
    row is padded to the cubin's longest symbol: 2.7 GB of text for a TransformerEngine library
    cubin, 0.25 GB plain. ktime's planning decode never asks for -gi: CUDA 13.4's -gi grows
    without bound on some rewritten line tables, and planning reads no inline chain."""
    # a failure raises DisasmError: an empty list means "valid cubin, no line-info instructions"
    if only is None:
        flags = disasm_flags(encodings=encodings, inline_info=inline_info)
        # verify.parsed_records already keeps the plain -g rows, so only the -gi listing is kept
        # here; a tighter_bounds scope (a -gi bound) must run its own pass
        if (inline_info and file_key is None and _TIGHTER.get() is None
                and os.environ.get("KSCOPE_RECORDS_MEMO", "1") != "0"):
            return _parsed_listing(cubin, flags, include_labels, encodings)
        # the keyword only when asked, so a stand-in for nvdisasm_raw with its older signature fits
        text = (_nv().nvdisasm_raw(cubin, flags, from_inline=True) if from_inline
                else _nv().nvdisasm_raw(cubin, flags))
        return _nv().parse_disasm(text, include_labels=include_labels, encodings=encodings,
                            file_key=file_key)
    # strict only when asked, as from_inline above
    text = _nv().nvdisasm_raw(cubin, disasm_flags(inline_info=inline_info), twin=False,
                              **({"strict": True} if strict else {}))
    insns = _nv().parse_disasm(text, include_labels=include_labels, file_key=file_key, only=only)
    code = None
    if encodings:
        with open(cubin, "rb") as fh:
            code = text_sections(fh.read(), only).get(only)
    for i in insns:
        if code is not None and i.label is None and 0 <= i.addr <= len(code) - 16:
            i.ic = int.from_bytes(code[i.addr:i.addr + 16], "little")
        if not inline_info:
            i.chain = None
    return insns


# One parsed -gi listing per cubin content and flags: a build parses each of its two cubins for
# the early parts view and again for the verified artifact (52 MB of -gi text each on the llama1b
# megakernel). Callers re-attribute rows' file and line in place, so every caller gets copies.
_PARSED: "collections.OrderedDict[tuple, List[Insn]]" = forksafe.fresh(collections.OrderedDict())
_PARSED_LOCK = forksafe.fresh(threading.Lock())
_PARSED_FLIGHT: Dict[tuple, object] = forksafe.fresh({})
_PARSED_MAX_ROWS = 200_000


def _op_stopped() -> bool:
    """Has this thread's op stopped: its budget spent or its nvdisasm cancel event set?"""
    cancel, end = _nvd.cancel_event(), budget_clock.current()
    return (cancel is not None and cancel.is_set()) or (end is not None and end <= time.monotonic())


def _stop_if_stopped() -> None:
    """Raise BudgetExpired or Cancelled once this thread's op has stopped."""
    if _op_stopped():
        budget_clock.left()
        raise _nvd.Cancelled("cancelled while another caller parsed the same records")


def _join_flight(fut):
    """Wait for another caller's in-flight parse, polling every 50 ms against op stop."""
    while True:
        try:
            return fut.result(timeout=0.05)
        except TimeoutError:
            if fut.done():
                return fut.result()
            _stop_if_stopped()


class ListingCache:
    """Thread-safe, fork-safe single-flight LRU cache of parsed disassembly listings keyed by
    cubin content hash, with ``same_file`` stamp validation to prevent torn reads."""

    def __init__(self, max_rows: int = 200_000, *, state_fn: Optional[Callable[[], tuple]] = None):
        self._max_rows = max_rows
        self._state_fn = state_fn
        if state_fn is not None:
            # the state lives where state_fn reads it; forksafe.fresh keeps what it is given for the life of the
            # process, so a cache made per call must register nothing of its own
            return
        self._table: "collections.OrderedDict" = forksafe.fresh(collections.OrderedDict())
        self._lock = forksafe.fresh(threading.Lock())
        self._flight: Dict[object, object] = forksafe.fresh({})

    def _state(self):
        if self._state_fn is not None:
            return self._state_fn()
        return self._table, self._lock, self._flight, self._max_rows, None

    @staticmethod
    def _keep(table, key, rows, max_rows: int, count_fn) -> None:
        table.setdefault(key, rows)
        table.move_to_end(key)
        total = sum(count_fn(r) for r in table.values())
        while total > max_rows and len(table) > 1:
            _, dropped = table.popitem(last=False)
            total -= count_fn(dropped)

    def get(self, path: str, key_fn: Callable[[str], object], parse_fn: Callable[[str], object], *,
            count_fn: Callable[[object], int] = len,
            copy_fn: Optional[Callable[[object], object]] = None,
            join_fn: Optional[Callable[[object], object]] = None,
            should_cache: Optional[Callable[[object], bool]] = None,
            env_guard: str = "KSCOPE_RECORDS_MEMO"):
        if env_guard and os.environ.get(env_guard, "1") == "0":
            return parse_fn(path)
        table, lock, flight, max_rows, init_table = self._state()
        if table is None and init_table is None:
            return parse_fn(path)
        real_path = os.path.realpath(path)
        sha, stamp = _nv().content_and_stamp(real_path)
        key = key_fn(sha)
        with lock:
            if table is None and init_table is not None:
                table = init_table()
            rows = table.get(key)
            if rows is not None:
                table.move_to_end(key)
                return copy_fn(rows) if copy_fn is not None else rows
            fut = flight.get(key)
            owner = fut is None
            if owner:
                fut = flight[key] = _cf.Future()
        if not owner:
            rows = (join_fn or _join_flight)(fut)
            if rows is not None:
                return copy_fn(rows) if copy_fn is not None else rows
            _stop_if_stopped()
            rows = parse_fn(real_path)
            if (should_cache is None or should_cache(rows)) and _nv().same_file(real_path, stamp):
                with lock:
                    self._keep(table, key, rows, max_rows, count_fn)
            return copy_fn(rows) if copy_fn is not None else rows
        try:
            rows = parse_fn(real_path)
            stable = (should_cache is None or should_cache(rows)) and _nv().same_file(real_path, stamp)
        except BaseException as e:
            if not _op_stopped():
                fut.set_exception(e)
            with lock:
                flight.pop(key, None)
            if not fut.done():
                fut.set_result(None)
            raise
        with lock:
            if stable:
                self._keep(table, key, rows, max_rows, count_fn)
            flight.pop(key, None)
        fut.set_result(rows if stable else None)
        return copy_fn(rows) if copy_fn is not None else rows


def _stamp(st: os.stat_result) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def content_and_stamp(path: str) -> Tuple[str, tuple]:
    """``(sha256 of the bytes, the file's stamp)`` from one open. A later
    :func:`same_file` against the stamp proves the path still names those unmodified bytes:
    a replace moves the inode, and a write or rename moves the ctime, so content A, then B,
    then A again cannot pass for an A that never moved."""
    with open(path, "rb") as fh:
        st = os.fstat(fh.fileno())
        return hashlib.sha256(fh.read()).hexdigest(), _stamp(st)


def same_file(path: str, stamp: tuple) -> bool:
    try:
        return _stamp(os.stat(path)) == stamp
    except OSError:
        return False


def _parsed_state(batch, table):
    return (table, _PARSED_LOCK, _PARSED_FLIGHT, _PARSED_MAX_ROWS, None)


_PARSED_CACHE = ListingCache()


def _parsed_listing(cubin: str, flags: Tuple[str, ...], include_labels: bool,
                    encodings: bool) -> List[Insn]:
    from rsi_core import serve_mode
    process = serve_mode.process_memos()
    batch = None if process else serve_mode.memo("nvtools.parsed-listings", None)
    table = (_nv()._PARSED if process else
             batch.setdefault("rows", collections.OrderedDict()) if batch is not None else None)
    if table is None:
        return _nv().parse_disasm(_nv().nvdisasm_raw(cubin, flags), include_labels=include_labels,
                            encodings=encodings)
    unchecked: set = set()              # ids of the row lists parsed from an unchecked twin rendering

    def parse_fn(p: str) -> List[Insn]:
        with _watch_unchecked() as served:
            text = _nv().nvdisasm_raw(p, flags)
        rows = _nv().parse_disasm(text, include_labels=include_labels, encodings=encodings)
        if served:
            unchecked.add(id(rows))
        return rows

    if process:
        cache = ListingCache(
            state_fn=lambda: (_nv()._PARSED, _PARSED_LOCK, _PARSED_FLIGHT, _PARSED_MAX_ROWS, None)
        )
        try:
            return cache.get(
                cubin,
                lambda sha: (sha, flags, include_labels, encodings),
                parse_fn,
                copy_fn=lambda rows: [_row_copy(r) for r in rows],
                # a joiner of an unkept parse parses for itself, so it never gets those rows either
                should_cache=lambda rows: id(rows) not in unchecked,
            )
        except OSError:
            return parse_fn(cubin)

    try:
        sha, stamp = _nv().content_and_stamp(cubin)
    except OSError:
        return parse_fn(cubin)
    key = (sha, flags, include_labels, encodings)
    with _PARSED_LOCK:
        rows = table.get(key)
        if rows is not None:
            table.move_to_end(key)
    if rows is None:
        rows = parse_fn(cubin)
        if id(rows) not in unchecked and _nv().same_file(cubin, stamp):
            with _PARSED_LOCK:
                if batch is None or batch.get("rows") is table:
                    ListingCache._keep(table, key, rows, _PARSED_MAX_ROWS, len)
    return [_row_copy(r) for r in rows]


def _row_copy(r: Insn) -> Insn:
    # an Insn's own fields and a fresh chain list; ~40% cheaper than copy.copy's reduce protocol
    c = object.__new__(Insn)
    d = c.__dict__
    d.update(r.__dict__)
    if d["chain"] is not None:
        d["chain"] = list(d["chain"])
    return c


def text_sections(cubin: bytes, only: Optional[str] = None) -> Dict[str, bytes]:
    """``{function: its .text section's bytes}`` (``only``: that one), read off the ELF; {} for
    bytes that are not an ELF64 cubin."""
    try:
        table = elf_sections(cubin)
    except ValueError:
        return {}
    return {s.name[6:]: cubin[s.offset:s.offset + s.size] for s in table
            if (s.name or "").startswith(".text.") and only in (None, s.name[6:])}


def has_line_table(cubin: bytes) -> bool:
    """Does the cubin carry a section nvdisasm's -g/-gi lines come from?"""
    return b".debug_line\0" in cubin or b".nv_debug_line_sass\0" in cubin
