"""Row facts the stall walks share: control rows, guards that may skip, arch
spellings, and the saturation and XU-order tables."""

import os
import contextlib
import contextvars

from analyze_deps import kind_of as _kind
# guard_may_skip: the row's guard may be false.  Only a write that always runs ends a
# window, drops an earlier reader or ends a carried window.
from rsi_core.sass_text import guard_may_skip, never_runs as _never_runs  # noqa: F401

BRANCHES = {"BRA", "BRX", "BRXU", "JMP", "JMX"}

# indirect branches whose target is a register (JMXU is added in call_edges)
_INDIRECT = frozenset(("BRX", "BRXU", "JMX"))


def reachable(start, edges):
    """The nodes reachable from ``start`` over one edge or more."""
    seen, todo = set(), list(edges[start])
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo.extend(edges[x])
    return seen


def _conditional(text):
    from verify_barriers import may_fall_through
    return may_fall_through(text or "")


#: roots with no fall-through when unconditional (sass_sched.cfg)
_END_ROOTS = frozenset(("EXIT", "KILL", "RET", "JMXU")) | BRANCHES


def issue_floor_key(text, root, producers):
    """The issue-floor producer a row is: its mnemonic, else its root, when that is one of
    ``producers`` (silicon_rules.issue_floor_producers), else None."""
    parts = text.split()
    mn = parts[1] if parts and parts[0].startswith("@") and len(parts) > 1 \
        else (parts[0] if parts else "")
    return mn if mn in producers else (root if root in producers else None)


def write_count(writes, r):
    """How many registers of ``r``'s kind a row writes: the WAW law's ``regs`` (a pair
    lands each half on its own timing).  An odd name counts as R and only refuses."""
    k = _kind(r)
    return sum(1 for w in writes if _kind(w) == k)


# a cover slot: 0 = not covered, else the first row the cover no longer reaches
_ALWAYS = 1 << 60

























SAT_INTERLOCKED = {}

#: the warp-level MMA roots, whose D a fixed time after issue is what the silicon laws time
WARP_MMA_ROOTS = frozenset(("HMMA", "IMMA", "QMMA", "BMMA", "OMMA"))
_WARP_MMA_FIXED = frozenset(("HMMA", "IMMA", "QMMA", "BMMA"))
#: A saturated WAW from one warp-MMA onto a later warp-MMA is accepted only on an arch where
#: every form's landing time is measured and no two differ by 15 cycles or more, so the
#: later write, issued at least 15 cycles after, lands last: sm_120a (18-28, the tensor
#: lane's per-form table, timing/law.json), sm_89 (L4) and sm_80 (A100), 13, 16 and 24 on
#: both, from laws_prod's raw_prod_floors MMA class rows.  The producer's WAW law can
#: still name MMA overwriters.  No root here is on SAT_INTERLOCKED: the native walk
#: refuses a saturated WAW onto an interlocked overwriter without asking.
SAT_MMA_TRAIN = {"sm_120a": frozenset(("HMMA", "IMMA", "QMMA", "OMMA")),
                 "sm_89": _WARP_MMA_FIXED,
                 "sm_80": _WARP_MMA_FIXED}


def _canon_arch(arch):
    from verify_barriers import ARCH_ALIAS
    return ARCH_ALIAS.get(arch, arch)


def unheld_mma_roots(arch):
    """The warp-MMA roots with no evidenced interlock on ``arch`` (SAT_INTERLOCKED): their
    measured fixed write is a law in every mode (law_windows)."""
    return WARP_MMA_ROOTS - SAT_INTERLOCKED.get(_canon_arch(arch), frozenset())


XU_ORDER_TRIES = 8   # orderers asked per window, the latest first


def _contract_arch(arch):
    """The fleet member an arch spelling names (SM120a, sm_120 -> sm_120a); sm_120f takes
    the ``a`` member's contract."""
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    a = canonical_arch(str(arch or ""), alias=True)
    if a is None:
        return str(arch or "").strip()
    if a.endswith("f") and a[:-1] + "a" in ALL_ARCHS:
        a = a[:-1] + "a"
    return a


def conditional_row(text):
    """A row that may not run, or may not transfer."""
    from verify_barriers import guard_of, may_fall_through, opcode_tok
    t = (text or "").split(";", 1)[0].strip()
    if guard_of(t):
        return True
    root = opcode_tok(t).split(".", 1)[0]
    transfer = root in ("BRA", "JMP", "EXIT", "RET", "KILL", "CALL") or \
        root.startswith(("BRX", "JMX"))
    return transfer and may_fall_through(t, root)


UNPRUNED_WINDOWS = contextvars.ContextVar('stall_unpruned_windows', default=False)
FOCUS_ROW = contextvars.ContextVar('stall_focus_row', default=None)
FOCUS_CHECK_SPACING = contextvars.ContextVar('stall_focus_check_spacing', default=False)
PROBE_COVERAGE = contextvars.ContextVar('stall_probe_coverage', default=False)
SOURCE_WINDOW = contextvars.ContextVar('stall_source_window', default=None)


@contextlib.contextmanager
def source_window(window):
    """Keep every state update while restricting floor queries to a proved neighbourhood."""
    token = SOURCE_WINDOW.set(window)
    try:
        yield
    finally:
        SOURCE_WINDOW.reset(token)


@contextlib.contextmanager
def focus_row(row, *, check_spacing=False):
    """Query dependency floors only on recorded paths crossing this row."""
    token = FOCUS_ROW.set(row)
    spacing_token = FOCUS_CHECK_SPACING.set(check_spacing)
    try:
        yield
    finally:
        FOCUS_ROW.reset(token)
        FOCUS_CHECK_SPACING.reset(spacing_token)


@contextlib.contextmanager
def unpruned_windows():
    """Keep windows until their next overwrite instead of finding their global latency bounds."""
    token = UNPRUNED_WINDOWS.set(True)
    try:
        yield
    finally:
        UNPRUNED_WINDOWS.reset(token)


def _native_mode():
    import native_lib
    mode = native_lib.mode(os.environ.get("SASS_NATIVE_WALK"))
    return '0' if FOCUS_ROW.get() is not None else mode


@contextlib.contextmanager
def probe_coverage(enabled):
    """Keep the all-one probe's scoreboard coverage on a fixed-path timeline."""
    token = PROBE_COVERAGE.set(enabled)
    try:
        yield
    finally:
        PROBE_COVERAGE.reset(token)
