"""Timeline marks and brackets on the serve (docs/KTIME_PLAN.md D2.4).

A mark is a named instant (one clock read before a SASS row); a bracket a named
span, timed like a ``__sass__`` block. Three sources:

* ``cuda``: ``__mark__("name");`` in the source marks the rows of ``next_line``
  no other row of that line dominates; before a ``for``, ``while`` or ``do``, the loop's
  entry (:func:`_loop_entry`). Approximate, so every placement says what moved.
* ``block``: ``.mark``/``.begin``/``.end`` rows in a ``__sass__`` body. Exact,
  but only on a build with an inline-SASS apply: on the marker twin those
  rows are the marker loop (ktime_blocks.twin_why, e2e B3).
* ``sass``: rows marked in the SASS pane, stored in
  ``<workdir>/<name>/ktime_marks.json`` by fingerprint (text, two neighbours
  each side, source line) and re-anchored on every listing: ``placed``,
  ``moved``, ``check`` (a likely guess, timed with a badge, PLAN Q5),
  ``ambiguous`` or ``orphan`` (not timed). A mark is never moved silently, and
  a lone survivor of identical copies is ``ambiguous`` but ``confirmable``.

A request naming the rows it read (``sass_sha256`` or ``cubin_sha256``) on
another build is refused ``stale_listing``: a pc names a row only on its own code.
A capture's ``points.marks`` (true, names, or ``{"except": [names]}``) is
expanded on the timed listing by :func:`expand_request`.
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import threading
from rsi_core import forksafe
import time
from typing import Any, Dict, List, Optional, Tuple
from rsi_core import serve_mode
from rsi_core.io import atomic_write_json, locked

from .. import operation_budget as budget_clock
from .. import items, product_cache, stages, versions
from ..stamps import utc_stamp
from .validate import _OpConfig, _artifact_dir, _ms, _req_name, refuse
from .validate import unknown_keys as _unknown_keys

SCHEMA = "ktime_marks@1"
STORE_SCHEMA = "ktime_marks_store@1"
STORE_FILE = "ktime_marks.json"
MAX_MARKS = 256
NEIGHBOURS = 2
OPS = ("list", "add", "rename", "remove", "move", "confirm")
_CACHE_EPOCH = 0
SOURCES = ("sass", "cuda", "block")
# best first; the first three are timed
STATUSES = ("placed", "moved", "check", "ambiguous", "orphan", "not_placed")
TIMED = frozenset(("placed", "moved", "check"))
_KEYS = frozenset({"name", "function", "patch_id", "op", "mark", "cubin_sha256",
                   "sass_sha256", "prewarm"})
# The capture panel's read asks for a prewarm: a cold quick ktime spent 5.6-6.3 s starting its
# workflow worker before a 0.5 s batch, and this read comes before the press. The SASS pane's
# reads (every kernel open and build) never ask, so opening a kernel holds no worker. A start
# is a Python process of about 100 ms even when the worker is up, hence once a minute at most.
_PREWARM_EVERY_S = 60.0
_PREWARMED: Dict[Tuple[str, str], float] = {}
_PREWARM_LOCK = forksafe.fresh(threading.Lock())
# False on a serve that runs nothing (set at serve start): no capture there could use the worker.
PREWARM_ALLOWED = True
_SHA_RE = re.compile(r"[0-9a-f]{64}")
# An instance name ("tile · 1/2") for a mark the kernel reaches more than once.
# Only this exact spelling, which the name rule reserves
# (inline_sass.syntax.mark_name_why): "base · extra" is a mark of its own.
_INSTANCE_RE = re.compile(r"(.+) · [0-9]+/[0-9]+", re.DOTALL)
# The listing's -gi pass, which a mark before an inlined call needs for the call site (its inline
# chain), gives up long before a pass a build needs, as a refusal's source lines do
# (ktime/where.py:source_map), and the listing then falls back to the -g pass. CUDA 13.4's -gi
# grows without bound on some rewritten line tables, by about 1 GB every 3 s on lesson 07-01's
# patched rmsnorm, while a healthy pass stays small: 03-02's 80 KB cubin reads in 63 MB, and a
# large one takes about 30 MB per MiB of cubin, so the bound is twice that. An
# operator's KSCOPE_NVDISASM_VCAP_MB or KSCOPE_NVDISASM_TIMEOUT_S replaces it.
GI_VCAP_MB = 1024
GI_VCAP_MB_PER_MIB = 64
GI_TIMEOUT_S = 30.0
# a refused -gi pass, remembered so the next read runs the -g pass alone: a memory refusal for
# good (the same bytes grow the same way), a time refusal for a while (it may be the box's load)
_GI_REFUSED: "collections.OrderedDict[tuple, Tuple[str, float]]" = collections.OrderedDict()
_GI_REFUSED_LOCK = forksafe.fresh(threading.Lock())
_GI_TIME_REFUSAL_TTL_S = 600.0


def base_name(name: str) -> str:
    """The mark an instance copies ("tile" for "tile · 1/2"), else ``name``;
    read the same way as launchpane.js markBase."""
    m = _INSTANCE_RE.fullmatch(name) if isinstance(name, str) else None
    return m.group(1) if m else name
_MARK_KEYS = {
    "add": frozenset({"kind", "name", "at", "first", "last"}),
    "rename": frozenset({"id", "name"}),
    "remove": frozenset({"id"}),
    "move": frozenset({"id", "at", "first", "last"}),
    "confirm": frozenset({"id"}),
}


_LABEL_NUM_RE = re.compile(r"\.L_x_\d+")
_REG_RE = re.compile(r"\b(UR|R|UP|P)(\d+)\b")


def canon(text: Optional[str]) -> Optional[str]:
    """``text`` with nvdisasm label numbers masked: ``.L_x_7`` renumbers
    whenever a branch is added above."""
    return None if text is None else _LABEL_NUM_RE.sub(".L_x_#", text)


def shape(text: Optional[str]) -> Optional[str]:
    """:func:`canon` with register and predicate numbers masked (``R4`` ->
    ``R#``); ``RZ``, ``PT`` and special registers stay."""
    c = canon(text)
    return None if c is None else _REG_RE.sub(lambda m: m.group(1) + "#", c)


def store_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, STORE_FILE)


def _empty_store() -> dict:
    return {"schema": STORE_SCHEMA, "next_id": 1, "functions": {}}


def load_store(workdir: str, name: str) -> dict:
    """The store, or a fresh one. A file that is not a store refuses
    (ValueError): overwriting it would lose the user's marks."""
    path = store_path(workdir, name)
    if not os.path.lexists(path):
        return _empty_store()
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError(f"{STORE_FILE} is a symlink or not a regular file")
    with open(path, "rb") as f:
        doc = json.loads(f.read().decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != STORE_SCHEMA \
            or not isinstance(doc.get("functions"), dict):
        raise ValueError(f"{STORE_FILE} is not a {STORE_SCHEMA} document")
    nid = doc.get("next_id")
    if isinstance(nid, bool) or not isinstance(nid, int) or nid < 1:
        raise ValueError(f"{STORE_FILE}: next_id {nid!r} is not an int >= 1")
    return doc


def _store_lock(path: str):
    """Exclusive lock on ``<store>.lock``: two serves may share a workdir."""
    return locked(path)


def _write_store(path: str, doc: dict) -> None:
    atomic_write_json(path, doc, indent=1, sort_keys=True, mode=0o644, fsync_dir=True)


@contextlib.contextmanager
def locked_store(cfg: _OpConfig, name: str):
    """Read-modify-write under the lock, yielding ``(doc, ctl)``;
    ``ctl['write'] = False`` or an exception writes nothing."""
    path = store_path(cfg.workdir, name)
    with _store_lock(path):
        doc = load_store(cfg.workdir, name)
        ctl = {"write": True}
        yield doc, ctl
        if not ctl["write"]:
            return
        _write_store(path, doc)


class Listing:
    """One function of one cubin as the SASS pane lists it: ``rows`` (labels
    out) and ``insns`` (every row of the cubin)."""

    def __init__(self, *, name: str, function: str, patch_id: int,
                 generation: int, cubin_path: str, cubin_sha256: str,
                 insns: list, art: dict, chain_why: Optional[str] = None):
        self.name, self.function = name, function
        # None when the rows carry their inline chains (the -gi pass), else why they do not
        self.chain_why = chain_why
        self.patch_id, self.generation = patch_id, generation
        self.cubin_path, self.cubin_sha256 = cubin_path, cubin_sha256
        self.insns = insns
        self.art = art
        self.rows = sorted((r for r in insns
                            if r.func == function and r.label is None
                            and r.idx >= 0), key=lambda r: r.idx)
        self._pc = {int(r.addr): i for i, r in enumerate(self.rows)}
        from .ktime_blocks import line_join, line_join_at
        self.orig, _dup = line_join(art)
        self.orig_at, _dup = line_join_at(art)
        self._facts = None
        self._facts_why: Optional[str] = None
        self._closed = None             # (blocked rows, spin back edges)
        self._sass: Optional[str] = None
        self._calls = None              # (basename, line) -> [(row, the callee frame)]

    def call_sites(self) -> dict:
        """``{(basename, original line): [(row, callee frame), ...]}``: each row whose inline
        chain names that line as a call site, at the innermost frame that names it (the one
        nearest the row's own line), rows in order. Built once: every mark on an inlined call
        looks its line up here."""
        if self._calls is None:
            calls: dict = {}
            for i, r in enumerate(self.rows):
                chain = getattr(r, "chain", None)
                if not chain or len(chain) < 2:
                    continue
                seen = set()
                # every frame but the deepest is a call site
                for k in range(1, len(chain)):
                    o = self.orig_at(*chain[k])
                    if o is not None and o not in seen:
                        seen.add(o)
                        calls.setdefault(o, []).append((i, chain[k - 1]))
            self._calls = calls
        return self._calls

    def sass_sha256(self) -> Optional[str]:
        """Digest of this function's ``[addr, encoding]`` pairs, the listing
        identity shared with ktime, the trace and NCU source; None when a row
        has no encoding."""
        if self._sass is None:
            pairs = []
            for r in self.rows:
                ic = getattr(r, "ic", None)
                if not isinstance(ic, int):
                    pairs = []
                    break
                pairs.append([int(r.addr), f"{ic:032x}"])
            from .ncu_source import sass_sha256
            self._sass = sass_sha256(pairs) if pairs else ""
        return self._sass or None

    def identity(self) -> dict:
        return {"cubin_sha256": self.cubin_sha256,
                "sass_sha256": self.sass_sha256(),
                "patch_id": self.patch_id, "generation": self.generation}

    def row_of_pc(self, pc) -> Optional[int]:
        try:
            a = int(pc, 16) if isinstance(pc, str) else int(pc)
        except (TypeError, ValueError):
            return None
        return self._pc.get(a)

    def pc(self, i: int) -> str:
        return "0x%x" % int(self.rows[i].addr)

    def text(self, i: int) -> Optional[str]:
        return self.rows[i].sass if 0 <= i < len(self.rows) else None

    def facts(self):
        """The ktime planner's facts (CFG, dominators), or None with
        :attr:`facts_why`. Built on first use."""
        if self._facts is None and self._facts_why is None:
            self._facts, self._facts_why = _function_facts(self)
        return self._facts

    @property
    def facts_why(self) -> Optional[str]:
        return self._facts_why


_FACTS_CACHE: "collections.OrderedDict[tuple, Any]" = collections.OrderedDict()
_FACTS_LOCK = forksafe.fresh(threading.Lock())


def _function_facts(lst: Listing):
    memo = product_cache.memory_memo((__name__, 'facts'), _FACTS_CACHE)
    from ..ktime.memo import decoder_identity
    key = (lst.cubin_sha256, lst.function, decoder_identity())
    with _FACTS_LOCK:
        epoch = _CACHE_EPOCH
        hit = memo.get(key) if memo is not None else None
        if hit is not None:
            memo.move_to_end(key)
            return hit
    try:
        from ..inline_sass.matcher import FunctionRows, function_regcounts
        from ..ktime import plan as _plan
        with open(lst.cubin_path, "rb") as f:
            data = f.read()
        # matcher.decode_functions' construction over rows we already hold
        texts, ics, addrs, lines, labels = [], [], [], [], {}
        for r in lst.insns:
            if r.func != lst.function:
                continue
            if r.label is not None and r.idx < 0:
                labels[r.label] = len(texts)
                continue
            texts.append(r.sass)
            ics.append(r.ic)
            addrs.append(r.addr)
            lines.append(r.line)
        if addrs != [r.addr for r in lst.rows]:
            raise RuntimeError("the planner's rows are not the listing's rows")
        rows = FunctionRows(name=lst.function, texts=texts, ics=ics,
                            addrs=addrs, labels=labels, lines=lines,
                            regcount=function_regcounts(data).get(lst.function))
        from .ktime_ops import engine_arch
        from .run import cubin_arch
        arch = engine_arch(cubin_arch(lst.cubin_path))
        if arch is None:
            raise RuntimeError(f"{cubin_arch(lst.cubin_path) or 'this arch'} "
                               "is not an arch ktime times")
        facts = _plan.function_facts(
            rows, arch=arch, check_calls=False,
            # a jump table's case edges: the cubin's own record (D13)
            branch_targets=_plan.cubin_indirect_targets(data, lst.function))
        out = (facts, None)
    except Exception as e:                  # display layer: say why, go on
        return None, f"{type(e).__name__}: {e}"     # not kept: the next listing asks again
    with _FACTS_LOCK:
        if memo is not None and epoch == _CACHE_EPOCH:
            memo[key] = out
            memo.move_to_end(key)
            while len(memo) > 4:
                memo.popitem(last=False)
    return out


def _read_artifact(cfg: _OpConfig, name: str) -> Tuple[Optional[dict], Optional[str]]:
    """The artifact, parsed once per version and shared (``artifact_parse``): read it only."""
    from .artifact_parse import load
    try:
        return load(versions.artifact_path(cfg.data_dir, name)), None
    except (OSError, ValueError) as e:
        return None, (f"cannot read the artifact {name}.json "
                      f"({type(e).__name__}); rebuild the kernel")


def _art_key(cfg: _OpConfig, name: str):
    """The stat identity of the current artifact's file, or None. A new version is another file,
    so its key differs too."""
    from ..statkey import stat_key
    try:
        return stat_key(versions.artifact_path(cfg.data_dir, name))
    except OSError:
        return None


def _chain_why(nvtools, e, vcap_mb: int, limit_s: float) -> str:
    """Why a listing has no inline chains, from the -gi pass's DisasmError or DisasmParseError
    ``e``, naming the bound it passed and the knob that raises it."""
    bound = getattr(e, "bound", None)
    if bound == "memory":
        what = (f"was too large to read: nvdisasm -gi stopped at the listing's {vcap_mb} MB "
                f"address-space bound ({nvtools.VCAP_ENV} raises it)")
    elif bound == "time":
        what = (f"was too large to read: nvdisasm -gi ran past the listing's {limit_s:g} s "
                f"bound ({nvtools.TIMEOUT_ENV} raises it)")
    elif isinstance(e, nvtools.DisasmError):
        first = (str(e.stderr or "").strip().splitlines() or ["no message"])[0][:200]
        what = f"could not be read: nvdisasm -gi failed (exit {e.returncode}: {first})"
    else:
        first = (str(e).strip().splitlines() or ["no message"])[0][:200]
        what = f"could not be read: the -gi listing did not parse ({first})"
    return f"the inline chain {what}, so the listing was read from the -g pass, which has none"


def _gi_bounds(nvtools, size: int) -> Tuple[int, float]:
    """The listing's bounds for its -gi pass over ``size`` bytes of cubin: an operator's knob
    when set, else GI_VCAP_MB and GI_TIMEOUT_S, scaled with the cubin."""
    mib = size / (1 << 20)
    vcap_mb, limit_s = max(GI_VCAP_MB, int(GI_VCAP_MB_PER_MIB * mib)), GI_TIMEOUT_S + 10 * mib
    try:
        knob = int(os.environ.get(nvtools.VCAP_ENV, "").strip() or 0)
    except ValueError:
        knob = 0
    if knob > 0:
        vcap_mb = knob
    try:
        if float(os.environ.get(nvtools.TIMEOUT_ENV, "").strip() or 0) > 0:
            limit_s = float("inf")      # nvdisasm_bounds takes the knob's
    except ValueError:
        pass
    return vcap_mb, limit_s


def _nvdisasm_id(nvtools) -> Optional[str]:
    """The sha256 of the nvdisasm a pass runs (rsi_core.nvdisasm.identity, hashed once per
    binary), so a remembered refusal ends with a toolkit that reads the cubin; None if unknown."""
    try:
        return nvtools._nvd.identity().sha256
    except Exception:       # noqa: BLE001 — the pass itself will say what is wrong
        return None


def _disasm_rows(nvtools, cubin_path: str, cubin_sha256: Optional[str] = None
                 ) -> Tuple[list, Optional[str]]:
    """``(rows, chain_why)``: the rows with their inline chains from the bounded -gi pass, or,
    when that pass refuses, passes its bound or does not parse, the rows of the -g pass (under
    the pass's own bounds) and why they have no chain. A refusal is remembered (_GI_REFUSED) by
    the cubin's content (``cubin_sha256``, hashed here when not given) and the nvdisasm that
    made it, so a listing of the same bytes read again runs the -g pass alone."""
    memo = product_cache.memory_memo((__name__, 'refused'), _GI_REFUSED)
    if cubin_sha256 is None:
        from ..patch_stack import _sha256_file
        cubin_sha256 = _sha256_file(cubin_path)
    st = os.stat(cubin_path)
    with nvtools.tighter_bounds(*_gi_bounds(nvtools, st.st_size)):
        vcap_mb, limit_s = nvtools.nvdisasm_bounds(cubin_path)
        key = (cubin_sha256, vcap_mb, limit_s, _nvdisasm_id(nvtools))
        with _GI_REFUSED_LOCK:
            epoch = _CACHE_EPOCH
            why, until = memo.get(key, (None, 0.0)) if memo is not None else (None, 0.0)
        if why is None or time.monotonic() > until:
            try:
                return nvtools.disasm(cubin_path, include_labels=True, encodings=True,
                                      inline_info=True), None
            except (nvtools.DisasmError, nvtools.DisasmParseError) as e:
                why = _chain_why(nvtools, e, vcap_mb, limit_s)
                bound = getattr(e, "bound", None)
                if bound in ("memory", "time"):
                    until = (float("inf") if bound == "memory"
                             else time.monotonic() + _GI_TIME_REFUSAL_TTL_S)
                    with _GI_REFUSED_LOCK:
                        if memo is not None and epoch == _CACHE_EPOCH:
                            memo[key] = (why, until)
                            memo.move_to_end(key)
                            while len(memo) > 16:
                                memo.popitem(last=False)
    return nvtools.disasm(cubin_path, include_labels=True, encodings=True), why


# Listings kept while their inputs hold. The SASS pane and the capture panel each list one
# kernel's marks after every open and build, and a listing of the Llama megakernel was a 3 s -gi
# parse plus a 1.5 s read of its 47 MB artifact, every time. The key is the cubin (path and
# bytes), the function asked for, the patch and its generation, the artifact file's stat
# identity, and the bounds and nvdisasm the -gi pass would run under. Only a full -gi listing is
# kept: a pass that was refused or ran past its bound is asked again next time, as before
#. Callers only read a listing; a kept one of the megakernel holds about 25 MB.
_LISTINGS: "collections.OrderedDict[tuple, Listing]" = collections.OrderedDict()
_LISTINGS_LOCK = forksafe.fresh(threading.Lock())
_LISTINGS_MAX = 2
_UNREAD_ART_KEYS = frozenset({"functions", "ptx_source", "parts"})


def listing_for(cfg: _OpConfig, name: str, function: str, pid: int, pj: dict,
                *, cubin_path: Optional[str] = None
                ) -> Tuple[Optional[Listing], Optional[Tuple[int, dict]]]:
    """The listing of ``function`` at patch ``pid`` (0 = base). ``cubin_path``
    skips the lookup."""
    memo = product_cache.memory_memo((__name__, 'listings'), _LISTINGS)
    with _LISTINGS_LOCK:
        epoch = _CACHE_EPOCH
    from .patches import _find_cubin, _generation, _no_cubin_refusal, _sha256_file
    if cubin_path is None:
        if pid == 0:
            cubin_path = _find_cubin(cfg, name)
            if cubin_path is None:
                return None, _no_cubin_refusal(name, cfg)
        else:
            rec = (pj.get("patches") or {}).get(str(pid))
            if not isinstance(rec, dict) or not isinstance(rec.get("cubin"), str):
                from .patches import unknown_patch_refusal
                return None, unknown_patch_refusal(
                    cfg, name, pid, [k for k in (pj.get("patches") or {}) if str(k).isdigit()])
            cubin_path = os.path.join(cfg.workdir, name, rec["cubin"])
            if not os.path.exists(cubin_path):
                return None, refuse(404, "request", "cubin_missing",
                                    f"patch p{pid} cubin file is missing on disk")
    from .. import nvtools
    art_key = _art_key(cfg, name)
    key = stamp = None
    try:
        sha, stamp = nvtools.content_and_stamp(cubin_path)
        # the bounds the -gi pass would run under: a tighter one asks the pass again
        with nvtools.tighter_bounds(*_gi_bounds(nvtools, os.path.getsize(cubin_path))):
            bounds = nvtools.nvdisasm_bounds(cubin_path)
        key = (os.path.realpath(cubin_path), sha, function, pid, _generation(pj), art_key,
               bounds, _nvdisasm_id(nvtools))
    except OSError:
        pass                            # the pass below says what is wrong with the cubin
    if key is not None and art_key is not None:
        with _LISTINGS_LOCK:
            hit = memo.get(key) if memo is not None else None
            if hit is not None:
                memo.move_to_end(key)
                return hit, None
    art, why = _read_artifact(cfg, name)
    if art is None:
        return None, refuse(409, "ktime-marks", "no_artifact", why)
    try:
        cubin_sha256 = _sha256_file(cubin_path)
        with stages.span("disasm"):
            insns, chain_why = _disasm_rows(nvtools, cubin_path, cubin_sha256)
    except budget_clock.BudgetExpired:
        raise                           # the op's own deadline, answered by its own name
    except Exception as e:
        return None, refuse(200, "ktime-marks", "disasm_failed",
                            f"cannot disassemble the listing with its line "
                            f"table: {type(e).__name__}: {e}")
    present = sorted({r.func for r in insns if r.idx >= 0})
    if function not in present:
        # a plain name for the cubin's symbol (entries.resolve_among)
        from ..entries import resolve_among
        sym, why = resolve_among(present, function)
        if why is not None:
            return None, refuse(404, "request", "ambiguous_function", why)
        if sym is not None:
            function = sym
    lst = Listing(name=name, function=function, patch_id=pid,
                  generation=_generation(pj), cubin_path=cubin_path,
                  cubin_sha256=cubin_sha256, insns=insns, art=art,
                  chain_why=chain_why)
    if not lst.rows:
        return None, refuse(404, "request", "unknown_function",
                            f"function {function!r} is not in this listing "
                            f"(present: {present})")
    # A listing reads no other function's rows and no PTX, and its own function's rows only
    # without inline chains (_base_call_sites): a kept listing, always -gi, holds none of them.
    fns = art.get("functions")
    lst.art = {k: v for k, v in art.items() if k not in _UNREAD_ART_KEYS}
    if chain_why is not None:
        lst.art["functions"] = ({lst.function: fns[lst.function]}
                                if isinstance(fns, dict) and lst.function in fns else {})
    # kept only when the cubin is still the bytes hashed before the pass, and the artifact the
    # file it was before the read
    if (key is not None and art_key is not None and key[1] == cubin_sha256
            and chain_why is None and nvtools.same_file(cubin_path, stamp)
            and _art_key(cfg, name) == art_key):
        with _LISTINGS_LOCK:
            if memo is not None and epoch == _CACHE_EPOCH:
                memo[key] = lst
                memo.move_to_end(key)
                while len(memo) > _LISTINGS_MAX:
                    memo.popitem(last=False)
    return lst, None


def _near(lst: Listing, i: int) -> Tuple[list, list]:
    return ([lst.text(i - k) for k in range(NEIGHBOURS, 0, -1)],
            [lst.text(i + k) for k in range(1, NEIGHBOURS + 1)])


def _same(lst: Listing, i: int, fp: dict, how) -> bool:
    before, after = _near(lst, i)
    return ([how(t) for t in before] == [how(t) for t in fp.get("before") or []]
            and [how(t) for t in after] == [how(t) for t in fp.get("after") or []])


def _src_of(lst: Listing, i: int) -> Tuple[Optional[str], Optional[int]]:
    o = lst.orig(lst.rows[i])
    return (None, None) if o is None else o


def fingerprint(lst: Listing, i: int) -> dict:
    """What remembers row ``i`` of ``lst`` across rebuilds and edits."""
    before, after = _near(lst, i)
    cand = [j for j in range(len(lst.rows))
            if canon(lst.text(j)) == canon(lst.text(i))
            and _same(lst, j, {"before": before, "after": after}, canon)]
    f, ln = _src_of(lst, i)
    return {"pc": lst.pc(i), "text": lst.text(i), "before": before,
            "after": after, "file": f, "line": ln,
            # rank among exact twins (unrolled copies): what tells them apart
            "twin": [cand.index(i) if i in cand else 0, max(len(cand), 1)],
            # a row alone with its text survives an edit beside it (tier 3)
            "alike": sum(1 for j in range(len(lst.rows))
                         if canon(lst.text(j)) == canon(lst.text(i))),
            **lst.identity()}


def reanchor(fp: dict, lst: Listing) -> dict:
    """``{status, row?, was?, why?, candidates?, note?, sole?}`` for one
    fingerprint on ``lst``, tiers in order. ``sole`` is a lone survivor of
    identical copies: never timed, but a confirm places the anchor there."""
    was = fp.get("pc")
    # 1. same bytes, same pc
    if fp.get("cubin_sha256") == lst.cubin_sha256:
        i = lst.row_of_pc(was)
        if i is not None and lst.text(i) == fp.get("text"):
            return {"status": "placed", "row": i}
    # 2. same text and neighbours, exactly one row
    exact = [j for j in range(len(lst.rows))
             if canon(lst.text(j)) == canon(fp.get("text"))
             and _same(lst, j, fp, canon)]
    twin = fp.get("twin") or [0, 1]
    if len(exact) == 1:
        i = exact[0]
        if isinstance(twin, list) and len(twin) == 2 and isinstance(twin[1], int) \
                and twin[1] > 1:
            # one of several identical rows is left, and it may be another
            # copy: a coin flip is never timed, one confirm places it
            return {"status": "ambiguous", "was": was,
                    "candidates": [lst.pc(i)], "sole": i,
                    "why": (f"it was one of {twin[1]} identical rows; the one "
                            "left may be another copy: confirm it")}
        return ({"status": "placed", "row": i} if lst.pc(i) == was else
                {"status": "moved", "row": i, "was": was})
    if len(exact) > 1:
        if isinstance(twin, list) and len(twin) == 2 and twin[1] == len(exact) \
                and 0 <= twin[0] < len(exact):
            # as many twins as when placed: the same rank is likely the same copy
            i = exact[twin[0]]
            return {"status": "check", "row": i, "was": was,
                    "note": (f"one of {len(exact)} identical rows (copy "
                             f"{twin[0] + 1}, as when it was placed): check it")}
        return {"status": "ambiguous", "was": was,
                "candidates": [lst.pc(j) for j in exact],
                "why": (f"{len(exact)} rows have its text and neighbours "
                        f"(was {was}): place it again")}
    # 3. the only row with its text, then and now, with a neighbour or its
    #    source line still beside it: likely, so check
    src = (fp.get("file"), fp.get("line"))
    alike = [j for j in range(len(lst.rows))
             if canon(lst.text(j)) == canon(fp.get("text"))]
    if len(alike) == 1 and fp.get("alike") == 1:
        i = alike[0]
        before, after = _near(lst, i)
        fb, fa = fp.get("before") or [], fp.get("after") or []
        near = ((before and fb and before[-1] is not None
                 and canon(before[-1]) == canon(fb[-1]))
                or (after and fa and after[0] is not None
                    and canon(after[0]) == canon(fa[0]))
                or (src[1] is not None and _src_of(lst, i) == src))
        if near:
            return {"status": "check", "row": i, "was": was,
                    "note": ("its neighbours changed, and it is the only row "
                             "with its text, as when it was placed: check it")}
    # 4. same shape and source line, exactly one row
    like = [j for j in range(len(lst.rows))
            if shape(lst.text(j)) == shape(fp.get("text"))
            and _src_of(lst, j) == src and _same(lst, j, fp, shape)]
    if len(like) == 1:
        i = like[0]
        return {"status": "check", "row": i, "was": was,
                "note": ("re-anchored by shape: registers changed, same "
                         "source line and neighbours; check it")}
    if len(like) > 1:
        return {"status": "ambiguous", "was": was,
                "candidates": [lst.pc(j) for j in like],
                "why": (f"{len(like)} rows have its shape and source line "
                        f"(was {was}): place it again")}
    text_here = any(canon(lst.text(j)) == canon(fp.get("text"))
                    for j in range(len(lst.rows)))
    return {"status": "orphan", "was": was,
            "why": ((f"its text is still here but not beside its old "
                     f"neighbours (was {was}): place it again")
                    if text_here else
                    f"no row has its text any more (was {was}): place it again")}


_RANK = {s: k for k, s in enumerate(STATUSES)}


def _sure_row(r: dict) -> Optional[int]:
    """The row a confirm anchors on: the resolved row or the lone survivor."""
    return r["row"] if r["status"] in TIMED else r.get("sole")


def _pane_entry(m: dict, lst: Listing) -> dict:
    e = {"id": m["id"], "name": m["name"], "kind": m["kind"], "source": "sass"}
    if m["kind"] == "mark":
        r = reanchor(m["at"], lst)
        e["status"] = r["status"]
        if "row" in r:
            e["at"], e["row"], e["text"] = lst.pc(r["row"]), r["row"], lst.text(r["row"])
        for k in ("was", "why", "candidates", "note"):
            if k in r:
                e[k] = r[k]
        if r["status"] not in TIMED and r.get("sole") is not None:
            e["confirmable"] = True
        return e
    rf, rl = reanchor(m["first"], lst), reanchor(m["last"], lst)
    # the worse end names the status; an end a confirm cannot settle is worse
    worst = max((rf, rl), key=lambda r: (_RANK[r["status"]], r.get("sole") is None))
    e["status"] = worst["status"]
    notes = [r["note"] for r in (rf, rl) if r.get("note")]
    if e["status"] in TIMED:
        f, l = rf["row"], rl["row"]
        if f > l:
            e["status"] = "orphan"
            e["why"] = (f"its ends crossed: the first row ({lst.pc(f)}) is now "
                        f"after the last ({lst.pc(l)}); place it again")
        else:
            e.update(first=lst.pc(f), last=lst.pc(l), rows=[f, l],
                     text=lst.text(f))
            if "was" in rf or "was" in rl:
                e["was"] = [m["first"].get("pc"), m["last"].get("pc")]
    else:
        ends = [(n, r) for n, r in (("first", rf), ("last", rl))
                if r["status"] not in TIMED]
        f, l = _sure_row(rf), _sure_row(rl)
        if all(r.get("sole") is not None for _n, r in ends) and f > l:
            e["status"] = "orphan"
            e["why"] = (f"its ends crossed: the first row ({lst.pc(f)}) is now "
                        f"after the last ({lst.pc(l)}); place it again")
        elif all(r.get("sole") is not None for _n, r in ends):
            # every unresolved end is a lone survivor: one confirm places it
            e["why"] = "; ".join(f"its {n} row: {r['why']}" for n, r in ends)
            e["candidates"] = list(dict.fromkeys(r["candidates"][0] for _n, r in ends))
            e["confirmable"] = True
        else:
            end = "first" if worst is rf else "last"
            e["why"] = f"its {end} row: {worst['why']}"
            if worst.get("candidates"):
                e["candidates"] = worst["candidates"]
        e["was"] = [m["first"].get("pc"), m["last"].get("pc")]
    if notes and e["status"] in TIMED:
        e["note"] = "; ".join(notes)
    return e


def _dominates(lst: Listing, a: int, b: int, dominates=None) -> Optional[bool]:
    """``dominates``: the cfg module's, when the caller asks many pairs."""
    facts = lst.facts()
    if facts is None:
        return None
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    ba, bb = cfg.block_of[a], cfg.block_of[b]
    if ba == bb:
        return a <= b
    if dominates is None:
        from ..ktime import plan as _plan
        dominates = _plan.cfg_module().dominates
    return bool(dominates(facts.idoms, ba, bb))


def _heads(lst: Listing, on: List[int]) -> Tuple[List[int], Optional[str]]:
    """Rows of ``on`` no other row of ``on`` dominates (unreachable out), or
    ``([first], note)`` when dominance is unknown."""
    facts = lst.facts()
    if facts is None:
        return [min(on)], (f"dominance unknown ({lst.facts_why}); placed on "
                           "the line's first row")
    live = [i for i in on if i in facts.reachable_rows]
    if not live:
        return [], None
    from ..ktime import plan as _plan
    dom = _plan.cfg_module().dominates
    heads = [b for b in live
             if not any(a != b and _dominates(lst, a, b, dom) for a in live)]
    return sorted(heads), None


def _inlined_at(lst: Listing, base: str, line: int
                ) -> Tuple[List[int], Optional[str]]:
    """Rows an inlined call at ``(base, line)`` emitted, with a note: they carry
    the callee's lines, and the outermost inline frame is the call site."""
    hits = lst.call_sites().get((base, line))
    if not hits:
        return [], None
    rows = [i for i, _frame in hits]
    inner = hits[0][1]
    inner = lst.orig_at(*inner) or inner
    return rows, (f"line {line} emitted no row of its own: it is an inlined "
                  f"call, so the mark is before the callee's first row "
                  f"({inner[0]}:{inner[1]})")


def _base_call_sites(lst: Listing) -> Optional[frozenset]:
    """For a listing without inline chains: every ``(basename, line)`` the base build's rows of
    this function name as a call site, from the artifact's rows (read with -gi), or None when
    the artifact holds no rows of the function."""
    fn = (lst.art.get("functions") or {}).get(lst.function)
    rows = fn.get("split_insns") if isinstance(fn, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    out = set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        # a row's frames, else (as provenance.chain_of reads it) the [file, line] pairs that an
        # artifact built before 2026-10-30 carries, or that a malformed frames value leaves; two
        # loops, since one that tells the two apart per frame took 10% longer on 108k rows. A frame
        # marked glue (an Inline SASS marker loop's call) is no call site, as chain_of drops it.
        frames = r.get("inline_frames")
        if frames and isinstance(frames, list):
            for f in frames[1:]:
                if isinstance(f, dict) and not f.get("glue"):
                    o = lst.orig_at(f.get("file"), f.get("line"))
                    if o is not None:
                        out.add(o)
            continue
        if frames and isinstance(frames, str):
            continue                  # chain_of's chain, whose characters name no call site
        pairs = r.get("inline")
        for f in pairs[1:] if isinstance(pairs, list) else ():
            if isinstance(f, list) and len(f) == 2:
                o = lst.orig_at(f[0], f[1])
                if o is not None:
                    out.add(o)
    return frozenset(out)


def _cuda_entries(lst: Listing) -> List[dict]:
    marks = lst.art.get("source_marks") or []
    if not isinstance(marks, list) or not marks:
        return []
    # no chains (the -gi pass refused): the base build's call sites say which rowless line is an
    # inlined call, so such a mark is this kernel's and needs the chain
    calls = _base_call_sites(lst) if lst.chain_why else None
    here = [lst.orig(r) for r in lst.rows]
    others = {lst.orig(r) for r in lst.insns
              if r.func != lst.function and r.label is None and r.idx >= 0}
    out = []
    which: Dict[int, int] = {}          # id(entry) -> the mark's number
    for k, m in enumerate(marks, 1):
        if not isinstance(m, dict) or not isinstance(m.get("name"), str):
            continue
        base = os.path.basename(str(m.get("file") or ""))
        nl, pl = m.get("next_line"), m.get("prev_line")
        origin = {"file": m.get("file"), "line": m.get("line"),
                  "next_line": nl}
        on = [i for i, o in enumerate(here) if o == (base, nl)]
        e = {"id": f"c{k}", "name": m["name"], "kind": "mark",
             "source": "cuda", "origin": origin}
        call_note = None
        if not on:
            # an inlined call at the marked line: its rows are this kernel's
            # even when another kernel has a direct row on that line
            on, call_note = _inlined_at(lst, base, nl)
        blk = m.get("block")
        blk = blk if isinstance(blk, list) and len(blk) == 2 else None
        # without the chain, a helper inlined in the block carries the helper's lines and only
        # the chain ties its rows to the block, so the block's own rows may come after them
        blk_needs_chain = bool(not on and blk and lst.chain_why and (
            calls is None or any(c[0] == base and blk[0] <= c[1] <= blk[1] for c in calls)))
        if not on and blk and not blk_needs_chain:
            # right before a block, whose header emits no row: the block's own rows, a helper's
            # inlined into it among them (by a call site in the block)
            on = [i for i, r in enumerate(lst.rows)
                  if any(o is not None and o[0] == base and blk[0] <= o[1] <= blk[1]
                         for o in [here[i]] + [lst.orig_at(*f) for f in
                                               (getattr(r, "chain", None) or ())[1:]])]
            call_note = (f"line {nl} opens a block: the mark is before the block's "
                         "first row") if on else None
        inlined = calls is not None and (base, nl) in calls
        # the base rows' call sites tie a rowless line, or a call inside its block, to this kernel
        owned = inlined or bool(blk and calls is not None and any(
            c[0] == base and blk[0] <= c[1] <= blk[1] for c in calls))
        if not on and not owned:
            if (base, nl) in others:
                    continue                    # another kernel's mark
            mine = [o[1] for o in here if o is not None and o[0] == base]
            if not mine or not (min(mine) <= int(m.get("line") or 0) <= max(mine)):
                    continue                    # not inside this kernel's code
        if blk_needs_chain:
            out.append({**e, "status": "not_placed",
                        "why": (f"line {nl} opens a block that may start with an inlined call, "
                                "whose rows only the inline chain ties to the block; "
                                f"{lst.chain_why}")})
            continue
        if not on and lst.chain_why and (calls is None or inlined):
            # without the chain an inlined call and folded code look alike: never call it folded
            what = ("is an inlined call in the base build, which only its inline chain places"
                    if inlined else "emitted no row of its own, and only its inline chain can "
                    "show whether it is an inlined call or folded code")
            out.append({**e, "status": "not_placed",
                        "why": f"the statement after it (line {nl}) {what}; {lst.chain_why}"})
            continue
        if not on and m.get("loop"):
            out.append({**e, "status": "not_placed",
                        "why": (f"the loop after it emitted no instruction on its line {nl} "
                                "(`do {` or `for (;;)` alone on the line, say), and a mark "
                                "finds its loop from a row of that line")})
            continue
        if not on:
            out.append({**e, "status": "not_placed",
                        "why": (f"the statement after it (line {nl}) emitted "
                                "no instruction: folded or dead code")})
            continue
        heads, hnote = _heads(lst, on)
        loop_note, moved = None, False
        if m.get("loop") in ("for", "while", "do") and len(heads) == 1:
            shared = (f"line {nl} holds `{m['lead']}` before it" if m.get("lead") else
                      f"its last line, {m.get('loop_end')}, holds more code after it"
                      if m.get("loop_tail") else None)
            entry, loop_note = _loop_entry(lst, heads[0], base, nl, m["loop"],
                                           m.get("loop_end"), shared, m.get("loop_body"))
            if entry is not None:
                # every other note spoke of the line's first row
                heads, hnote, call_note, moved = [entry], None, None, True
        elif m.get("loop") in ("for", "while", "do") and len(heads) > 1:
            loop_note = (f"line {nl} starts a loop, but its rows begin in {len(heads)} places "
                         "(copies of an inlined call, say), so each mark is at one place's "
                         "first row, which can come before or after its loop")
        if call_note:
            hnote = "; ".join(filter(None, (call_note, hnote)))
        if not heads:
            out.append({**e, "status": "not_placed",
                        "why": (f"every row of line {nl} is unreachable from "
                                "the kernel's first row")})
            continue
        for h_i, h in enumerate(heads):
            name = _fit_name(m["name"], f" · {h_i + 1}/{len(heads)}"
                             if len(heads) > 1 else "")
            notes = [x for x in (hnote, loop_note) if x]
            if pl is not None:
                facts = lst.facts()
                cfg = None if facts is None else (
                    facts.cfg_calls if facts.cfg_calls is not None else facts.cfg)
                # the mark is before row h, so a moved mark's own row can be one of them
                late = [j for j, o in enumerate(here)
                        if o == (base, pl) and (j > h or moved and j == h)
                        and (cfg is None or cfg.block_of[j] == cfg.block_of[h])]
                if late:
                    notes.append(f"the compiler moved {len(late)} row"
                                 f"{'s' if len(late) != 1 else ''} of line {pl} "
                                 "past this mark")
            if len(heads) == 1 and not moved:
                copies = sum(1 for j in on
                             if shape(lst.text(j)) == shape(lst.text(h)))
                if copies > 1:
                    notes.append(f"the first instruction of line {nl} repeats "
                                 f"{copies} times (an unrolled loop?): the "
                                 "mark is before the first; SASS marks time "
                                 "the others")
            if m.get("lead") and not moved:
                notes.append(f"line {nl} holds `{m['lead']}` before the marked "
                             "statement; the line table has no columns, so "
                             "the mark is timed at the line's first row, "
                             "before it")
            ent = {**e, "id": e["id"] + (f".{h_i + 1}" if len(heads) > 1 else ""),
                   "name": name, "status": "placed", "at": lst.pc(h), "row": h,
                   "text": lst.text(h)}
            if len(heads) > 1:
                ent["instance"] = [h_i + 1, len(heads)]
            if notes:
                ent["note"] = "; ".join(notes)
            out.append(ent)
            which[id(ent)] = k
    return _no_shared_rows(out, which, marks)


def _loop_entry(lst: Listing, head: int, base: str, line: int, kw: str,
                end: Optional[int], shared: Optional[str] = None,
                body_line: Optional[int] = None) -> Tuple[Optional[int], Optional[str]]:
    """``(row, note)``: for a mark right before a loop statement (``kw`` on ``line``,
    ending on ``end``, its body's code starting on ``body_line``), the row each warp that
    enters the statement's loop runs once on its way in, else ``(None, why)``, the
    mark staying on ``head``, the line's first row. ``shared`` names other code on the
    statement's first or last line.

    nvcc can lead a loop's line with code it files there (the accumulators' zeroing), so
    ``head`` can sit long before the loop. The statement's loop is the outermost natural loop
    each of whose located rows carries a line of the statement (a helper's row, at one of its
    call sites) and which holds a row of its control line (the ``for``/``while`` line, a
    ``do``'s closing ``while``). A clock read on the header itself fires on every trip, so
    the capture would keep the last; the row before the header, when it is a plain row and
    the loop's only way in falls from it, fires once per entry. Refused when a warp can run
    the statement's rows without that row (a remainder nvcc unrolled) or runs copies of the
    loop's rows before it (an iteration nvcc peeled), or the line table cannot tell (other
    code on its lines, a one-line loop with a guard)."""
    inside = False                      # the line's first row is in the statement's loop

    def kept(why: str):
        where = ("which is inside the loop, so a clock read there fires on every trip" if inside
                 else "which can come before the loop")
        return None, (f"line {line} starts a loop, but {why}, so the mark is at the line's "
                      f"first row, {lst.pc(head)}, {where}")
    if not isinstance(end, int) or isinstance(end, bool) or end < line:
        return kept("the artifact does not say where it ends (rebuild it)")
    if shared:
        return kept(f"{shared}, and the line table has no columns to tell that code's rows "
                    "from the loop's")
    facts = lst.facts()
    if facts is None:
        return kept(f"its rows could not be read ({lst.facts_why})")
    if lst.chain_why:
        calls = _base_call_sites(lst)
        if calls is None or any(c[0] == base and line <= c[1] <= end for c in calls):
            return kept(f"it may call an inlined helper, whose rows only their inline chains "
                        f"tie to it ({lst.chain_why})")
    cfg = facts.cfg
    bodies = facts.loop_bodies or {}
    at = [lst.orig(r) for r in lst.rows]
    ctrl = end if kw == "do" else line
    # the control line's rows are the loop's test and setup, unless the body shares that line
    # (an artifact from before loop_body: a one-line statement)
    ctrl_body = (body_line == ctrl) if isinstance(body_line, int) else line == end

    def lines_of(i):
        # a helper's row counts at each call site of its chain (none here without chains,
        # because then the statement calls no helper)
        chain = None if lst.chain_why else getattr(lst.rows[i], "chain", None)
        frames = [at[i]] + [lst.orig_at(*f) for f in (chain or ())[1:]]
        return [o[1] for o in frames if o is not None and o[0] == base]

    from ..regsite.spill import callee_rows
    callee = callee_rows(facts)

    def rows_of(body):
        # a subroutine a CALL reaches (a float divide's slow path) is in the loop's body, but
        # its rows carry no line of the statement
        return [i for b in body for i in range(cfg.blocks[b][0], cfg.blocks[b][1])
                if i not in callee]
    own = []
    for hb, body in bodies.items():
        located = [(at[i], lines_of(i)) for i in rows_of(body) if at[i] is not None]
        # a row of another file at no call site of this one is a caller's, around the helper
        if located and all(any(line <= x <= end for x in ls) for _o, ls in located) \
                and any(ctrl in ls for _o, ls in located):
            own.append(hb)
    outer = [hb for hb in own if not any(o != hb and hb in bodies[o] for o in own)]
    if not outer:
        return kept(f"no loop in the SASS lies within its lines {line}–{end} (an unrolled "
                    "loop, or one nvcc merged into another)")
    if len(outer) > 1:
        return kept(f"its lines hold {len(outer)} loops in the SASS (a remainder nvcc "
                    "split off, say)")
    hb = outer[0]
    hdr, body = cfg.blocks[hb][0], bodies[hb]
    from ..ktime.emit_law import CF_ROOTS
    ins = sorted((cfg.blocks[b][1] - 1, kind) for b, edges in cfg.raw_succ.items()
                 if b not in body for s, kind in edges if s == hb)
    if hdr == 0 or len(ins) != 1 or ins[0][0] != hdr - 1 or ins[0][1] not in ("ft", "brft"):
        return kept(f"its loop (header {lst.pc(hdr)}) is not entered only by falling from "
                    f"{lst.pc(hdr - 1) if hdr else 'the row above'}")
    entry = hdr - 1
    if facts.roots[entry] in CF_ROOTS:
        return kept(f"the row before its loop's header ({lst.pc(hdr)}) is control flow "
                    f"({facts.roots[entry]}), which may leave instead")
    if entry not in facts.reachable_rows:
        return kept(f"the row before its loop's header ({lst.pc(hdr)}) never runs")
    eb = cfg.block_of[entry]
    inside = cfg.block_of[head] in body
    if not inside:
        start, first = cfg.block_of[head], head
    else:
        # no row of the line comes before the loop: a warp can reach the statement only from
        # the top
        start, first = cfg.block_of[0], 0
    # the blocks a warp runs from the line's first row on its way to the entry
    way = ({start} | (_reach_back(cfg, eb, start) & _reach(cfg, start, eb))) - {eb}
    way_in = [i for b in way for i in range(*cfg.blocks[b]) if b != start or i >= first]
    way_in += [i for i in range(cfg.blocks[eb][0], entry) if eb != start or i >= first]

    def body_row(i):
        # a row of the statement's other lines, or one of its control line that does a body's
        # work when the body shares that line (the line's test and setup are not the body)
        op = _op_of(lst.text(i)).split(".")[0]
        ls = [x for x in lines_of(i) if line <= x <= end]
        return op not in _NO_WORK and (any(x != ctrl for x in ls)
                                       or ctrl_body and ctrl in ls and _is_work(lst.text(i)))
    early = [i for i in way_in if body_row(i)]
    # the blocks a warp can run without passing the entry, up to the first block that holds
    # code after the statement (nvcc files the join after a loop under its control line)
    todo = sorted({s for b in way for s, _k in cfg.raw_succ.get(b, ())} - way - {eb})
    seen: set = set()
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        rows = range(*cfg.blocks[b])
        side = next((i for i in rows if body_row(i)), None)
        if side is not None:
            return kept(f"a warp can run its rows without entering the loop (at "
                        f"{lst.pc(side)}: a remainder nvcc unrolled, say)")
        if not any(x > end for i in rows for x in lines_of(i)):
            todo.extend(s for s, _k in cfg.raw_succ.get(b, ()) if s not in way and s != eb)
    # with no row of the line before the loop, nothing of the line guards it: what leaves on
    # the way down from the top is other code's
    bypass = not inside and (bool(seen) or any(i in facts.exit_rows for i in way_in))
    # a peeled trip repeats the loop's rows (line and opcode); code hoisted out has no twin,
    # and a move is setup as often as it is work (an accumulator's zeroing). On the control
    # line only memory or float work counts, and only before a loop with no guard: nvcc peels
    # only a trip count it knows, so before a guarded loop a load there is the loop's bound.
    # A constant load there is a scalar hoisted out as often as a trip's table read
    twins = {(x, _op_of(lst.text(i))) for i in rows_of(body) for x in lines_of(i)}

    def peel_twin(i, x):
        text = lst.text(i)
        if x != ctrl:
            return not _is_move(text)
        return (not bypass and _is_work(text)
                and _op_of(text).split(".")[0] not in ("LDC", "LDCU", "ULDC"))
    peeled = [i for i in early if any((x, _op_of(lst.text(i))) in twins and peel_twin(i, x)
                                      for x in lines_of(i) if line <= x <= end)]
    if peeled:
        return kept(f"{len(peeled)} row{'s' if len(peeled) != 1 else ''} before the loop's "
                    f"header, from {lst.pc(min(peeled))}, repeat rows of its body (iterations "
                    "nvcc peeled, say)")
    if bypass and line == end:
        return kept("its guard and its body share one line, so the line table cannot show "
                    "whether a warp that skips the loop runs any of the body")
    note = (f"line {line} starts a loop: the mark is at its entry, before {lst.pc(entry)}, "
            f"the last row before the loop's header at {lst.pc(hdr)}, which each warp that "
            "enters the loop runs once on its way in (a clock read on the header would fire "
            "on every trip)")
    if early:
        note += (f"; {len(early)} row{'s' if len(early) != 1 else ''} of its "
                 f"{'lines' if ctrl_body else 'body'} {'run' if len(early) != 1 else 'runs'} "
                 f"before it, from {lst.pc(min(early))} (code nvcc hoisted out of the loop, or "
                 "part of a trip it peeled)")
    if bypass:
        note += ("; a warp that never enters the loop (one its guard sends past it with no "
                 "trip to run, or one that exits first) never reaches it, so it has no flag")
    return entry, note


# opcodes that join, branch or stop, and so do none of a loop's work
_NO_WORK = frozenset(("NOP", "BSSY", "BSYNC", "WARPSYNC", "BRA", "BRX", "JMP", "JMX",
                      "EXIT", "RET"))
# memory and math opcodes: a loop body's work, never its test, count or address setup
_WORK = frozenset(("LDG", "LDS", "LD", "LDL", "LDSM", "LDGSTS", "STG", "STS", "ST", "STL",
                   "STSM", "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "MUFU", "HMMA", "IMMA",
                   "DMMA", "BMMA", "QMMA", "OMMA"))


def _is_move(text: Optional[str]) -> bool:
    """A row that only copies or zeroes a register."""
    op = _op_of(text)
    return op.split(".")[0] in ("MOV", "UMOV", "MOV32I", "CS2R") or op.startswith("IMAD.MOV")


def _is_work(text: Optional[str]) -> bool:
    """A row that does a body's work: memory (a constant load from a bank other than the
    parameters' bank 0 too), or float, half or double math."""
    root = _op_of(text).split(".")[0]
    if root in ("LDC", "LDCU", "ULDC"):
        return "c[0x0]" not in (text or "")
    return root in _WORK or (root[:1] in "FHD" and not root.endswith("SETP")
                             and root != "DEPBAR")


def _op_of(text: Optional[str]) -> str:
    """A SASS row's opcode with its modifiers, its predicate left out."""
    parts = (text or "").split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].rstrip(";") if parts else ""


def _reach(cfg, start: int, avoid: int) -> set:
    """The blocks a path from block ``start`` reaches without passing block ``avoid``."""
    seen, todo = {avoid}, [start]
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        todo.extend(s for s, _kind in cfg.raw_succ.get(b, ()))
    seen.discard(avoid)
    return seen


def _reach_back(cfg, target: int, avoid: int) -> set:
    """The blocks with a path to block ``target`` that does not pass block ``avoid``."""
    preds: Dict[int, List[int]] = {}
    for b, edges in cfg.raw_succ.items():
        for s, _kind in edges:
            preds.setdefault(s, []).append(b)
    seen, todo = {avoid, target}, list(preds.get(target, ()))
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        todo.extend(preds.get(b, ()))
    return seen - {avoid, target}


def _no_shared_rows(out: List[dict], which: Dict[int, int],
                    marks: list) -> List[dict]:
    """Two source marks never silently time one row (KTIME_FEEDBACK 2.2). The
    line table has no columns, so marks written back to back are one instant
    under several names and say so; any other mark on a taken row is not
    placed, naming the earlier mark."""
    by_row: Dict[int, List[dict]] = {}
    for ent in out:
        if ent["status"] == "placed":
            by_row.setdefault(ent["row"], []).append(ent)
    swap: Dict[int, dict] = {}
    for row, ents in by_row.items():
        ents.sort(key=lambda e: which[id(e)])
        ks = [which[id(e)] for e in ents]
        if len(set(ks)) < 2:
                continue                        # one mark's copies of one row
        chain = [ents[0]]
        for e in ents[1:]:
            k, prev = which[id(e)], which[id(chain[-1])]
            if k == prev:
                chain.append(e)
            elif k == prev + 1 and marks[k - 1].get("adjacent"):
                chain.append(e)
            else:
                first = chain[0]
                swap[id(e)] = {
                    **{x: v for x, v in e.items()
                       if x not in ("at", "row", "text", "note", "status")},
                    "status": "not_placed",
                    "why": (f"it shares row {e['at']} with mark "
                            f"'{first['name']}' (source line "
                            f"{(first.get('origin') or {}).get('next_line')}): "
                            "the line table has no columns, so two marks "
                            "there cannot be told apart. Put each marked "
                            "statement on its own line")}
        names = sorted({c["name"] for c in chain})
        if len(names) > 1:
            for c in chain:
                others = [n for n in names if n != c["name"]]
                if others:
                    note = "also here: " + ", ".join(f"'{n}'" for n in others)
                    c["note"] = "; ".join(filter(None, (c.get("note"), note)))
    return [swap.get(id(e), e) for e in out]


def _block_entries(lst: Listing, pj: Optional[dict]) -> List[dict]:
    info = lst.art.get("inline_sass")
    by_label = (info or {}).get("marks") if isinstance(info, dict) else None
    if not isinstance(by_label, dict) or not by_label:
        return []
    from ..inline_sass.conditionals import within
    from . import ktime_blocks as kb
    dirs: Dict[int, List[dict]] = {}
    label_of: Dict[int, str] = {}
    for label, lst_ in by_label.items():
        for d in lst_ or []:
            if isinstance(d, dict) and isinstance(d.get("block"), int):
                dirs.setdefault(d["block"], []).append(d)
                label_of[d["block"]] = label
    ctx, why = kb.block_runs(lst.art, lst.insns, lst.function)
    # e2e B3: on the marker twin or an edit of it, nothing inside a block is placed
    twin = kb.twin_why(pj, lst.patch_id)
    declared = None if twin else kb.declared_blocks(pj, lst.patch_id,
                                                    lst.function)
    own = None if twin else kb.declared_rows(pj, lst.patch_id, lst.function)
    dropped = {} if twin else kb.dropped_lines(pj, lst.patch_id, lst.function)
    out: List[dict] = []
    held: set = set()                        # the names of the marks some copy of a block holds
    gone: List[dict] = []                    # the marks the preprocessor dropped from every copy, listed last
    flat = {} if ctx is None else {k: (base, a, b) for k, base, a, b in ctx["flat"]}
    lines = {k: (a, b) for k, (_base, a, b) in flat.items()}
    pos = {r.idx: j for j, r in enumerate(lst.rows)}
    # this kernel's source span per file: a block outside it is another kernel's
    span_of: Dict[str, Tuple[int, int]] = {}
    for r in lst.rows:
        o = lst.orig(r)
        if o is not None:
            lo, hi = span_of.get(o[0], (o[1], o[1]))
            span_of[o[0]] = (min(lo, o[1]), max(hi, o[1]))
    for k in sorted(dirs):
        ds = sorted(dirs[k], key=lambda d: d["line"])
        base_id = f"b{k}"
        bound = None if declared is None else declared.get(k, 0)
        found, left = ([], []) if ctx is None else kb.own_runs(ctx, k, bound, own)
        if not found:
            if declared is not None and k not in declared:
                continue
            if declared is None and k in flat:
                base, a, b = flat[k]
                lo, hi = span_of.get(base, (None, None))
                if lo is None or not (lo <= a <= hi or lo <= b <= hi):
                    continue
        bwhy = why if ctx is None else twin or kb.instances_why(
            found, bound, lines.get(k), ctx["edge_rows"].get(k))
        # runs at the block's lines that own_runs left out (the marker twin's compiled code
        # outside the patched region, as a rule): named, never timed as the block
        many = len(left) != 1
        left_note = None if not left else (
            f"{len(left)} other row{'s' if many else ''} "
            f"({', '.join(lst.pc(pos[i]) for i in left[:4] if i in pos)}"
            f"{', …' if len(left) > 4 else ''}) carr{'y' if many else 'ies'} block {k}'s "
            f"lines outside the rows the patch bound for it, so {'they are' if many else 'it is'} "
            "left out")
        # a block's copies may hold different rows, and two branches the same names, so each copy's marks pair alone
        copies = dropped.get(k) or [[]]
        kept: Dict[tuple, list] = {}             # each mark and bracket, and the copies that hold it
        for n_i, spans in enumerate(copies):
            for item in _directive_items([d for d in ds if not within(spans, d["line"])]):
                kind, d, e = item
                kept.setdefault((kind != "mark", d["line"], e["line"] if e else 0), [item, set()])[1].add(n_i)
        # ids by the directive's place in its block: short (the engine takes 64
        # characters) and stable while the block is
        ordinal = {id(d): j for j, d in enumerate(ds, 1)}
        gone += [{"id": f"{base_id}.{ordinal[id(d)]}", "name": d["name"], "kind": "mark" if d["kind"] == "mark" else "bracket",
                  "source": "block", "origin": {"file": label_of.get(k), "line": d["line"], "block": k}, "status": "not_placed",
                  "why": f"block {k}: the preprocessor dropped line {d['line']} in this kernel"}
                 for d in ds if d["kind"] != "end" and all(within(s, d["line"]) for s in copies)]
        for (kind, d, e), held_by in [kept[key] for key in sorted(kept)]:
            held.add(d["name"])
            origin = {"file": label_of.get(k), "line": d["line"], "block": k}
            ent0 = {"id": f"{base_id}.{ordinal[id(d)]}", "name": d["name"],
                    "kind": kind, "source": "block", "origin": origin}
            if bwhy is not None:
                out.append({**ent0, "status": "not_placed",
                            "why": f"block {k}: {bwhy}"})
                continue
            for n_i, (f, l) in enumerate(found):
                if k in dropped and n_i not in held_by:
                    continue
                run = [pos[x] for x in range(f, l + 1) if x in pos]
                oln = [lst.orig(lst.rows[j]) for j in run]
                sfx = f" · {n_i + 1}/{len(found)}" if len(found) > 1 else ""
                ent = {**ent0, "name": _fit_name(d["name"], sfx)}
                if len(found) > 1:
                    ent["id"] = f"{ent0['id']}.{n_i + 1}"
                    ent["instance"] = [n_i + 1, len(found)]
                if left_note:
                    ent["note"] = left_note
                if kind == "mark":
                    at = next((j for j, o in zip(run, oln)
                               if o is not None and o[1] > d["line"]), None)
                    if at is None:
                        nxt = run[-1] + 1 if run else None
                        at = nxt if nxt is not None and nxt < len(lst.rows) else None
                    if at is None:
                        out.append({**ent, "status": "not_placed",
                                    "why": "no row follows it in the timed build"})
                        continue
                    out.append({**ent, "status": "placed", "at": lst.pc(at),
                                "row": at, "text": lst.text(at)})
                    continue
                first = next((j for j, o in zip(run, oln)
                              if o is not None and o[1] > d["line"]), None)
                last = next((j for j, o in zip(reversed(run), reversed(oln))
                             if o is not None and o[1] < e["line"]), None)
                if first is None or last is None or first > last:
                    out.append({**ent, "status": "not_placed",
                                "why": (f"no row lies between .begin (line "
                                        f"{d['line']}) and .end (line "
                                        f"{e['line']}) in the timed build")})
                    continue
                ent["origin"] = dict(origin, end_line=e["line"])
                out.append({**ent, "status": "placed", "first": lst.pc(first),
                            "last": lst.pc(last), "rows": [first, last],
                            "text": lst.text(first)})
    return out + [e for e in gone if e["name"] not in held]


def _directive_items(ds: List[dict]) -> List[Tuple[str, dict, Optional[dict]]]:
    """The marks of ``ds``, then its brackets, as ``(kind, directive, .end)``."""
    return [("mark", d, None) for d in ds if d["kind"] == "mark"] + [("bracket", b, e) for b, e in _pair_directives(ds)]


def _pair_directives(ds: List[dict]) -> List[Tuple[dict, dict]]:
    """``(.begin, .end)`` pairs, innermost first (the rewriter refused non-nesting)."""
    stack, out = [], []
    for d in ds:
        if d["kind"] == "begin":
            stack.append(d)
        elif d["kind"] == "end" and stack and stack[-1]["name"] == d["name"]:
            out.append((stack.pop(), d))
    return sorted(out, key=lambda p: p[0]["line"])


def _closed_rows(lst: Listing, facts) -> Tuple[frozenset, frozenset]:
    """``(blocked, backs)``: rows the planner gives no point (an mbarrier spin
    body, a CALL and its return row, a RET) and the spin back edges, exactly as
    ``plan.discover_points`` builds them."""
    cached = getattr(lst, "_closed", None)
    if cached is not None:
        return cached
    from ..ktime import plan as _plan
    sites = _plan.mbar_spans(facts)
    blocked = {r for site in sites for r in site.blocked}
    try:
        # as discover_points calls it: function_facts already asked the
        # return-address proof
        sys_rows = dict(getattr(facts, "syscalls", None) or {})
        calls = _plan.call_bakes(facts.function, facts.texts, facts.roots,
                                   facts.addrs, facts.metas, syscalls=sys_rows,
                                   labels=getattr(facts, "labels", None),
                                   lines=getattr(facts, "lines", None),
                                   prove=False)
    except Exception:           # a refused CALL shape: the capture says so
        calls, sys_rows = (), {}
    blocked |= {i for c in calls for i in (c, c + 1)}
    blocked |= set(sys_rows)    # a system routine's CALL row (printf, assert)
    blocked |= {i for i, r in enumerate(facts.roots) if r == "RET"}
    lst._closed = (frozenset(blocked), frozenset(s.back for s in sites))
    return lst._closed


def at_why(lst: Listing, row: int) -> Optional[str]:
    """Why a mark on ``row`` cannot be timed (D2.2.6), or None. Display only."""
    facts = lst.facts()
    if facts is None:
        return None
    if row not in facts.reachable_rows:
        return "its row is unreachable from the kernel's first row"
    blocked, _backs = _closed_rows(lst, facts)
    if row in blocked:
        return ("its row is inside an mbarrier spin loop or at a CALL: no "
                "clock read can sit before it")
    return None


def span_why(lst: Listing, first: int, last: int) -> Optional[str]:
    """Why ``[first, last]`` cannot be one span, or None: the planner's SASS
    block checks (D2.3, ``plan._sass_block_points``) in order. Display only."""
    facts = lst.facts()
    if facts is None:
        return None
    from ..ktime import plan as _plan
    roots = facts.roots
    if first == 0:
        return ("it starts on the kernel's first row, where the entry stamp "
                "sits: start it one row later")
    blocked, backs = _closed_rows(lst, facts)
    inner = [r for r in range(first, last + 1)
             if roots[r] in _plan.SPAN_LEAVING_ROOTS]
    if first not in facts.reachable_rows:
        return "its first row is unreachable from the kernel's first row"
    if inner:
        return (f"row {inner[0]} ({roots[inner[0]]}) leaves the span: a "
                "bracket runs from its first row and falls through its last")
    if first in blocked:
        return ("its first row is inside an mbarrier spin loop or at a "
                "CALL: no clock read can sit before it")
    if last in blocked and last not in backs:
        return ("its last row is inside an mbarrier spin loop: the exit "
                "stamp would sit inside the loop")
    if roots[last] in ("BRA", "JMP") \
            and not _plan.branch_pred_or_guard(facts.texts[last]):
        return ("its last row is an unconditional branch: nothing falls "
                "through it, so no exit stamp can fire")
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    return _plan.span_edge_why(cfg, first, last, roots)


def _fit_name(base: str, suffix: str) -> str:
    """``base + suffix`` within the engine's name limit; the suffix always survives."""
    from ..ktime.model import MARK_NAME_MAX
    if len(base) + len(suffix) <= MARK_NAME_MAX:
        return base + suffix
    return base[:max(1, MARK_NAME_MAX - len(suffix) - 1)].rstrip() + "…" + suffix


def _dedupe_names(entries: List[dict]) -> None:
    """Names are unique per function (the engine keys by name): a later clash
    is suffixed ``(2)``, ``(3)``… and says so."""
    seen: Dict[str, int] = {}
    for e in entries:
        n = e["name"]
        if n not in seen:
            seen[n] = 1
            continue
        k = seen[n] + 1
        while _fit_name(n, f" ({k})") in seen:
            k += 1
        seen[n] = k
        e["name"] = _fit_name(n, f" ({k})")
        seen[e["name"]] = 1
        note = f"renamed: another mark of this kernel is named {n!r}"
        e["note"] = f"{e['note']}; {note}" if e.get("note") else note


def resolve(lst: Listing, store_marks: List[dict], pj: Optional[dict]
            ) -> List[dict]:
    """Every mark of the function resolved on ``lst``: pane marks in store
    order, then the source's; names made unique. Placed ones carry
    ``span_why``/``at_why`` when the rule already fails here."""
    entries = [_pane_entry(m, lst) for m in store_marks]
    entries += _cuda_entries(lst)
    entries += _block_entries(lst, pj)
    _dedupe_names(entries)
    for e in entries:
        if e.get("status") not in TIMED:
            continue
        try:
            if e["kind"] == "bracket":
                w, key = span_why(lst, e["rows"][0], e["rows"][1]), "span_why"
            else:
                w, key = at_why(lst, e["row"]), "at_why"
        except Exception:
            w = None
        if w:
            e[key] = w
    return entries


def _attach_coverage(cfg: _OpConfig, name: str, function: str, lst: Listing,
                     entries: List[dict]) -> None:
    """A timed mark that some warps never reached says so, from the newest stored capture of
    these exact bytes that timed a mark of that name on that row (its run row's mark_reach; no
    document is read), so a later capture that timed only waits hides nothing. "placed" is
    where the mark sits; case study 03-02's phase2 sat on a row that 58 of 464 warps bypassed.
    When that capture may have lost or left unread a stamp (``lossy``), the mark gets no
    coverage, because a missing stamp there need not be a skipped row."""
    from .ktime_get_ops import ktime_rows
    try:
        rows = ktime_rows(cfg, name, function, lst.patch_id)
    except Exception:          # the catalog is advisory here: the listing stands without it
        return
    # newest first, as ktime_rows returns them
    timed = []
    for r in rows:
        reach = r.get("mark_reach")
        if r.get("cubin_sha256") != lst.cubin_sha256 or not isinstance(reach, dict):
            continue
        timed.append((r, reach, {(m.get("name"), m.get("row")): m
                                 for m in reach.get("marks") or [] if isinstance(m, dict)}))
    for e in entries:
        if e.get("kind") != "mark" or e.get("status") not in TIMED:
            continue
        key = (e.get("name"), e.get("row"))
        hit = next(((r, reach, by[key]) for r, reach, by in timed if key in by), None)
        if hit is None or hit[1].get("lossy") is not False:
            continue
        row, m = hit[0], hit[2]
        n, held = m.get("fired"), m.get("warps")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (n, held)) \
                or not 0 <= n < held:
            continue
        e["coverage"] = {"fired": n, "warps": held, "run_id": row.get("id"),
                         "note": f"{n} of {held} warps reached it in capture {row.get('id')}; "
                                 "the others never ran its row"}


def _payload(name: str, function: str, lst: Listing, entries: List[dict],
             **extra) -> dict:
    n = collections.Counter(e.get("status") for e in entries)
    return {"ok": True, "stage": "ktime-marks", "schema": SCHEMA,
            "name": name, "function": function, "patch_id": lst.patch_id,
            "listing": lst.identity(),
            "marks": entries,
            "counts": {"total": len(entries),
                       "timed": sum(n[s] for s in TIMED),
                       **{s: n[s] for s in STATUSES if n[s]}},
            **extra}


def _pid_of(body: dict):
    raw = body.get("patch_id")
    if raw is None:
        return 0, None
    if isinstance(raw, str) and raw.strip().isdigit():
        raw = int(raw.strip())                  # the GET query spelling
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None, refuse(400, "request", "bad_request",
                            "'patch_id' must be a recorded patch id (int), "
                            "or 0/absent for the base cubin")
    return raw, None


def _fn_marks(doc: dict, function: str) -> List[dict]:
    fm = doc["functions"].get(function)
    if fm is None:
        fm = doc["functions"][function] = []
    if not isinstance(fm, list):
        raise ValueError(f"{STORE_FILE}: functions[{function!r}] is not a list")
    return fm


def _free_name(taken, stem: str) -> str:
    k = 1
    while f"{stem} {k}" in taken:
        k += 1
    return f"{stem} {k}"


def _row_arg(lst: Listing, v, what: str):
    i = lst.row_of_pc(v) if isinstance(v, (str, int)) and not isinstance(v, bool) else None
    if i is None:
        return None, refuse(400, "request", "bad_request",
                            f"mark.{what} must be the pc of a row of "
                            f"{lst.function!r} in this listing (\"0x1a0\"); "
                            f"got {v!r}")
    return i, None


def _anchors(lst: Listing, kind: str, mark: dict):
    """``{"at": fp}`` or ``{"first", "last"}``, swapping reversed ends."""
    if kind == "mark":
        if "first" in mark or "last" in mark:
            return None, refuse(400, "request", "bad_request",
                                "a mark takes 'at'; a bracket takes 'first' "
                                "and 'last'")
        i, err = _row_arg(lst, mark.get("at"), "at")
        return (None, err) if err else ({"at": fingerprint(lst, i)}, None)
    if "at" in mark:
        return None, refuse(400, "request", "bad_request",
                            "a bracket takes 'first' and 'last', not 'at'")
    f, err = _row_arg(lst, mark.get("first"), "first")
    if err:
        return None, err
    l, err = _row_arg(lst, mark.get("last"), "last")
    if err:
        return None, err
    if l < f:
        f, l = l, f
    return {"first": fingerprint(lst, f), "last": fingerprint(lst, l)}, None


def _stale(lst: Listing, name: str, pid: int, op: str, want_cubin: Optional[str],
           want_sass: Optional[str]) -> Optional[Tuple[int, dict]]:
    """Refusal when the caller's rows are another build: their pcs may name
    other instructions here, so nothing is listed or written."""
    where = f"patch {pid}" if pid else "the original"
    then = ("read that listing again" if op == "list" else
            "read that listing again and pick the row there; nothing was changed")
    if want_cubin is not None and want_cubin != lst.cubin_sha256:
        return refuse(409, "ktime-marks", "stale_listing",
                      f"your rows are cubin {want_cubin[:12]}, but {where} of "
                      f"{name!r} is cubin {lst.cubin_sha256[:12]} now (a "
                      f"rebuild): {then}", listing=lst.identity())
    now = lst.sass_sha256()
    if want_sass is not None and want_sass != now:
        return refuse(409, "ktime-marks", "stale_listing",
                      f"your rows are SASS {want_sass[:12]}, but {where} of "
                      f"{name!r} is "
                      + (f"SASS {now[:12]}" if now else
                         "a listing without instruction encodings")
                      + f" now (a rebuild): {then}", listing=lst.identity())
    return None


def _op_ktime_marks(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Timeline marks and brackets of one kernel (docs/KTIME_PLAN.md D2.4): list every mark from the source, the __sass__ blocks and the SASS pane, resolved on one listing; add, rename, remove, move or confirm a SASS-pane mark."""
    t0 = time.monotonic()
    err = _unknown_keys(body, _KEYS, "ktime_marks")
    if err is not None:
        return err
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return refuse(400, "request", "bad_request",
                      "missing 'function' (the kernel symbol the marks belong to)")
    op = body.get("op", "list")
    if op not in OPS:
        return refuse(400, "request", "bad_request",
                      f"'op' must be one of {', '.join(OPS)}; got {op!r}")
    pid, perr = _pid_of(body)
    if perr is not None:
        return perr
    want = body.get("cubin_sha256")
    if want is not None and not (isinstance(want, str) and _SHA_RE.fullmatch(want)):
        return refuse(400, "request", "bad_request",
                      "'cubin_sha256' is the cubin hash of the listing the rows "
                      "came from (64 hex, a list's listing.cubin_sha256), or absent")
    want_sass = body.get("sass_sha256")
    if want_sass is not None and not (isinstance(want_sass, str)
                                      and _SHA_RE.fullmatch(want_sass)):
        return refuse(400, "request", "bad_request",
                      "'sass_sha256' is the digest of the [addr, encoding] pairs "
                      "of the rows you read (64 hex, a list's "
                      "listing.sass_sha256), or absent")
    prewarm = body.get("prewarm")
    if prewarm is None:
        prewarm = False
    elif prewarm in ("true", "1"):  # the GET's query spelling
        prewarm = True
    elif prewarm in ("false", "0"):
        prewarm = False
    if not isinstance(prewarm, bool):
        return refuse(400, "request", "bad_request", "'prewarm' is true or false")
    if prewarm and op != "list":
        return refuse(400, "request", "bad_request", "'prewarm' is for a list")
    mark = body.get("mark")
    if op == "list":
        if mark is not None:
            return refuse(400, "request", "bad_request",
                          "'mark' is for add/rename/remove/move/confirm; "
                          "a list takes none")
    else:
        if not isinstance(mark, dict):
            return refuse(400, "request", "bad_request",
                          f"op {op!r} needs 'mark': an object with "
                          + ", ".join(sorted(_MARK_KEYS[op])))
        bad = sorted(set(mark) - _MARK_KEYS[op])
        if bad:
            return refuse(400, "request", "unknown_key",
                          f"mark has key(s) {bad} op {op!r} does not read; "
                          "it takes " + ", ".join(sorted(_MARK_KEYS[op])))
    # while a phased verify is outstanding, the persisted cubin is the previous build's
    from . import phased
    gate = phased.gate_refusal(cfg.workdir, "patch_history", {"name": name})
    if gate is not None:
        return gate
    from .patches import _history_load_refusal, _load_patches
    pj = _load_patches(cfg.workdir, name)
    lr = _history_load_refusal(pj, name)
    if lr is not None:
        return lr
    # a build cut off after its cubin swap left a cubin its artifact does not
    # describe: nothing is listed or marked until a build finishes
    from .run import unfinished_build_refusal
    unfinished = unfinished_build_refusal(cfg, name, pid or 0)
    if unfinished is not None:
        return unfinished
    if body.get("patch_id") is None:
        # the capture's default: an inline-SASS build's base is its marker twin,
        # so an unsaid patch is the active apply. Only the twin's own refusal
        # falls back to p0.
        from .run import resolve_marker_twin_pid
        pid, _twin = resolve_marker_twin_pid(cfg, name, pj, {}, 0)
        if _twin is not None:
            if (_twin[1] or {}).get("code") != "marker_twin_not_runnable":
                return _twin
            pid = 0
    lst, lerr = listing_for(cfg, name, function, pid, pj)
    if lerr is not None:
        return lerr
    # the store is keyed by the cubin symbol, so plain and mangled names agree
    function = lst.function
    stale = _stale(lst, name, pid, op, want, want_sass)
    if stale is not None:
        return stale
    try:
        if op == "list":
            doc = load_store(cfg.workdir, name)
            fm = doc["functions"].get(function) or []
            entries = resolve(lst, fm, pj)
            _attach_coverage(cfg, name, function, lst, entries)
            if prewarm:
                _prewarm(lst)
            return 200, _payload(name, function, lst, entries,
                                 elapsed_ms=_ms(t0))
        return _write_op(cfg, name, function, lst, pj, op, mark, t0)
    except ValueError as e:
        return refuse(409, "ktime-marks", "store_unreadable",
                      f"{e} — refusing to overwrite it; repair or remove "
                      f"{store_path(cfg.workdir, name)}")


def _prewarm(lst) -> None:
    """Start the workflow worker a quick capture of ``lst``'s kernel builds on, in a detached
    process (ktime/driver/workflow.py:prewarm_workers spawns only missing workers). The build
    runs in a lane worker this serve starts, which inherits its cwd, so both use one root."""
    if not PREWARM_ALLOWED:
        return
    try:
        from .ktime_ops import engine_arch
        from .run import cubin_arch
        arch = engine_arch(cubin_arch(lst.cubin_path))
        if arch is None:
            return
        key = (arch, os.getcwd())
        now = time.monotonic()
        with _PREWARM_LOCK:
            last = _PREWARMED.get(key)
            if last is not None and now - last < _PREWARM_EVERY_S:
                return
            _PREWARMED[key] = now
        from ..ktime.driver import workflow
        workflow.prewarm_workers(arch, key[1], 1, detached=True)
    except Exception:  # noqa: BLE001 - a head start only: the capture starts its own worker
        pass


def _write_op(cfg, name, function, lst, pj, op, mark, t0):
    _dir, derr = _artifact_dir(cfg.workdir, name)
    if derr is not None:
        return refuse(409, "ktime-marks", "no_artifact_dir", derr)
    notes: List[str] = []
    result: Dict[str, Any] = {}
    status_code = 200
    with locked_store(cfg, name) as (doc, ctl):
        fm = _fn_marks(doc, function)
        taken = {m.get("name") for m in fm}
        # the source's names count too: one name, one mark
        src_names = {base_name(e["name"]) for e in
                     _cuda_entries(lst) + _block_entries(lst, pj)}
        by_id = {m.get("id"): m for m in fm}
        if op == "add":
            kind = mark.get("kind", "mark")
            if kind not in ("mark", "bracket"):
                ctl["write"] = False
                return refuse(400, "request", "bad_request",
                              "mark.kind must be 'mark' or 'bracket'")
            if len(fm) >= MAX_MARKS:
                ctl["write"] = False
                return refuse(409, "ktime-marks", "too_many_marks",
                              f"{function!r} already holds {len(fm)} SASS "
                              f"marks; the capture times at most {MAX_MARKS}")
            anchors, err = _anchors(lst, kind, mark)
            if err is not None:
                ctl["write"] = False
                return err
            nm = mark.get("name")
            if nm is None:
                nm = _free_name(taken | src_names, kind)
            nm, err = _checked_name(nm)
            if err is not None:
                ctl["write"] = False
                return err
            if nm in taken or nm in src_names:
                k = 2
                while f"{nm} ({k})" in taken or f"{nm} ({k})" in src_names:
                    k += 1
                notes.append(f"another mark of {function!r} is named {nm!r}: "
                             f"this one is {nm} ({k})")
                nm = f"{nm} ({k})"
            mid = f"m{doc['next_id']}"
            doc["next_id"] += 1
            now = utc_stamp()
            fm.append({"id": mid, "name": nm, "kind": kind, **anchors,
                       "created_at": now, "updated_at": now})
            result["id"] = mid
        else:
            m = by_id.get(mark.get("id"))
            if m is None:
                ctl["write"] = False
                ro = mark.get("id")
                if isinstance(ro, str) and ro[:1] in ("c", "b"):
                    return refuse(409, "ktime-marks", "read_only_mark",
                                  f"mark {ro!r} comes from the source "
                                  "(__mark__ or a .mark/.begin/.end row): "
                                  "edit the source to change it")
                return refuse(404, "request", "unknown_mark",
                              f"no SASS mark {ro!r} in {function!r} "
                              f"(ids: {sorted(by_id)})")
            if op == "rename":
                nm, err = _checked_name(mark.get("name"))
                if err is not None:
                    ctl["write"] = False
                    return err
                others = (taken - {m["name"]}) | src_names
                if nm in others:
                    ctl["write"] = False
                    return refuse(409, "ktime-marks", "name_taken",
                                  f"{function!r} already has a mark named "
                                  f"{nm!r}; pick another name")
                m["name"] = nm
            elif op == "remove":
                fm.remove(m)
            elif op == "move":
                anchors, err = _anchors(lst, m["kind"], mark)
                if err is not None:
                    ctl["write"] = False
                    return err
                for k in ("at", "first", "last"):
                    m.pop(k, None)
                m.update(anchors)
            elif op == "confirm":
                # fingerprint where it stands, so it is placed from now on
                e = _pane_entry(m, lst)
                if e["status"] not in TIMED and not e.get("confirmable"):
                    ctl["write"] = False
                    return refuse(409, "ktime-marks", "not_resolved",
                                  f"mark {m['name']!r} does not resolve on this "
                                  f"listing ({e['status']}: {e.get('why')}); "
                                  "move it to a row instead")
                if m["kind"] == "mark":
                    m["at"] = fingerprint(lst, _sure_row(reanchor(m["at"], lst)))
                else:
                    f = _sure_row(reanchor(m["first"], lst))
                    l = _sure_row(reanchor(m["last"], lst))
                    m["first"], m["last"] = fingerprint(lst, f), fingerprint(lst, l)
            m["updated_at"] = utc_stamp()
            result["id"] = m["id"]
        if not fm:
            doc["functions"].pop(function, None)
        entries = resolve(lst, list(doc["functions"].get(function) or []), pj)
    return status_code, _payload(name, function, lst, entries, op=op,
                                 **result, **({"notes": notes} if notes else {}),
                                 elapsed_ms=_ms(t0))


def _checked_name(nm):
    from ..inline_sass.syntax import mark_name_why
    if not isinstance(nm, str):
        return None, refuse(400, "request", "bad_request",
                            "mark.name must be a string of 1-80 printable "
                            "characters")
    nm = nm.strip()
    why = mark_name_why(nm)
    if why is not None:
        return None, refuse(400, "request", "bad_request", f"mark.name: {why}")
    return nm, None


MARKS_ALL = True


def _clip(text: str, most: int = 1000) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= most else text[:most - 1].rstrip() + "…"


def engine_list(entries: List[dict], names: Optional[List[str]] = None
                ) -> List[dict]:
    """The engine's explicit spelling (D2.4, ``select.parse_marks``): placed
    ``{name, at}`` or ``{name, first, last}``, else ``{name, kind, why}``, plus
    echo fields. ``names`` narrows, an instance answering to its base name."""
    out = []
    for e in entries:
        if names is not None and e["name"] not in names \
                and base_name(e["name"]) not in names:
            continue
        d: Dict[str, Any] = {"name": e["name"], "kind": e["kind"]}
        if e.get("status") in TIMED:
            if e["kind"] == "mark":
                d["at"] = e["at"]
            else:
                d["first"], d["last"] = e["first"], e["last"]
            d["status"] = e["status"]
        else:
            d["why"] = _clip(f"{str(e.get('status') or 'not_placed').replace('_', ' ')}: "
                             f"{e.get('why') or 'no row'}")
        d["source"] = e["source"]
        d["id"] = str(e["id"])[:64]
        if e.get("note"):
            d["note"] = _clip(e["note"])
        o = e.get("origin") or {}
        if isinstance(o.get("file"), str) and 0 < len(o["file"]) <= 512 \
                and isinstance(o.get("line"), int) \
                and not isinstance(o.get("line"), bool) and o["line"] >= 1:
            d["origin"] = {"file": o["file"], "line": o["line"]}
        out.append(d)
    return out


def expand_request(cfg: _OpConfig, name: str, body: dict, cubin_path: str, *,
                   patches: Optional[dict] = None, pid: int = 0
                   ) -> Tuple[dict, Optional[str], Optional[List[dict]]]:
    """``(body, None, entries)`` with ``points.marks`` replaced by the explicit
    list resolved on the timed listing, or ``(body, why, None)``. Any other
    request comes back untouched (``entries`` None).

    ``{"except": [names]}`` is every mark but those (the pane's unchecked ⚑
    rows), resolved here so a mark placed after the pane read its list rides.
    Names, not ids: a source mark's id moves with the source. Either list holds
    at most MAX_MARKS names."""
    pts = body.get("points")
    if not isinstance(pts, dict) or "marks" not in pts:
        return body, None, None
    want = pts.get("marks")
    names: Optional[List[str]] = None
    excluded: Optional[List[str]] = None
    if want is MARKS_ALL:
        pass
    elif isinstance(want, list) and want and all(isinstance(x, str) for x in want):
        names = list(want)
    elif isinstance(want, dict) and set(want) == {"except"}:
        ex = want["except"]
        if not isinstance(ex, list) or not ex or not all(isinstance(x, str) and x for x in ex):
            return body, ("points.marks.except must be a non-empty list of mark "
                          "names (every mark but those is timed)"), None
        excluded = list(ex)
    elif isinstance(want, dict):
        return body, (f"points.marks takes true, a list of names, or "
                      f"{{\"except\": [names]}}; got the key(s) "
                      f"{sorted(map(str, want))}"), None
    else:
        return body, None, None
    listed = names if names is not None else excluded
    if listed is not None:
        from ..ktime.model import MARK_NAME_MAX
        what = "points.marks" if names is not None else "points.marks.except"
        if len(listed) > MAX_MARKS:
            return body, (f"{what} names {len(listed)} marks; a kernel holds at "
                          f"most {MAX_MARKS}, so name at most {MAX_MARKS}"), None
        long = next((x for x in listed if len(x) > MARK_NAME_MAX), None)
        if long is not None:
            return body, (f"{what}: {long[:40]!r}… is {len(long)} characters; a "
                          f"mark name is at most {MARK_NAME_MAX}"), None
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return body, "points.marks needs 'function' (the kernel symbol)", None
    lst, err = listing_for(cfg, name, function, pid, patches or {},
                           cubin_path=cubin_path)
    if err is not None:
        return body, "points.marks: " + str(err[1].get("error")), None
    function = lst.function
    try:
        fm = (load_store(cfg.workdir, name)["functions"].get(function) or [])
    except (OSError, ValueError) as e:
        return body, (f"points.marks: the SASS marks store cannot be read "
                      f"({e})"), None
    entries = resolve(lst, fm, patches)
    if names is not None:
        known = {e["name"] for e in entries} | {base_name(e["name"])
                                               for e in entries}
        missing = [n for n in names if n not in known]
        if missing:
            return body, (f"points.marks names {missing}, which {function!r} "
                          "does not have (its marks: "
                          + (", ".join(sorted({e['name'] for e in entries}))
                             or "none") + ")"), None
    if excluded is not None:
        drop = set(excluded)
        kept = [e for e in entries if e["name"] not in drop
                and base_name(e["name"]) not in drop]
        if entries and not kept:
            return body, (f"points.marks: every mark of {function!r} is excluded "
                          f"({', '.join(sorted(drop))}): leave one out of "
                          "'except'"), None
        entries = kept
    explicit = engine_list(entries, names)
    if not explicit:
        return body, (f"points.marks: {function!r} has no mark: place one in "
                      "the SASS pane's ⚑ column, or write __mark__(\"name\"); "
                      "in the source"), None
    if len(explicit) > MAX_MARKS:
        return body, (f"points.marks: {len(explicit)} marks; the capture times "
                      f"at most {MAX_MARKS}: name the ones to time"), None
    return dict(body, points=dict(pts, marks=explicit)), None, entries

@items.on_forget_scope
def _forget_scope(root=None):
    global _CACHE_EPOCH
    with _FACTS_LOCK, _LISTINGS_LOCK, _GI_REFUSED_LOCK:
        _CACHE_EPOCH += 1
        for memo in (_FACTS_CACHE, _LISTINGS, _GI_REFUSED):
            memo.clear()
