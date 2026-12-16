"""Stage telemetry: the one place a wall-clock stage span is recorded."""
# The collector is module-level: only the returned ``(code, payload)`` crosses the worker
# boundary, so call sites need no plumbing (``with stages.span("nvcc"):``). The warm worker must
# reset it before each job or run N inherits run N-1's spans.
#
# Spans overlap (parallel compiles), so ``rollup[name].ms`` is the union of a stage's intervals
# and ``sum_ms`` (only when different) the plain sum; ``sum_ms / ms`` is achieved parallelism.
# ``bar`` holds depth-0 spans of the op's own thread, which tile, so ``other_ms`` is honest.
# Never put these numbers in a content-hashed object: wall clock in a hash destroys dedup.
# Times are integer ms from ``time.monotonic()``; :func:`remote` converts the boundary's seconds
# and tags ``src="remote"``. Everything is advisory and swallows its own exceptions.
#
# The serve parent adds ``timings.host`` (serve/__init__.py ``_attach_host_timings``): the
# handler's own wall split into accept, admit, queue, history, dispatch, exptree, ledger and
# other ms, with ``host.bar`` tiles where the worker's bar nests; ``payload.server_ms`` = worker
# total + host total, while ``payload.elapsed_ms`` stays what the op claims.

from __future__ import annotations

import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from rsi_core import forksafe, io as _rio

SCHEMA = "kernelscope/stage-timings@1"

# Past this many spans the flat list stops growing (rollup and bar are O(stages)). Spans are
# recorded as they close, so the outermost ones come last: depth-0 spans and the critical path's
# marks still land past the cap, up to twice it, or a big build would lose its bar and path.
_MAX_SPANS = 512
# a library step's intervals a name (add_lib): an op may run tens of thousands of nvdisasm calls
_LIB_INTERVALS_MAX = 4096
_PATH_MARKS = frozenset({"split_compile"})

# Minimum seconds between partial-timing checkpoints, read only when a worker was killed.
_FLUSH_EVERY_S = 0.25

# Shared stage names let the ledger compare builds; unknown names are recorded verbatim.
PARSE = "parse"
SPLIT = "split"
VERIFY = "verify"
INSTRUMENT = "instrument"
NVCC = "nvcc"
NVRTC = "nvrtc"
DISASM = "disasm"
ATTRIBUTE = "attribute"
ITEM = "item"
MCP = "mcp"
QUEUE = "queue"
GPU = "gpu"
DECODE = "decode"
ASSEMBLE = "assemble"
PERSIST = "persist"


class _Span:
    __slots__ = ("name", "t0", "t1", "depth", "parent", "thread", "src",
                 "rollup", "gen")

    def __init__(self, name: str, t0: float, depth: int,
                 parent: Optional[str], thread: int, src: str,
                 rollup: bool = True, gen: int = 0):
        self.name = name
        self.t0 = t0
        self.t1 = t0
        self.depth = depth
        self.parent = parent
        self.thread = thread
        self.src = src
        self.rollup = rollup
        # the collector generation the span started in: a span closing after reset() is
        # dropped, so a tail thread's spans never land in the next op
        self.gen = gen


class _Collector:

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        # the progress sink outlives reset(): installed once per worker
        self._sink = None
        self._gen = 0
        self.reset(None)

    def reset(self, op: Optional[str], flush_path: Optional[str] = None) -> None:
        with self._lock:
            self._gen += 1
            self._op = op
            # set_tag's op tag: the parent drops side signals a helper sends after its op ended
            self._tag = None
            self._t0 = time.monotonic()
            self._spans: List[_Span] = []
            self._intervals: Dict[str, List[tuple]] = {}
            self._srcs: Dict[str, str] = {}
            self._counters: Dict[str, Any] = {}
            # add_lib's steps past the cap, per name: [count, ms]
            self._lib_dropped: Dict[str, list] = {}
            self._truncated = False
            self._flush_path = flush_path
            self._flushed_at = 0.0
            self._main = threading.get_ident()
            self._phase: Optional[dict] = None
            self._phases: List[dict] = []
            # prefixed()'s open blocks, (token, words) in the order opened
            self._prefixes: List[tuple] = []
        # only the op thread's stack can be dirty across ops
        self._local.stack = []

    @property
    def enabled(self) -> bool:
        if getattr(self._local, "detached", False):
            return False                   # a tail thread: records nothing
        return self._op is not None and os.environ.get(
            "KERNELSCOPE_STAGES", "1") != "0"

    @contextmanager
    def detached(self):
        """Run this thread's block outside every op's timings (a tail thread that outlives its op)."""
        prev = getattr(self._local, "detached", False)
        self._local.detached = True
        try:
            yield
        finally:
            self._local.detached = prev

    def detached_here(self) -> bool:
        return bool(getattr(self._local, "detached", False))

    def _stack(self) -> list:
        st = getattr(self._local, "stack", None)
        if st is None:
            st = self._local.stack = []
        return st

    @contextmanager
    def span(self, name: str, src: str = "host", rollup: bool = True):
        """Time a stage; reentrant, thread-safe, never raises."""
        # rollup=False keeps a fan-out parent bracketing same-name children out of the rollup,
        # where its own wall would inflate achieved parallelism by one unit.
        if not self.enabled:
            yield None
            return
        st = self._stack()
        sp = _Span(name, time.monotonic(), len(st),
                   st[-1].name if st else None, threading.get_ident(), src,
                   rollup, self._gen)
        st.append(sp)
        try:
            yield sp
        finally:
            sp.t1 = time.monotonic()
            try:
                st.pop()
            except IndexError:                 # pragma: no cover - defensive
                pass
            self._record(sp)

    def _record(self, sp: _Span) -> None:
        try:
            with self._lock:
                if sp.gen != self._gen:
                    return                     # another op's span: dropped
                if sp.rollup:                  # see span(rollup=...)
                    self._intervals.setdefault(sp.name, []).append(
                        (sp.t0, sp.t1))
                    self._srcs.setdefault(sp.name, sp.src)
                if len(self._spans) < _MAX_SPANS or (
                        (sp.depth == 0 or sp.name in _PATH_MARKS)
                        and len(self._spans) < 2 * _MAX_SPANS):
                    self._spans.append(sp)
                else:
                    self._truncated = True
                # Rate-limited: each checkpoint rewrites the whole timings JSON, and it is only
                # forensics for a killed op.
                now = time.monotonic()
                flush = (self._flush_path if sp.depth == 0
                         and now - self._flushed_at >= _FLUSH_EVERY_S else None)
                if flush:
                    self._flushed_at = now
            if flush:
                self._flush(flush)
        except Exception:                      # advisory — never break the op
            pass

    def span_since(self, name: str, t0: float, src: str = "host") -> None:
        """Record a depth-0 span that began at ``t0`` and ends now (it lands in ``bar``)."""
        # The caller owns the tiling: the region must not enclose a depth-0 span() of this
        # thread; emit it for the gap between spans.
        if not self.enabled:
            return
        try:
            sp = _Span(name, t0, 0, None, threading.get_ident(), src, True,
                       self._gen)
            sp.t1 = time.monotonic()
            self._record(sp)
        except Exception:                      # advisory — never break the op
            pass

    def add(self, name: str, ms: float, src: str = "host") -> None:
        """Record a stage measured elsewhere, at the current instant (no start time claimed)."""
        if not self.enabled or ms is None:
            return
        try:
            ms = float(ms)
            if not math.isfinite(ms):              # a NaN interval would void the whole rollup
                return
            now = time.monotonic()
            with self._lock:
                self._intervals.setdefault(name, []).append(
                    (now - max(ms, 0.0) / 1000.0, now))
                self._srcs.setdefault(name, src)
        except Exception:
            pass

    def add_lib(self, name: str, t0: float, t1: float, gen: Optional[int] = None) -> None:
        """A step marked below the serve (rsi_core.spans), into the rollup alone. It is dropped when
        it began in another op (``gen``) and clipped to this op's start. A name keeps at most
        _LIB_INTERVALS_MAX intervals; past that, its rollup row says how many steps and how many
        ms it left out (``dropped``, ``dropped_ms``)."""
        if not self.enabled:
            return
        try:
            if not (math.isfinite(t0) and math.isfinite(t1)):
                return
            with self._lock:
                if gen is not None and gen != self._gen:
                    return
                a, b = max(t0, self._t0), max(t1, self._t0)
                iv = self._intervals.setdefault(name, [])
                if len(iv) >= _LIB_INTERVALS_MAX:
                    left = self._lib_dropped.setdefault(name, [0, 0.0])
                    left[0] += 1
                    left[1] += (b - a) * 1000.0
                    return
                iv.append((a, b))
                self._srcs.setdefault(name, "host")
        except Exception:
            pass

    def note(self, **counters: Any) -> None:
        """Record a scalar alongside the timings (nvcc invocations, bytes)."""
        self.note_in(None, **counters)

    def note_in(self, gen: Optional[int], **counters: Any) -> None:
        """note(), but for the op of generation ``gen`` only (None: the current op), checked under the lock
        that records it, so a step that began in an earlier op counts nowhere."""
        if not self.enabled:
            return
        try:
            with self._lock:
                if gen is not None and gen != self._gen:
                    return
                for k, v in counters.items():
                    if isinstance(v, (int, float)) and k in self._counters \
                            and isinstance(self._counters[k], (int, float)):
                        self._counters[k] += v
                    else:
                        self._counters[k] = v
        except Exception:
            pass

    def generation(self) -> int:
        """The current op's generation, for tally(gen=) from work that may outlive the op."""
        return self._gen

    def tally(self, name: str, key: str, sub: str, n: int = 1, *, gen: Optional[int] = None,
              total: Optional[str] = None) -> None:
        """Count ``n`` under ``counters[name][key][sub]``: a breakdown that note() would spread over
        many keys, such as how each nvdisasm pass was answered. The stage ledger keeps 16 scalar
        counters a row and skips this one, so ``total`` names a scalar counter that adds up ``n``
        as well. ``gen``: the generation() the counted work began in; work that ends in a later op
        counts nowhere, as a span that closes there is dropped."""
        if not self.enabled:
            return
        try:
            with self._lock:
                if gen is not None and gen != self._gen:
                    return
                if total is not None:
                    have = self._counters.get(total, 0)
                    self._counters[total] = (have if isinstance(have, (int, float)) else 0) + n
                outer = self._counters.get(name)
                if not isinstance(outer, dict):
                    outer = self._counters[name] = {}
                inner = outer.setdefault(key, {})
                inner[sub] = inner.get(sub, 0) + n
        except Exception:
            pass

    def note_first(self, gen: Optional[int] = None, **values: Any) -> None:
        """Record scalars together, and only when none of them is recorded yet: the state of the
        op's first occurrence, such as its first GPU dispatch's container, which note() would add
        up. A later call never fills a key the first one left out, so a row never mixes two.
        ``gen``: as note_in's, for a thread that may outlive the op."""
        if not self.enabled:
            return
        try:
            with self._lock:
                if gen is not None and gen != self._gen:
                    return
                if not any(k in self._counters for k in values):
                    self._counters.update(values)
        except Exception:
            pass

    def set_sink(self, fn) -> None:
        self._sink = fn

    def set_tag(self, tag: Optional[str]) -> None:
        """Name the current op (the serve worker's ``op_nonce``) after :meth:`reset`."""
        self._tag = tag

    def current_tag(self) -> Optional[str]:
        """The current op's tag; a dispatch reads it at its start and signals with it."""
        return getattr(self, "_tag", None)

    def signal(self, kind: str, data: dict, tag: Optional[str] = None) -> None:
        """Send ``{"signal": kind, "data": data}`` to the sink outside the phase table (the parent
        keeps the latest per request, e.g. run_status's "batch"). Sent even with
        KERNELSCOPE_STAGES=0, never from a detached thread."""
        if getattr(self._local, "detached", False):
            return
        if tag is not None and tag != self.current_tag():
            return              # its op is over: a helper that outlived it
        sink = self._sink
        if sink is None:
            return
        try:
            ev = {"signal": str(kind), "data": dict(data)}
            if tag is not None:
                ev["tag"] = tag
            sink(ev)
        except Exception:                      # advisory — never break the op
            pass

    @contextmanager
    def prefixed(self, prefix: Optional[str]):
        """Prefix every progress sub-step in the block with ``"<prefix>: "`` (open blocks join in
        order), so a rerun phase says why: a ktime degrade round's rebuild read as the first build
       . Each block removes only its own entry and reset() drops all, so nothing leaks."""
        if not prefix:
            yield
            return
        token = object()
        with self._lock:
            self._prefixes.append((token, str(prefix)))
        try:
            yield
        finally:
            with self._lock:
                self._prefixes = [e for e in self._prefixes if e[0] is not token]

    def _with_prefix(self, sub: Optional[str]) -> Optional[str]:
        with self._lock:
            pre = ": ".join(w for _t, w in getattr(self, "_prefixes", ()))
        if not pre:
            return sub
        return pre if not sub else f"{pre}: {sub}"

    def progress(self, stage: str, sub: Optional[str] = None, **info: Any) -> None:
        """Say what the op is doing now, in the user's words (``sub`` names the part). Each call
        closes the previous phase, so closed phases tile the op's wall time; the event reaches the
        sink live, and a killed op's last event names where it died."""
        if not self.enabled:
            return
        try:
            sub = self._with_prefix(sub)
            now = time.monotonic()
            with self._lock:
                self._close_phase(now)
                self._phase = {"name": str(stage), "sub": sub, "t0": now,
                               "info": dict(info)}
                ev = {"stage": str(stage), "sub": sub,
                      "elapsed_ms": int((now - self._t0) * 1000),
                      "phases": self._phase_rows(now, open_too=False)}
                if info:
                    ev["info"] = dict(info)
                sink = self._sink
            if sink is not None:
                sink(ev)
        except Exception:                      # advisory — never break the op
            pass

    def progress_update(self, sub: Optional[str] = None, **info: Any) -> None:
        """Refresh the open phase's sub-step and info without closing it (a GPU batch polled
        every second); no-op without an open phase."""
        if not self.enabled:
            return
        try:
            sub = self._with_prefix(sub)
            now = time.monotonic()
            with self._lock:
                ph = self._phase
                if ph is None:
                    return
                ph["sub"] = sub
                if info:
                    ph["info"].update(info)
                ev = {"stage": ph["name"], "sub": sub,
                      "elapsed_ms": int((now - self._t0) * 1000),
                      "phases": self._phase_rows(now, open_too=False),
                      "update": True}
                if ph["info"]:
                    ev["info"] = dict(ph["info"])
                sink = self._sink
            if sink is not None:
                sink(ev)
        except Exception:                      # advisory — never break the op
            pass

    def phase_add(self, stage: str, ms: Any, sub: Optional[str] = None,
                  **info: Any) -> None:
        """Record a phase another clock measured; shown under its containing phase, not in totals."""
        if not self.enabled or not isinstance(ms, (int, float)):
            return
        try:
            with self._lock:
                self._phases.append({"name": str(stage), "sub": sub,
                                     "ms": int(max(float(ms), 0.0)),
                                     "remote": True,
                                     **({"info": dict(info)} if info else {})})
        except Exception:
            pass

    def phase_end(self) -> None:
        if not self.enabled:
            return
        try:
            with self._lock:
                self._close_phase(time.monotonic())
        except Exception:
            pass

    def current_phase(self) -> Optional[tuple]:
        """``(stage, sub)`` of the open phase, or None, so a nested step can reopen it after."""
        if not self.enabled:
            return None
        try:
            with self._lock:
                ph = self._phase
                return (ph["name"], ph["sub"]) if ph is not None else None
        except Exception:
            return None

    def _close_phase(self, now: float) -> None:
        ph = self._phase
        if ph is not None:
            row = {"name": ph["name"], "sub": ph["sub"],
                   "ms": int((now - ph["t0"]) * 1000)}
            if ph.get("info"):
                row["info"] = ph["info"]
            self._phases.append(row)
            self._phase = None

    def _phase_rows(self, now: float, open_too: bool = True) -> List[dict]:
        rows = [dict(r) for r in self._phases]
        ph = self._phase
        if open_too and ph is not None:
            rows.append({"name": ph["name"], "sub": ph["sub"],
                         "ms": int((now - ph["t0"]) * 1000), "open": True,
                         **({"info": ph["info"]} if ph.get("info") else {})})
        return rows

    @staticmethod
    def _union_ms(iv: List[tuple]) -> int:
        """Wall time covered by the intervals, overlap counted once."""
        if not iv:
            return 0
        total = 0.0
        cur_a, cur_b = None, None
        for a, b in sorted(iv):
            if cur_b is None or a > cur_b:
                if cur_b is not None:
                    total += cur_b - cur_a
                cur_a, cur_b = a, b
            elif b > cur_b:
                cur_b = b
        if cur_b is not None:
            total += cur_b - cur_a
        return int(total * 1000)

    def collect(self) -> Optional[dict]:
        if not self.enabled:
            return None
        try:
            with self._lock:
                if not self._intervals and not self._phases \
                        and self._phase is None:
                    return None
                t0, spans = self._t0, list(self._spans)
                intervals = {k: list(v) for k, v in self._intervals.items()}
                srcs = dict(self._srcs)
                dropped = {k: list(v) for k, v in self._lib_dropped.items()}
                # a tally's dicts are copied too: the op's threads may count on after collect()
                counters = {k: ({i: (dict(d) if isinstance(d, dict) else d)
                                     for i, d in v.items()} if isinstance(v, dict) else v)
                            for k, v in self._counters.items()}
                truncated, op, main = self._truncated, self._op, self._main
                now = time.monotonic()
                phases = self._phase_rows(now)
            total_ms = int((now - t0) * 1000)
            rollup: Dict[str, dict] = {}
            for name, iv in intervals.items():
                ms = self._union_ms(iv)
                sum_ms = int(sum(b - a for a, b in iv) * 1000)
                rec: Dict[str, Any] = {"ms": ms, "n": len(iv)}
                if sum_ms != ms:
                    rec["sum_ms"] = sum_ms
                if srcs.get(name) != "host":
                    rec["src"] = srcs.get(name)
                if name in dropped:                # past add_lib's cap: what it left out
                    rec["dropped"] = dropped[name][0]
                    rec["dropped_ms"] = int(dropped[name][1])
                rollup[name] = rec
            # the sources the op's code-identity checks compiled to judge their bytecode (rsi_core.identity):
            # a counter too, as the release's stage line prints a row's ms alone
            if "identity:compared" in rollup:
                counters.setdefault("identity_compared", rollup["identity:compared"]["n"])
            bar = [{"name": s.name, "at": int((s.t0 - t0) * 1000),
                    "ms": int((s.t1 - s.t0) * 1000)}
                   for s in spans if s.depth == 0 and s.thread == main]
            bar.sort(key=lambda d: d["at"])
            out: Dict[str, Any] = {
                "schema": SCHEMA, "op": op, "total_ms": total_ms,
                "rollup": rollup, "bar": bar,
                "other_ms": max(total_ms - sum(b["ms"] for b in bar), 0)}
            if len(spans) > len(bar):
                # depth is per thread, so ``off`` marks helper-thread spans: parallel children
                # that ``bar`` filters out
                out["spans"] = [
                    {"name": s.name, "at": int((s.t0 - t0) * 1000),
                     "ms": int((s.t1 - s.t0) * 1000), "depth": s.depth,
                     **({"parent": s.parent} if s.parent else {}),
                     **({"off": True} if s.thread != main else {}),
                     **({"src": s.src} if s.src != "host" else {})}
                    for s in spans]
            path = critical_path(op, out.get("spans") or bar, total_ms, counters)
            if path:
                out["path"] = path
            if counters:
                out["counters"] = counters
            if truncated:
                out["truncated"] = True
            if phases:
                out["phases"] = phases
            return out
        except Exception:
            return None

    def attach(self, payload: Any) -> Any:
        try:
            if isinstance(payload, dict) and "timings" not in payload:
                t = self.collect()
                if t:
                    payload["timings"] = t
        except Exception:
            pass
        return payload

    def _flush(self, path: str) -> None:
        """Write partial timings for a killed worker's caller (whole, unflushed: advisory)."""
        try:
            t = self.collect()
            if not t:
                return
            t["partial"] = True
            _rio.atomic_write_json(path, t, separators=(",", ":"), fsync=False, mkdir=True)
        except Exception:
            pass


_C = _Collector()
# library code reaches the collector's lock from any thread (rsi_core.spans), so a fork may copy it
# held: the child's only thread starts with a free one
forksafe.fresh(_C._lock)



@contextmanager
def _rollup_only(name: str, cpu: bool = False):
    """A step's time (a library's, or a stage's part), into the rollup alone: it never takes one
    of the op's _MAX_SPANS places nor a place on the bar, and a step that began in an earlier op
    counts nowhere. With ``cpu``, the process's CPU over the step, at most its wall, is the row
    ``<name>:cpu`` too (rsi_core.spans says why the process's): an interval that ends with the step
    and lies inside it, so it keeps the step's op and sums as its wall does; and the counter
    ``<name>_other_threads_cpu_ms`` (``:`` as ``_``), the CPU other threads spent beside it, with
    ``<name>_other_threads_ended`` when some ended before it did. Beside those, the step's own
    thread's CPU is ``<name>_own_cpu_ms``, and the threads behind the others' CPU are named:
    ``<name>_by_<thread>_cpu_ms`` for the two busiest that spent _NAMED_MIN_MS or more, and
    ``<name>_ended_<thread>``, how many of the threads that ended carried the commonest name among them; and
    ``<name>_busiest_at_<module>_<function>_<line>``, where the busiest single one of them spent the step: the
    commonest of its places that _sampled read, or where it was as the step ended when none was read, in its
    innermost frame of this repo's code (_own_place), its value the number of such steps in the op."""
    gen, t0 = _C.generation(), time.monotonic()
    cpu0 = time.process_time() if cpu else None
    others0 = _thread_cpu_s() if cpu and _C.enabled else None
    names0 = _thread_names(others0) if others0 is not None else {}
    me = threading.get_native_id()
    stop, places = _sampled(set(others0) - {me}) if others0 is not None else (None, {})
    try:
        yield
    finally:
        t1 = time.monotonic()
        if stop is not None:
            stop()
        _C.add_lib(name, t0, t1, gen)
        if cpu0 is not None:
            used = min(max(time.process_time() - cpu0, 0.0), t1 - t0)
            _C.add_lib(f"{name}:cpu", t1 - used, t1, gen)
            # The process's row cannot tell a step that computes from one beside a busy thread, so the
            # CPU that the threads already running when it began, other than its own, spent over it is a
            # counter too. A thread libclang starts for the parse is new, so it counts as the step's.
            # A thread that ended during the step is missed, so ``_other_threads_ended`` says how many did;
            # two overlapping steps each count the other.
            after = _thread_cpu_s() if others0 is not None else None
            if after is not None:
                step = name.replace(":", "_")
                spent = {t: after[t] - s for t, s in others0.items() if t != me and t in after}
                ended = [names0.get(t, "unnamed") for t in others0 if t != me and t not in after]
                counters = {step + "_other_threads_cpu_ms": int(max(sum(spent.values()), 0.0) * 1000)}
                if ended:
                    counters[step + "_other_threads_ended"] = len(ended)
                    commonest = max(set(ended), key=lambda n: (ended.count(n), n))   # a tie by name, never hash order
                    counters[f"{step}_ended_{commonest}"] = ended.count(commonest)
                if me in others0 and me in after:
                    counters[step + "_own_cpu_ms"] = int(max(after[me] - others0[me], 0.0) * 1000)
                # by name, so a thread name two threads share sums them
                by_name: Dict[str, float] = {}
                for t, s in spent.items():
                    by_name[names0.get(t, "unnamed")] = by_name.get(names0.get(t, "unnamed"), 0.0) + s
                busiest = sorted(by_name.items(), key=lambda kv: -kv[1])[:2]
                # rounded, so five 10 ms clock ticks read as 50 ms, not as 49.99...
                counters.update({f"{step}_by_{n}_cpu_ms": round(s * 1000) for n, s in busiest
                                 if round(s * 1000) >= _NAMED_MIN_MS})
                # and where the busiest single thread spent the step: a name says which thread, not what it
                # computes (the host's cold first build: its MainThread, the op's own thread), and where it
                # was as the step ended can be a wait it reached after its work (phased.collect). The line
                # is in the name and the value counts the steps, so two steps of an op that end there sum to 2
                top = max(spent, key=spent.get, default=None)
                where = None
                if top is not None and round(spent[top] * 1000) >= _WHERE_MIN_MS:
                    seen = dict(places.get(top) or {})
                    where = max(seen, key=lambda p: (seen[p], p)) if seen else _where(top)   # a tie by name
                if where is not None:
                    counters[f"{step}_busiest_at_{where[0]}_{where[1]}"] = 1
                _C.note_in(gen, **counters)


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
# a thread that spent less than this beside a step goes unnamed, so the release's stage lines (12 counters at
# most, ops/release/stage_lines.py) keep their places for the threads that matter
_NAMED_MIN_MS = 50
# a busiest thread that spent less than this goes unplaced, so its place, a counter of its own, takes one of those
# 12 places only when the thread competed for a good part of a step (the 1,480 ms that the host's cold first build met)
_WHERE_MIN_MS = 250


def _thread_names(tids) -> Dict[int, str]:
    """A counter-safe name for each thread in ``tids``: its Python name when it is a Python thread, else its
    name in /proc/self/task (a native thread's, such as one libclang or a C library started), lower-cased,
    split into words at every other character, without the words that hold a digit (a thread's number, pid
    or sha, so one kind of thread keeps one name across steps and processes, and two steps of an op never
    crowd the release's counters with two names for it), joined by ``_`` and cut to 32 characters:
    ``kscope-entries-prewarm`` is ``kscope_entries_prewarm`` and ``Thread-5 (_go)`` is ``thread_go``."""
    python = {t.native_id: t.name for t in threading.enumerate()}
    out = {}
    for tid in tids:
        raw = python.get(tid)
        if raw is None:
            try:
                with open(f"/proc/self/task/{tid}/comm", "rb") as f:
                    raw = f.read().decode("ascii", "replace")     # a comm cut mid-character still reads
            except OSError:
                raw = ""
        out[tid] = _counter_words(raw, 32)
    return out


def _counter_words(raw: str, cut: int) -> str:
    """``raw`` as part of a counter's name: lower-cased, split into words at every other character, without the
    words that hold a digit, joined by ``_`` and cut to ``cut`` characters, or ``unnamed``."""
    words = "".join(c if c.isascii() and c.isalnum() else " " for c in raw.lower()).split()
    return "_".join(w for w in words if not any(c.isdigit() for c in w))[:cut].strip("_") or "unnamed"


# the code _where reports a frame of: this repo's packages, not the standard library's or a dependency's
_OWN_CODE = ("/lineinfo_split/", "/kerneltools/", "/rsi_core/")


def _where(tid: int) -> Optional[tuple]:
    """Where the Python thread with native id ``tid`` runs now, as ``(<module>_<function>, line)`` of its
    innermost frame in _OWN_CODE (so a thread inside an import or a library names the line of ours that went
    there), or None for a native thread, one that ended, or one with no frame of ours."""
    ident = next((t.ident for t in threading.enumerate() if t.native_id == tid), None)
    return _own_place(sys._current_frames().get(ident)) if ident is not None else None


#: how often a CPU step reads where the threads beside it run (_sampled)
_SAMPLE_S = 0.1


def _sampled(tids):
    """``(stop, places)``: a thread that reads, every _SAMPLE_S until ``stop()``, where each Python thread of
    ``tids`` (native ids) runs, counting each place in ``places[tid]``; ``(None, {})`` when it cannot start."""
    places: Dict[int, Dict[tuple, int]] = {}
    done = threading.Event()

    def read():
        while not done.wait(_SAMPLE_S):
            try:
                frames = sys._current_frames()
                for t in threading.enumerate():
                    at = _own_place(frames.get(t.ident)) if t.native_id in tids else None
                    if at is not None:
                        seen = places.setdefault(t.native_id, {})
                        seen[at] = seen.get(at, 0) + 1
                del frames
            except Exception:                  # advisory: a read that fails is a read missed
                pass
    try:
        sampler = threading.Thread(target=read, name="kscope-step-sampler", daemon=True)
        sampler.start()
    except Exception:
        return None, {}

    def stop():
        done.set()
        sampler.join(1.0)
    return stop, places


def _own_place(frame) -> Optional[tuple]:
    """``(<module>_<function>, line)`` of the innermost frame of ``frame``'s stack in _OWN_CODE, or None."""
    while frame is not None:
        path = frame.f_code.co_filename
        if any(part in path for part in _OWN_CODE):
            module = os.path.splitext(os.path.basename(path))[0]
            return _counter_words(f"{module} {frame.f_code.co_name}", 48), frame.f_lineno or 0
        frame = frame.f_back
    return None


def _thread_cpu_s() -> Optional[Dict[int, float]]:
    """Each of this process's threads' CPU seconds so far, by thread id, from /proc/self/task, or None
    when none can be read (off Linux, or a fork of a process whose read jail granted only its own /proc
    entry), so that no counter says 0 for what was not seen. A thread that ended is absent."""
    out: Dict[int, float] = {}
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return None
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()
            out[int(tid)] = (int(fields[11]) + int(fields[12])) / _CLK_TCK   # utime + stime
        except (OSError, ValueError, IndexError):
            pass
    return out or None


def _rollup_wait(name: str, ms: float) -> None:
    now = time.monotonic()
    _C.add_lib(name, now - max(float(ms), 0.0) / 1000.0, now)

# library code below the serve (the SASS editor, the scheduler, the nvdisasm door) marks its steps
# through rsi_core.spans, so they land in this op's rollup under their own names
try:
    from rsi_core import spans as _spans
    _spans.set_sink(_rollup_only, _rollup_wait)
except ImportError:                            # pragma: no cover - rsi_core is always on the path
    pass

# A named step inside a stage, "<stage>:<step>" such as "prepare:stage": a rollup row alone, so a
# step of a span_since stage never breaks the bar's tiling and costs no place among the spans.
part = _rollup_only
reset = _C.reset
span = _C.span
span_since = _C.span_since
add = _C.add
note = _C.note
note_first = _C.note_first
tally = _C.tally
generation = _C.generation
collect = _C.collect
attach = _C.attach
progress = _C.progress
prefixed = _C.prefixed
signal = _C.signal
set_tag = _C.set_tag
current_tag = _C.current_tag
progress_update = _C.progress_update
phase_add = _C.phase_add
phase_end = _C.phase_end
current_phase = _C.current_phase
set_sink = _C.set_sink
detached = _C.detached
detached_here = _C.detached_here


# The ops whose wall the build profile splits into a critical path, and the marker spans that cut it.
_PHASE_A_OPS = frozenset({"project_build", "recompile"})
_UPGRADE_OPS = frozenset({"project_build_upgrade", "recompile_upgrade"})


def critical_path(op: Optional[str], spans: List[dict], total_ms: int,
                  counters: Optional[dict] = None) -> Optional[List[dict]]:
    """The op's wall as consecutive ``{name, ms}`` segments that sum to ``total_ms``, or None.

    A build: ``prepare`` until phase A starts, then phase A. When phase A's view is the split
    source's (``counters.first_view == "split"``, the default phased build) that is ``split``
    until the split compile starts (parse, collect, split, and the wait for the original's front
    end), ``compile`` (the split compile) and ``disasm`` (its machine-code view); else phase A is
    one ``compile`` (the source as written). A build that also collects phase B in the same request
    (the synchronous route) goes on with ``proof`` until phase B is collected and ``save`` through
    the persist and the project stamp. An upgrade: ``proof``, then ``save``. ``reply`` ends each.
    Spans are this op's own (``at``/``ms`` from its start), helper threads included.
    """
    def first(name, main_only=False):
        for sp in spans:
            if sp.get("name") == name and not (main_only and (sp.get("off") or sp.get("depth", 0))):
                return sp
        return None

    def end(sp):
        return sp["at"] + sp["ms"]

    def saves(after):
        return [sp for sp in spans if sp.get("name") in ("persist", "project:stamp")
                and not sp.get("off") and not sp.get("depth", 0) and sp["at"] >= after]

    cuts: List[tuple] = []
    if op in _PHASE_A_OPS:
        pa = first("phase_a", main_only=True)
        if pa is None:
            return None
        if sum(1 for sp in spans if sp.get("name") == "phase_a"
               and not sp.get("off") and not sp.get("depth", 0)) > 1:
            return None                 # several targets built in one request: no single path
        cuts.append(("prepare", pa["at"]))
        sc = next((sp for sp in spans if sp.get("name") == "split_compile"
                   and pa["at"] <= sp["at"] <= end(pa)), None)
        if sc is not None and (counters or {}).get("first_view") == "split":
            cuts += [("split", sc["at"]), ("compile", min(end(sc), end(pa))), ("disasm", end(pa))]
        else:
            cuts.append(("compile", end(pa)))
        pb = first("phase_b", main_only=True)
        if pb is not None and pb["at"] >= pa["at"]:
            cuts.append(("proof", end(pb)))
            done = saves(pb["at"])
            if done:
                cuts.append(("save", max(end(sp) for sp in done)))
        cuts.append(("reply", total_ms))
    elif op in _UPGRADE_OPS:
        pb = first("phase_b", main_only=True)
        done = saves(0)
        if pb is None or not done:
            return None
        cuts += [("proof", end(pb)), ("save", max(end(sp) for sp in done)), ("reply", total_ms)]
    else:
        return None
    out, at = [], 0
    for name, upto in cuts:
        upto = max(at, min(int(upto), total_ms))
        out.append({"name": name, "ms": upto - at})
        at = upto
    return out


def phase_rows(timings: Any) -> List[dict]:
    """One row per phase change in order, plus a ``total`` row per phase name (``sub`` None)."""
    try:
        rows = timings.get("phases") if isinstance(timings, dict) else None
        if not rows:
            return []
        out = [dict(r) for r in rows if isinstance(r, dict)]
        totals: Dict[str, int] = {}
        for r in out:
            if r.get("remote"):
                continue                # another clock: shown, not summed
            totals[r["name"]] = totals.get(r["name"], 0) + int(r.get("ms") or 0)
        for name, ms in totals.items():
            out.append({"name": name, "sub": None, "ms": ms, "total": True})
        return out
    except Exception:
        return []


def phase_lines(timings: Any) -> List[str]:
    rows = phase_rows(timings)
    if not rows:
        return []
    lines = []
    for r in rows:
        if r.get("total"):
            continue
        label = r["name"] + (f": {r['sub']}" if r.get("sub") else "")
        if r.get("remote"):
            label = "    " + label + " (boundary clock)"
        lines.append(f"  {label:<44} {r.get('ms', 0) / 1000.0:8.2f} s"
                     + ("  (still open)" if r.get("open") else ""))
    lines.append("  " + "-" * 55)
    for r in rows:
        if r.get("total"):
            lines.append(f"  {r['name'] + ' total':<44} {r['ms'] / 1000.0:8.2f} s")
    return lines


def compact(timings: Any) -> Optional[dict]:
    """``{stage: ms}`` in rollup order plus ``total``."""
    try:
        if not isinstance(timings, dict):
            return None
        roll = timings.get("rollup")
        if not isinstance(roll, dict) or not roll:
            return None
        out = {k: v.get("ms") for k, v in roll.items()
               if isinstance(v, dict) and isinstance(v.get("ms"), int)}
        if not out:
            return None
        t = timings.get("total_ms")
        if isinstance(t, int):
            out["total"] = t
        return out
    except Exception:
        return None


def note_container(worker_timings) -> None:
    """Note whether the op's first GPU dispatch ran on a container an earlier run used
    (``container_reused``), its ``container_call_index`` and, when the router said so, whether
    the container was up before the call was first sent (``container_warm_at_submit``, with the
    lead in ``container_ready_lead_s``), from the ``container`` block a warm trusted GPU puts in
    its worker timings. A missing container_warm_at_submit means unknown, never cold. The stage
    ledger row's counters keep them; a dispatch without the block notes nothing."""
    block = worker_timings.get("container") if isinstance(worker_timings, dict) else None
    if not isinstance(block, dict) or not isinstance(block.get("reused"), bool):
        return
    got = {"container_reused": block["reused"]}
    index = block.get("call_index")
    if isinstance(index, int) and not isinstance(index, bool):
        got["container_call_index"] = index
    if isinstance(block.get("warm_at_submit"), bool):
        got["container_warm_at_submit"] = block["warm_at_submit"]
        lead = block.get("ready_lead_s")
        if isinstance(lead, (int, float)) and not isinstance(lead, bool):
            got["container_ready_lead_s"] = lead
    note_first(**got)


def remote(execution: Optional[dict]) -> None:
    """Fold the boundary's timings in as ``src="remote"`` stages."""
    # The one seconds-to-ms seam. ``gpu`` stays for compatibility: duration_s is dispatch wall
    # time including queue admission, not GPU busy time.
    if not isinstance(execution, dict):
        return
    try:
        q = execution.get("queue_wait_s")
        if isinstance(q, (int, float)):
            add(QUEUE, q * 1000.0, src="remote")
        d = execution.get("duration_s")
        if isinstance(d, (int, float)):
            add(GPU, d * 1000.0, src="remote")
        # the dispatch's worker windows (every item's container_total_s) and backend call, which
        # explain ``gpu`` where one item's ``w:container_total`` cannot
        wt = execution.get("worker_timings")
        for name in ("worker", "backend"):
            v = execution.get(name + "_s")
            # an item's own copy, in any spelling, is folded below
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not (
                    isinstance(wt, dict) and {name, name + "_s", name + "_ms"} & set(wt)):
                add(f"w:{name}", v * 1000.0, src="remote")
        if isinstance(wt, dict):
            for k, v in wt.items():
                # a true/false flag is not a time
                if not isinstance(v, (int, float)) or isinstance(v, bool) \
                        or str(k).endswith("_epoch"):
                    continue
                # *_s is seconds, *_ms milliseconds, else ms; the suffix is stripped
                key = str(k)
                if key.endswith("_s"):
                    ms, key = float(v) * 1000.0, key[:-2]
                elif key.endswith("_ms"):
                    ms, key = float(v), key[:-3]
                else:
                    ms = float(v)
                add(f"w:{key}", ms, src="remote")
    except Exception:
        pass
