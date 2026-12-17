"""A failed fill tier may ship when its only blockers are pairs the pre-edit program also has, no worse
covered."""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import re
import sys
import threading
import weakref
from collections import namedtuple

from rsi_core import forksafe
from rsi_core.idwalk import Unusable as _Unusable


def _waiver_program(texts, stalls, wrtdb, readb, watdb, pcs, addrs,
                    resolved=None, rw=None, stores_private=False, live=None):
    """``resolved``: a ``_scheduler_facts`` dict, or the proven transfers alone; ``live``: the
    original's ``Program.sched_live_in``."""
    from rsi_core import pristine_waiver as _pw
    facts = resolved if isinstance(resolved, dict) and "resolved" in resolved else \
        {"resolved": resolved}
    return _pw.Program(texts=list(texts), pcs=list(pcs), stall=list(stalls),
                       wbar=list(wrtdb), rbar=list(readb), wait=list(watdb),
                       addrs=list(addrs), resolved=facts["resolved"] or None, rw=rw,
                       inserted_stores_private=bool(stores_private),
                       noreturn_traps=facts.get("noreturn_traps") or frozenset(),
                       return_defs=facts.get("return_defs") or {}, sched_live_in=live)


_INDIRECT_OR_RET = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?|RET)\b")


def _proven_transfers(texts, addrs):
    if not any(_INDIRECT_OR_RET.match(t or "") for t in texts):
        return {}
    from sass_sched.retaddr import proven_transfers
    # _sched_texts spell a RET.REL base as a displacement
    return proven_transfers(texts, addrs, ret_base="displacement")


# the rows whose landings, ends or bakes the scheduler's facts name
_FACT_ROWS = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?|RET|BSYNC|BPT|CALL)\b")


def _scheduler_facts(texts, addrs, noreturn_traps=None):
    """What the waiver's Program takes from the scheduler (sass_sched.retaddr.waiver_facts): the
    proven transfers with the BSYNC pairing, the traps that never return (``noreturn_traps``
    when the original proved them) and the return-address bakes; {} with no such row."""
    if not any(_FACT_ROWS.match(t or "") for t in texts):
        return {}
    from sass_sched.retaddr import waiver_facts
    # _sched_texts spell a RET.REL base as a displacement
    return waiver_facts(texts, addrs, ret_base="displacement", noreturn_traps=noreturn_traps)


_JUMP_TABLE = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?)\b")


# the most liveness answers one process keeps (_sched_live): each is regflow's LiveNames, the rows'
# bits and the names of the rows asked so far; _LIVE_LOCK guards their dict, which every thread shares
_LIVE_KEPT = 2
_LIVE_LOCK = forksafe.fresh(threading.Lock())


def _sched_live(arch, texts, addrs, words, rw, facts, parts=None):
    """The original's ``Program.sched_live_in``: regflow's liveness of its rows, read with the
    waiver's own R/W tables, found once on first need; None when regflow cannot say. ``parts``: the
    key parts it is kept under in RAM in the process that serves the kernel
    (serve_mode.resident_ram_memo), since every patch of the kernel asks it again (s1: 2.4 s of a 10 s
    judge), and only when regflow classified every row (a row it could not, it reads as opaque). It never
    reaches the disk. An answer of None is never kept."""
    got: list = []

    def compute(**kw):
        from regflow import live_in_names
        enc = [(int(w) & ((1 << 64) - 1), int(w) >> 64) for w in words]
        tables = {k: v for k, v in ((facts or {}).get("resolved") or {}).items()
                  if _JUMP_TABLE.match(texts[k] or "")}
        return live_in_names(texts, addrs, arch, landings=tables or None, encodings=enc, rw=rw, **kw)

    def kept():
        from rsi_core import serve_mode
        slot = _pristine_slot("live", parts) if parts is not None else None
        memo = serve_mode.resident_ram_memo("sassedit.pristine_live") if slot is not None else None
        if memo is None:
            return compute()
        with _LIVE_LOCK:
            out = memo.pop(slot[1], None)
        if out is None:
            try:
                out = compute(require_read=True)
            except ValueError:
                return compute()        # a row regflow could not classify: answered, kept nowhere
        if out is not None:
            with _LIVE_LOCK:
                memo[slot[1]] = out      # the most recently used last
                while len(memo) > _LIVE_KEPT:
                    memo.pop(next(iter(memo)))
        return out

    def live():
        if not got:
            try:
                got.append(kept())
            except Exception:  # noqa: BLE001 - nothing is taken on trust
                got.append(None)
        return got[0]
    return live


def _pristine_landings(texts, addrs, pcs):
    """The edited program's proven jump-table landings in the pre-edit frame, for BRXs whose landings all
    survive."""
    from sass_sched import cfg as _scfg
    metas = _scfg.metas_for(texts)
    a2i = {a: k for k, a in enumerate(addrs)}
    out = {}
    for k, ts in _scfg.proven_landings(texts, [m[3] for m in metas], a2i).items():
        if pcs[k] is None or any(pcs[t] is None for t in ts):
            continue
        out[pcs[k]] = tuple(pcs[t] for t in ts)
    return out


_PRISTINE_FORMAT = "kbox-pristine-kept@3"


def _engine_key(engine):
    """What a Scheduler's answers depend on beyond the verifier identity; None when nothing may be kept."""
    if type(engine).__name__ != "Scheduler" or type(engine).__module__ != "sass_sched.api":
        return None
    arch, mode = getattr(engine, "arch", None), getattr(engine, "mode", None)
    posture = getattr(engine, "posture", None)
    if not isinstance(arch, str) or not isinstance(mode, str) or \
            not isinstance(posture, dict) or getattr(engine, "unsafe", None) is not None:
        return None
    try:
        posture = sorted((str(k), repr(v)) for k, v in posture.items())
    except Exception:  # noqa: BLE001 - no key
        return None
    # The False is the slot of Scheduler's reference_yield option, since removed. It stays so the key keeps the
    # fields it had before the removal.
    return [arch, mode, posture, bool(getattr(engine, "reference_free", False)), False,
            str(getattr(engine, "yield_rule", None)), list(_sched._reference_free_key()),
            bool(_sched._ALLOW_UNFILLED.get())]


@contextlib.contextmanager
def _printed():
    with _session._emission_activity() as said, _session._diagnostic_context():
        if _sched.stall_on_path():
            with _sched._sass_sched().diagnostic_scope(activity=_session._emission_happened):
                yield said
        else:
            yield said


def _pristine_reading(arch, texts):
    """The pre-edit side's other inputs: decoded texts (by digest) and the schema (by content); None when
    unnamed."""
    try:
        from kerneltools.sassedit import identity as _identity
        path = os.path.join(dict(_identity.roots())["schemas"], str(arch), "schema.json")
        return [hashlib.sha256("\n".join(map(str, texts)).encode()).hexdigest(),
                path, _identity.content_sha(path)]
    except Exception:  # noqa: BLE001 - no key
        return None


def _pristine_slot(name: str, parts):
    """``(verifier identity, key, path)`` where ``_pristine_kept`` keeps this fact, or None when it is not
    kept (_pristine_off, an unnamed part, a stale process, a libidwalk that cannot walk): the fact is
    then computed, as on a miss."""
    if _pristine_off() or any(p is None for p in parts):
        # a guessed row warns once per process and debug modes print: output purity unknown, not kept
        return None
    from kerneltools.sassedit import identity as _identity
    try:
        ident = _sched.verifier_identity()
    except _Unusable:
        return None
    # a resident worker after a save computes with the code it loaded
    if ident is None or _identity._stale_process() is not None:
        return None
    parts = [hashlib.sha256(b"".join(int(w).to_bytes(16, "little") for w in p)).hexdigest()
             if isinstance(p, list) and p and all(isinstance(w, int) for w in p) else p
             for p in parts]
    try:
        key = json.dumps([_PRISTINE_FORMAT, name, ident, parts], sort_keys=True)
    except (TypeError, ValueError):
        return None
    digest = hashlib.sha256(key.encode()).hexdigest()
    return ident, key, os.path.join(_identity._cache_root(), "pristine", name, digest + ".pkl")


def _pristine_off() -> bool:
    """Nothing pristine is kept, read or warmed: KBOX_PRISTINE_CACHE=0, a guess, a debug mode, or a request
    that keeps nothing (a person-tier guest's, rsi_core.serve_mode.keep_nothing)."""
    from rsi_core import serve_mode
    return serve_mode.keep_nothing() or os.environ.get("KBOX_PRISTINE_CACHE", "1") == "0" or \
            os.environ.get("SASS_RW_ALLOW_GUESS") == "1" or \
            os.environ.get("SASS_RW_VERBOSE") == "1" or \
            bool(os.environ.get("SASS_RW_SYNTH_STRICT_NARROW")) or \
            bool(os.environ.get("RESOLVER_DEBUG"))


def _pristine_kept(name: str, parts, compute, silent=None):
    """``compute()`` kept on disk under the verifier identity and ``parts`` (KBOX_PRISTINE_CACHE=0: off),
    while this code is the identity's. A warm_pristine child computing the same fact is waited for.
    ``silent()``, when given, must also hold for the value to be kept."""
    slot = _pristine_slot(name, parts)
    if slot is None:
        return compute()
    import pickle
    from kerneltools.sassedit import identity as _identity
    ident, key, path = slot
    _await_ahead(path)
    try:
        # the key's line comes first, so a file of another key or format is never decoded
        with open(path, "rb") as f:
            head, _, body = f.read().partition(b"\n")
        if head == key.encode():
            return _pristine_value(body)
    except Exception:  # noqa: BLE001 - a miss
        pass
    with _printed() as said:
        value = compute()
    try:
        # a hit would not print what the computation printed
        if not said and (silent is None or silent()) and _identity._stale_process() is None and \
                _sched.verifier_identity() == ident:
            import tempfile
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # named by pid: PristineWarm.cancel removes what a child it killed was writing
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-%d-" % os.getpid())
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(key.encode() + b"\n" + pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
    except Exception:  # noqa: BLE001 - a cache
        pass
    return value


def _pristine_value(body: bytes):
    """A kept fact's value: plain data and the hazard records (verify_barriers' and the floors'), never
    anything else the file names. The verifier's module is taken as the engine loaded it, never imported."""
    from rsi_core import plain_pickle
    rules = sys.modules.get("barrier_rules")
    hazards = [_FloorHazard] + ([rules.Hazard] if isinstance(getattr(rules, "Hazard", None), type) else [])
    return plain_pickle.loads(body, plain_pickle.class_table(hazards))


def waiver_programs(engine, arch, edited_texts, edited_his, origins,
                    pristine_words, edited_addrs, pipe_arch=None,
                    resolve=False, floors=False, cache=None, hazards=True,
                    stores_private=False):
    """(edited Program, pristine Program, pristine hazards, pipe_of): the pre-edit program judged by the
    same verifier on its own words. ``resolve`` gives each the CFG's proven transfers, so a CALL, RET
    or switch is judged rather than refused. Raises on anything it cannot judge."""
    from rsi_core import ctrl as _c
    from rsi_core import pristine_waiver as _pw
    ptexts = _text._sched_texts(pristine_words)
    phis = [w >> 64 for w in pristine_words]
    paddrs = [16 * i for i in range(len(pristine_words))]
    pcs = _origin_pcs(origins)
    scope = contextlib.nullcontext()
    resolve = resolve and _resolves(ptexts, edited_texts)
    by_addr = _pristine_landings(edited_texts, edited_addrs, pcs) if resolve else None
    if resolve:
        from sass_sched import cfg as _scfg
        scope = _scfg.jump_table_landings(by_addr, ptexts)
    key = (bool(resolve), bool(floors))
    got = cache.get(key) if cache is not None else None
    landings = sorted(by_addr.items()) if resolve else None
    eng = _engine_key(engine)
    if got is None and not hazards:
        # recheck_waived: the programs alone
        def transfers():
            with scope:
                return _scheduler_facts(ptexts, paddrs) if resolve else None
        p_res = (_pristine_kept("transfers", (arch, pristine_words, landings, "resolved",
                                              _pristine_reading(arch, ptexts)),
                                transfers) if resolve else transfers())
        got = ([], p_res)
    if got is None:
        def pristine_side():
            return _pristine_side(engine, ptexts, phis, paddrs, scope, floors=floors, resolve=resolve)
        got = (_pristine_kept("hazards", _pristine_parts(arch, eng, pristine_words, landings,
                                                         bool(floors), ptexts), pristine_side)
               if resolve and eng is not None else pristine_side())
        if cache is not None:
            cache[key] = got
    ph, p_res = list(got[0]), got[1]

    def fields(his):
        return ([_c.get(h, "stall", hi=True) for h in his],
                [_c.get(h, "wbar", hi=True) for h in his],
                [_c.get(h, "rbar", hi=True) for h in his],
                [_c.get(h, "wait", hi=True) for h in his])
    # unresolved arch data raises: nothing waived
    rw = _sched.row_rw(arch, engine)
    ps, pw, pr, pt = fields(phis)
    # regflow's liveness of the original, asked on first need whatever rows it holds, and kept under the
    # pristine side's key but the floors, which it does not read
    kept = (_pristine_parts(arch, eng, pristine_words, landings, None, ptexts)
            if resolve and eng is not None else None)
    live = (cache.setdefault(("live", key), _sched_live(arch, ptexts, paddrs, pristine_words,
                                                        rw, p_res, kept))
            if cache is not None else _sched_live(arch, ptexts, paddrs, pristine_words, rw, p_res, kept))
    pristine = _waiver_program(ptexts, ps, pw, pr, pt, paddrs, paddrs, resolved=p_res, rw=rw,
                               live=live)
    # (every tier judges the same edited rows: their facts are found once); its traps are the
    # original's, whose layout its own inserted rows would hide
    e_res = cache.get(("edited facts", resolve)) if cache is not None else None
    if e_res is None:
        traps = _pw.inherited_traps(edited_texts, pcs, pristine)
        e_res = _scheduler_facts(edited_texts, edited_addrs, traps) if resolve else None
        if cache is not None:
            cache[("edited facts", resolve)] = e_res
    es, ew, er, et = fields(edited_his)
    edited = _waiver_program(edited_texts, es, ew, er, et, pcs, edited_addrs,
                             resolved=e_res, rw=rw, stores_private=stores_private)

    pipe_of = _pw.pipe_resolver(pipe_arch or arch)
    return edited, pristine, ph, pipe_of


def _origin_pcs(origins):
    """Each edited row's pre-edit address (an origin), None for an inserted row."""
    return [None if o == "new" else _project._parse_map_uint(o, 32) for o in origins]


def _resolves(ptexts, edited_texts) -> bool:
    """Whether the waiver resolves the programs' transfers: a row the scheduler's facts name. Only then
    is its pristine side kept (waiver_programs)."""
    return any(_FACT_ROWS.match(t or "") for t in list(ptexts) + list(edited_texts))


def _pristine_parts(arch, eng, words, landings, floors, ptexts):
    """The key parts of a kept pristine side, the waiver's and warm_pristine's alike; ``floors`` None gives
    the floors-free form, the kept liveness's (_sched_live)."""
    return (arch, eng, words, landings, *(() if floors is None else (bool(floors),)), "resolved",
            _pristine_reading(arch, ptexts))


def _pristine_side(engine, ptexts, phis, paddrs, scope, *, floors, resolve):
    """(hazards, facts) of the pre-edit program on its own words: what verify_barriers flags, with
    ``floors`` the floor breaches its all-pinned fill cannot fix, and ``resolve``d the scheduler's facts.
    ``scope`` (the jump-table landings) is entered once."""
    with scope:
        ph = list(engine.verify_barriers(ptexts, phis, paddrs))
        if floors:
            n = len(ptexts)
            # a fact of the unedited kernel, which warm_pristine computes outside any fill: no patch's
            # repair budget, so the waiver's answer never depends on which of the two ran first
            with _sched._sass_sched().repair_walk_budget(None):
                pfill = engine.fill_partial(ptexts, phis, paddrs,
                                            stall_pin=[True] * n,
                                            bar_pin=[True] * n,
                                            **_sched._lepc_kw(engine, "fill_partial"))
            # a floor pair no run of the original reaches is no evidence: an edit may make it run
            # (as the vouch; sass_sched.cfg.reachable_rows, none when it cannot say). A
            # pair past a call or a trap the reach cannot see past is still NVIDIA's own spacing,
            # and the tier the waiver judges failed with it standing, so no raise fit: by the
            # narrow form of the reach rule it is read on the rows a run reaches if every
            # call that may return does and every trap resumes (main reads every floor pair, with
            # no reach at all), and _waive_pristine waives it only while the edit leaves the
            # program's control flow as it was (_unproven_floor_pairs). A pair a guard decides is
            # the waiver's own guard rule's (_guards_unperturbed)
            try:
                from sass_sched import cfg as _scfg
                reach = _scfg.reachable_rows(ptexts, paddrs, lepc=_sched.SCHED_LEPC,
                                             calls_return=True, traps_resume=True)
            except Exception:  # noqa: BLE001 -- fail closed: no floor pair is waived
                reach = frozenset()
            ph += _floor_hazards([x for x in getattr(pfill, "infeasibilities", None) or ()
                                  if x.i in reach and 0 <= x.j < n])[0]
        p_res = _scheduler_facts(ptexts, paddrs) if resolve else None
    return ph, p_res


# kept-fact path -> (pid, start time, owner pid, Speculation) of the warm_pristine child computing it. A
# process forked later (par-kernels' next kernel) holds a copy and only reads it; the start time tells
# the child from a later process given its pid once it was reaped
_AHEAD: dict = {}
# a warm-up child with no CPU progress this long is stuck (a lock another thread held at its fork)
_AHEAD_STALL_S = 3.0


def _proc_ticks(pid: int):
    """(state letter, CPU ticks, start time) of a process from /proc, or None once it cannot be read."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return fields[0], int(fields[11]) + int(fields[12]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _ahead_register(path: str, spec) -> bool:
    """Name ``spec``'s child (this process's) as computing the fact kept at ``path``."""
    got = _proc_ticks(spec.pid)
    if got is None:
        return False
    _AHEAD[path] = (spec.pid, got[2], os.getpid(), spec)
    return True


def _reap_ahead(path: str, spec) -> None:
    """Stop and reap ``spec``'s child (its fact is read or no longer wanted), forget it, and remove the
    temporary file a child killed while it wrote leaves."""
    pid = spec.pid
    entry = _AHEAD.get(path)
    if entry is not None and entry[3] is spec:
        del _AHEAD[path]
    spec.cancel()
    if pid is not None:
        for tmp in glob.glob(os.path.join(os.path.dirname(path), ".tmp-%d-*" % pid)):
            with contextlib.suppress(OSError):
                os.unlink(tmp)


def _await_ahead(path: str) -> None:
    """Wait while a warm_pristine child computes the fact kept at ``path``: until the file is there, the
    child has exited, or it made no CPU progress for _AHEAD_STALL_S. The caller then reads the file or
    computes the fact itself, as without a warm-up. The process that started the child reaps it here,
    so a finished child no longer counts against the room later forks need."""
    import time
    entry = _AHEAD.get(path)
    if entry is None:
        return
    pid, start, owner, spec = entry
    last, idle = None, time.monotonic()
    while not os.path.exists(path):
        got = _proc_ticks(pid)
        if got is None or got[0] in ("Z", "X") or got[2] != start:
            break
        now = time.monotonic()
        if got[1] != last:
            last, idle = got[1], now
        elif now - idle > _AHEAD_STALL_S:
            break
        time.sleep(0.05)
    if os.getpid() == owner:
        _reap_ahead(path, spec)


class PristineWarm:
    """The children warm_pristine started; :meth:`cancel` stops and reaps them, once the apply that
    could read their facts has returned. A handle dropped without it (an exception past its caller) does
    the same when collected."""

    def __init__(self) -> None:
        self._started: list = []
        self._finalizer = weakref.finalize(self, _stop_started, self._started, os.getpid())

    @property
    def kernels(self) -> list:
        return [k for k, _path, _spec in self._started]

    def cancel(self) -> None:
        self._finalizer()


def _stop_started(started: list, owner: int) -> None:
    if os.getpid() != owner:
        return                      # a forked copy: the children are not its own
    while started:
        _kernel, path, spec = started.pop()
        _reap_ahead(path, spec)


def _fds_unwritten():
    """A check that nothing has reached fds 1 and 2 since this call. In a Speculation child they are its
    capture files, and a write there (a native library's own stderr line, say) is output _printed cannot
    see: the waiver then computes the fact itself and prints it as without a warm-up."""
    def at():
        for s in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                s.flush()
        try:
            return tuple(os.lseek(fd, 0, os.SEEK_CUR) for fd in (1, 2))
        except OSError:
            return None
    start = at()
    return lambda: start is not None and at() == start


def warm_pristine(cubin: bytes, kernels, *, mode: str) -> PristineWarm:
    """Start the pristine side of the waiver (its floor hazards and the scheduler's facts) for each of
    ``kernels`` on its pre-edit words in ``cubin``, each in a child the engine forks beside the caller
    (Scheduler.beside) that keeps it where the waiver's ``_pristine_kept`` reads it, so a patch's first
    waiver finds it computed; a waiver that gets there first waits for that child rather than computing
    it twice. It uses only an engine this process already holds, so it never adds an engine load to a
    patch. A kernel already kept, one with no row the scheduler's facts name (its pristine side is never
    kept) and one with a jump table (its landings come from the cubin's records inside the apply, so the
    apply's key is not one this can name: the fill starts it there, warm_side) start nothing; nor does
    an edit whose waiver keys another floor or landing set. Never raises: what it cannot start is the
    waiver's."""
    out = PristineWarm()
    try:
        _warm_pristine(out, bytes(cubin), kernels, mode)
    except Exception:  # noqa: BLE001 - the waiver computes it
        pass
    return out


_JUMP_ROWS = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?)\b")


def _warm_pristine(out: PristineWarm, cubin: bytes, kernels, mode: str) -> None:
    from kerneltools.sassedit import edit_gate as _edit_gate
    if _pristine_off():
        return
    sm = _edit_gate._edit_sm(cubin)
    arch = _sched._sched_arch_for_sm(sm)
    if arch is None:
        return
    fill_mode = _sched.parse_mode(mode, where="warm_pristine").spelling
    # as the fill's own engine (reschedule_pending_rows): hardware fills in nvidia_mimicry
    engine = _sched._resident_sched_engine(
        arch, _sched.VERIFIED_MODE if fill_mode == _sched.HARDWARE_MODE else fill_mode)
    eng = _engine_key(engine) if hasattr(engine, "beside") else None
    if eng is None:
        return
    for kernel in sorted(set(kernels)):
        try:
            words = _edit_gate.kernel_words(cubin, kernel)
        except Exception:  # noqa: BLE001 - that kernel is the waiver's
            continue
        # decoded here, on the caller's thread: the decode reaches the session's tools, which a forked
        # child must never share
        with _session.material(sm):
            ptexts = _text._sched_texts(words)
        if not words or not any(_FACT_ROWS.match(t or "") for t in ptexts) or \
                any(_JUMP_ROWS.match(t or "") for t in ptexts):
            continue
        paddrs = [16 * i for i in range(len(words))]
        if not _start_side(out, kernel, engine, eng, arch, words, ptexts,
                           _pristine_landings(ptexts, paddrs, paddrs)):
            return


def warm_side(engine, arch, texts, addrs, origins, pristine_words) -> PristineWarm:
    """warm_pristine's child for one fill, started inside the apply, where the edit's jump-table
    landings are known: the pristine side waiver_programs reads for this edit (``texts``, ``addrs`` and
    ``origins`` the fill's, floors on), under its own key, computed beside the fill's attempts, unless
    it is kept or started already. warm_pristine starts nothing for a kernel with a jump table, whose
    landings it cannot name, so there the waiver computed it on the patch's critical path. What it
    starts is the caller's to cancel once no waiver will read it. Never raises."""
    out = PristineWarm()
    try:
        eng = _engine_key(engine) if hasattr(engine, "beside") else None
        if eng is None or _pristine_off() or origins is None or len(origins) != len(texts):
            return out
        ptexts = _text._sched_texts(pristine_words)
        if _resolves(ptexts, texts):
            _start_side(out, None, engine, eng, arch, pristine_words, ptexts,
                        _pristine_landings(texts, addrs, _origin_pcs(origins)))
    except Exception:  # noqa: BLE001 - the waiver computes it
        pass
    return out


def _start_side(out: PristineWarm, kernel, engine, eng, arch, words, ptexts, by_addr) -> bool:
    """Start the child that keeps the pristine side (floors on) of ``words``, decoded ``ptexts``, with
    the jump-table landings ``by_addr``, under the key waiver_programs reads it by; nothing when it is
    kept or started already. False when no child starts (a lock is held elsewhere, no room), so a caller
    starts no more."""
    from sass_sched import cfg as _scfg
    parts = _pristine_parts(arch, eng, words, sorted(by_addr.items()), True, ptexts)
    slot = _pristine_slot("hazards", parts)
    if slot is None or os.path.exists(slot[2]) or slot[2] in _AHEAD:
        return True
    phis = [w >> 64 for w in words]
    paddrs = [16 * i for i in range(len(words))]
    scope = _scfg.jump_table_landings(by_addr, ptexts)

    def child():
        _pristine_kept("hazards", parts, lambda: _pristine_side(
            engine, ptexts, phis, paddrs, scope, floors=True, resolve=True),
            silent=_fds_unwritten())

    # forked only while this thread holds every lock a fill may take (sched._fork_locks; Scheduler.beside
    # takes the engine's own again), because a lock another thread held at the fork stays held in the
    # child; never waits for one
    spec = None
    with contextlib.ExitStack() as held:
        for lock in _sched._fork_locks():
            if not lock.acquire(blocking=False):
                return False
            held.callback(lock.release)
        spec = engine.beside(child)
    if spec is None:
        return False
    out._started.append((kernel, slot[2], spec))
    _ahead_register(slot[2], spec)
    return True


def recheck_waived(keys, words, origins, pristine_words, *, sm, label,
                   landings=None, stores_private=False, copy_keys=(),
                   copy_of=None):
    """Re-judge every waived pair on the words that ship; raises the refusal when one no longer holds."""
    if not keys and not copy_keys:
        return
    from rsi_core import pristine_waiver as _pw
    arch = _sched._sched_arch_for_sm(sm)
    texts = _text._sched_texts(words)
    addrs = [16 * i for i in range(len(words))]
    n = len(keys or ()) + len(copy_keys or ())
    try:
        with _sched.jump_table_landings(landings, words):
            edited, pristine, _ph, pipe_of = waiver_programs(
                None, arch, texts, [w >> 64 for w in words], list(origins),
                pristine_words, addrs, resolve=True, hazards=False,
                stores_private=stores_private)
        bad = [(k, v, "") for k in keys or ()
               for v in (_pw.recheck(tuple(k), edited, pristine, {tuple(k)},
                                     pipe_of),) if not v.waivable]
        if copy_keys:
            image = _pw.copy_image(edited, copy_of or {}, pristine)
            bad += [(k, v, " (the copy's twin)") for k in copy_keys
                    for v in (_pw.recheck(tuple(k), image, pristine, {tuple(k)},
                                          pipe_of),) if not v.waivable]
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise _common.refusal("sched",
            f"{label}: {n} waived pre-existing pair(s) cannot be "
            f"re-checked on the words that ship ({type(exc).__name__}: {exc}); "
            "refusing") from exc
    if bad:
        raise _common.refusal("sched",
            f"{label}: {len(bad)} pair(s) waived as the compiler's own no longer "
            "hold on the words that ship: " + "; ".join(
                f"{k[0]} {k[1]} 0x{k[3]:x}->0x{k[4]:x}{c}: {v.why}"
                for k, v, c in bad[:4]))


# fill_partial's fixed-latency floors: producer ``i``, consumer ``j``
_FLOOR_RULES = frozenset(("raw_or_dep", "raw", "waw", "war", "contract", "bar"))


_FloorHazard = namedtuple("_FloorHazard", "rule kind i j reg")


def _floor_hazards(infs):
    from rsi_core import pristine_waiver as _pw
    out, rest = [], []
    for inf in infs:
        if inf.rule not in _FLOOR_RULES:
            rest.append(inf)
            continue
        kind = str(inf.dep or "").lower() if inf.rule == "raw_or_dep" else inf.rule
        out.append(_FloorHazard(_pw.FLOOR, kind, inf.j, inf.i, ""))
    return out, rest


def _kept_pair(h, v) -> dict:
    def plain(x):
        return isinstance(x, (int, str)) and not isinstance(x, bool)
    detail = {k: (list(x) if isinstance(x, (list, tuple)) else x)
              for k, x in (v.detail or {}).items()
              if plain(x) or (isinstance(x, (list, tuple))
                              and all(plain(y) for y in x))}
    return {"why": v.why, "rule": h.rule, "kind": h.kind,
            "reg": getattr(h, "reg", "") or "",
            "producer": h.j, "consumer": h.i, "detail": detail,
            **({"copy": True} if (v.detail or {}).get("copy") else {})}


def _on_copy(h, copy_of) -> bool:
    return bool(copy_of) and any(r is not None and r in copy_of for r in (h.j, h.i))


def _judge_waiver(mine, edited, ph, pristine, pipe_of, image=None, copy_of=None):
    from rsi_core import pristine_waiver as _pw
    if not copy_of or image is None:
        return _pw.differential(mine, edited, ph, pristine, pipe_of)
    keys = {k for k in (_pw.key_of(p, pristine) for p in ph) if k is not None}
    refused, waived = [], []
    for h in mine:
        on = _on_copy(h, copy_of)
        v = _pw.judge(h, image if on else edited, pristine, keys, pipe_of)
        if on:
            v = _pw.Verdict(v.waivable, v.why, {**v.detail, "copy": True})
        (waived if v.waivable else refused).append((h, v))
    return refused, waived


def _waive_pristine(engine, failed, *, texts, his, addrs, origins, free,
                    explicit, pristine_words, arch, label, floors=False,
                    sink=None, kept_out=None, stores_private=False,
                    copy_of=None, note_kept=True, accept=False, cache=None):
    """(result, tier) of the first failed tier whose every blocker is a waivable pre-existing pair, else
    None. Proven CALL/RET/switch landings let the Llama-1B kernel through instead of refusing it whole.
    ``note_kept`` False leaves the ``sched_waiver_kept`` note to a caller that judges in rounds.
    ``accept``: judge with the accept rule too (core/README.md, "Accepting the compiler's own pairs").
    ``cache``: waiver_programs' programs and facts, which read only the engine, ``arch``, ``texts``,
    ``addrs``, ``origins`` and ``pristine_words`` (never a tier's words), so a caller judging one fill
    in rounds passes the same one to each; a fresh one by default."""
    from rsi_core import pristine_waiver as _pw  # noqa: F401 - loaded up front, as the tiers read it
    if origins is None or len(origins) != len(texts):
        return None
    cache = {} if cache is None else cache
    # when no tier is waived, ``sched_waiver_kept`` says why each was not
    kept: list = []
    for name, r in failed:
        judged = _waiver_tier(engine, name, r, texts=texts, his=his, addrs=addrs,
                              origins=origins, pristine_words=pristine_words, arch=arch,
                              floors=floors, cache=cache, stores_private=stores_private,
                              copy_of=copy_of, accept=accept)
        if isinstance(judged, dict):
            kept.append(judged)
            continue
        accepted = [x for x in judged if x[1].detail.get("accepted")]
        judged = [x for x in judged if not x[1].detail.get("accepted")]
        unproven = (_unproven_floor_pairs(judged, r, texts, addrs, origins, pristine_words,
                                          arch=arch, engine=engine, cache=cache) if floors else {})
        changed = [x for x in unproven.values() if x["flow_change"] is not None]
        if changed:
            # rule (b) keeps NVIDIA's spacing only while the control flow is the original's, so a
            # way into the pair is one the original had
            from sass_sched import cfg as _scfg
            kept.append({"tier": name, "why": "%s (rows %d->%d)" % (
                _scfg.control_flow_refusal(changed[0]["flow_change"]), changed[0]["producer"],
                changed[0]["consumer"])})
            continue
        if judged or not accepted:
            _note_waived(name, judged, label=label, sink=sink, unproven=unproven, arch=arch)
        if accepted:
            _note_accepted(name, accepted, r, label=label, sink=sink)
        return r, name.split("+")[0]
    if kept:
        if note_kept:
            _session.note_append("sched_waiver_kept", {
                "label": label, "kernel": _sched._label_kernel(label), "tiers": kept})
        if kept_out is not None:
            # the refusal record's own copy
            kept_out.extend(kept)
    return None


def _waiver_tier(engine, name, r, *, texts, his, addrs, origins, pristine_words, arch,
                 floors, cache, stores_private, copy_of, accept=False):
    """The waiver's verdict on one failed tier: the waived pairs, or why none is (a dict). The child that
    plans this kernel ahead shares the very same call's verdict with the parent (sched.ahead_call): the
    engine and every input below, the failed result by its pickled bytes, and the verifier identity."""
    def parts():
        import pickle
        ident = _sched.share_identity()
        try:
            got = hashlib.sha256(pickle.dumps(r, protocol=4)).hexdigest()
        except Exception:  # noqa: BLE001 - not shared
            return None
        return None if ident is None else (
            id(engine), type(engine).__qualname__, getattr(engine, "arch", None),
            getattr(engine, "mode", None), name, got, list(texts), list(his), list(addrs),
            list(origins), list(pristine_words), arch, bool(floors), bool(stores_private),
            copy_of or {}, ident, bool(accept))
    return _sched.ahead_call("waiver-tier", parts, lambda: _judge_tier(
        engine, name, r, texts=texts, his=his, addrs=addrs, origins=origins,
        pristine_words=pristine_words, arch=arch, floors=floors, cache=cache,
        stores_private=stores_private, copy_of=copy_of, accept=accept))


def _judge_tier(engine, name, r, *, texts, his, addrs, origins, pristine_words, arch,
                floors, cache, stores_private, copy_of, accept=False):
    from rsi_core import pristine_waiver as _pw
    # when the rule ran, the refusal's words say why a pair was not judged (sched_explain); a kernel with
    # copy rows does not get the rule, and its refusal says so
    judging_accept = accept and not copy_of
    judging = {"accepting": True, **({} if judging_accept else {"accept_skipped": (
        "the kernel has copy rows (the timing build's duplicate of its own rows), which are not the "
        "compiler's listing")})} if accept else {}
    if r.pin_violations or not r.infeasibilities:
        return {"tier": name, **judging, "why": (
            "the tier passes only by changing a pinned control word"
            if r.pin_violations
            else "the tier failed without a record")}
    fl, rest = (_floor_hazards(r.infeasibilities) if floors else ([], list(r.infeasibilities)))
    # a keep-barrier record names the compiler's two rows (producer i, consumer j), so the accept
    # rule judges it as a pair; the waiver itself judges only timing pairs, so where the rule does not
    # run the record refuses
    keep_barrier = [_FloorHazard(inf.rule, inf.rule, inf.j, inf.i, "") for inf in rest
                    if judging_accept and inf.rule == "keep-barrier"]
    rest = [inf for inf in rest if not (judging_accept and inf.rule == "keep-barrier")]
    other = [inf.rule for inf in rest if inf.rule != "scoreboard"]
    if other:
        return {"tier": name, **judging, "why": (f"a {other[0]} record is not a timing pair the waiver judges")}
    try:
        filled = r.packed_his(his)
        with _sched._ENGINE_LOCK:
            edited, pristine, ph, pipe_of = waiver_programs(
                engine, arch, texts, filled, origins, pristine_words, addrs,
                resolve=True, floors=bool(fl), cache=cache,
                stores_private=stores_private)
            haz = engine.verify_barriers(texts, filled, addrs) if rest else []
        image = _pw.copy_image(edited, copy_of, pristine) if copy_of else None
    except Exception as exc:  # noqa: BLE001 - judge nothing
        # (a raise may be this process's alone: the parent judges this tier itself)
        _sched.not_shared()
        return {"tier": name, **judging, "why": (f"the waiver could not read the program ({type(exc).__name__})")}
    mine = _scoreboard_hazards(fl, rest, haz)
    if mine is None:
        return {"tier": name, **judging, "why": ("a scoreboard record names no hazard the verifier reports")}
    refused, waived = _judge_waiver(mine, edited, ph, pristine, pipe_of, image=image, copy_of=copy_of)
    extra = judging
    if judging_accept:
        refused, waived, extra = _accept_refused(
            refused + [(h, _pw.Verdict(False, "")) for h in keep_barrier], waived,
            edited, pristine, filled, pristine_words, name, texts=texts, addrs=addrs,
            origins=origins, arch=arch, engine=engine, pristine_hazards=ph, cache=cache)
    if refused or not waived:
        h, v = refused[0] if refused else (None, None)
        return {"tier": name, **(
            {"why": v.why, "rule": h.rule, "kind": h.kind,
             "producer": h.j, "consumer": h.i,
             # ktime drops the stamps behind every refused pair in one round
             "refused": [_kept_pair(h_, v_) for h_, v_ in refused]}
            if v is not None
            else {"why": "no record to waive"}), **extra}
    return waived


def refused_for_inserted_rows(r, origins) -> bool:
    """True when ``_judge_tier`` surely refuses failed result ``r`` because one of its records names a row
    with no pristine origin ("new" in ``origins``), so a caller that only asks whether every record is
    waived may skip the call. Only for a judgement without copy rows and without the accept rule, as
    ``sched_audit._additive_clean`` asks it. Each case refuses on the waiver's own lines:

    - a floor record (``_FLOOR_RULES``) with either row new: without ``floors`` it is not a scoreboard
      record, so ``_judge_tier`` refuses at ``if other``; with ``floors`` it becomes a ``_FloorHazard`` on
      the same two rows, and ``pristine_waiver.judge`` refuses it as not ELIGIBLE or, through ``key_of``,
      whose producer or consumer pc is None for a new row (``_origin_pcs``), as "a row of the pair is one
      the instrumenter inserted";
    - a scoreboard record whose row ``i`` is new (its consumer; S6 names its producer there, and S6 is
      not ELIGIBLE): ``_scoreboard_hazards`` gives no hazard (a refusal) or only hazards on the same row
      ``i``, and ``judge`` refuses each as not ELIGIBLE, or through ``key_of``, which reads row ``i``'s pc
      for every hazard, an S5 run's included.

    Any refused record makes ``_judge_tier`` answer a refusal (``if refused or not waived``)."""
    def new(k):
        return isinstance(k, int) and 0 <= k < len(origins) and origins[k] == "new"
    for inf in getattr(r, "infeasibilities", None) or ():
        if inf.rule in _FLOOR_RULES and (new(inf.i) or new(inf.j)):
            return True
        if inf.rule == "scoreboard" and new(inf.i):
            return True
    return False


def _accept_rows(h):
    """(producer, consumer) of a record as accept_pair takes them: a one-row record's producer is -1, and
    S6 names its producer first (sched_check._sb_rows), every other record its consumer."""
    if h.j is None or h.j < 0:
        return -1, h.i
    return (h.i, h.j) if h.rule == "S6" else (h.j, h.i)


def _queued_read(arch, text) -> bool:
    """Does ``arch`` queue the operand reads of row ``text`` past its WAR floor? These are the groups of
    ``barrier_rules.arch_rule_sets``'s ``floors_na`` (the fp64 D-ops where fp64 is throttled, read ~70
    cycles late), which the verifier still notes floor-met. An arch the rules cannot read answers yes."""
    from rsi_core.pristine_waiver import opcode_root
    try:
        from barrier_rules import GRP, arch_rule_sets
        floors_na = arch_rule_sets(arch)[4]
    except Exception:       # noqa: BLE001 - an unknown arch bounds nothing
        return True
    root = opcode_root(text)
    return GRP.get(root, root) in floors_na


def _accept_refused(refused, waived, edited, pristine, filled, pristine_words, name, *, texts, addrs,
                    origins, arch, engine, pristine_hazards=(), cache=None):
    """The accept rule over every record the waiver did not pass: (still refused, waived plus accepted,
    the tier's extra refusal keys). A verifier record is the compiler's only when the original carries
    it too, on the same rows (``pristine_hazards``, the original's walk): a fast wait an added wait made
    is the edit's own. A pair the original's reach does not wholly hold is accepted only while the edit
    leaves the program's control flow as it was, the waiver's test (_unproven_floor_pairs). ``pins`` asks
    for one refill of a tier that rewrites compiler rows, when only the fill's own words declined a pair:
    the pairs' rows, pinned, keep the compiler's."""
    from rsi_core import pristine_waiver as _pw
    pristine_his = [w >> 64 for w in pristine_words]
    orig = _text._sched_texts(pristine_words)
    reach = _sched._kept_reach(orig, texts, origins, cache)
    flow = []

    def key(h, prog):
        def pc(r):
            return prog.pcs[r] if r is not None and 0 <= r < len(prog.pcs) else None
        j, i = _accept_rows(h)
        return (h.rule, h.kind, getattr(h, "reg", "") or "", None if j < 0 else pc(j), pc(i))
    carried = {key(h, pristine) for h in pristine_hazards}
    # a pair's verdict reads only its rows, ``fixed_latency``, the two programs and the words, so the
    # tier's other records of the same pair (one per rule and register: s1's 709 named 356 pairs) take
    # the first one's, unless a register reading failed while it was found (pristine_waiver.failed_readings)
    verdicts: dict = {}

    def accept(j, i, bounded):
        got = verdicts.get((j, i, bounded))
        if got is None:
            failed = _pw.failed_readings(edited, pristine)
            got = _pw.accept_pair(j, i, edited, pristine, filled, pristine_his, fixed_latency=bounded)
            if _pw.failed_readings(edited, pristine) == failed:
                verdicts[(j, i, bounded)] = got
        return got

    def judge(h):
        toks = (getattr(h, "note", None) or "").split(",")
        if h.rule not in (_pw.FLOOR, "keep-barrier"):
            if "unsb-overflow" in toks and (h.rule == "S1" or "held" in toks):
                return _pw.Verdict(False, "an overflow summary of a held read or of unscoreboarded writes "
                                          "names only its newest folded row, so the others' rows cannot be judged")
            if key(h, edited) not in carried:
                return _pw.Verdict(False, "the original program carries no such record, so it is the edit's "
                                          "own and not the compiler's (a wait the fill added inside its "
                                          "setter's window makes one)")
        j, i = _accept_rows(h)
        # the arch's floor tables bound a floor pair's window, and an unscoreboarded read's whose floor
        # the verifier found met, unless the arch queues that read past its floor; a held source's, and
        # any other record's, nothing bounds
        bounded = h.rule == _pw.FLOOR or (h.rule == "S4" and "floor-met" in toks and "held" not in toks
                                          and not _queued_read(arch, edited.texts[j]))
        v = accept(j, i, bounded)
        # an edit of marker regions alone reached nothing the original did not (its regions' own
        # branches are all it removed)
        if "pcs" not in v.detail or v.detail.get("marker_only") \
                or all(pc // 16 in reach for pc in v.detail["pcs"]):
            return v
        if not flow:
            flow.append(_sched._control_flow_change(orig, texts, addrs, origins, arch, engine=engine))
        if flow[0] is None:
            return v
        from sass_sched import cfg as _scfg
        return _pw.Verdict(False, _scfg.control_flow_refusal(flow[0]))
    judged = [(h, judge(h)) for h, _v in refused]
    declined = [x for x in judged if not x[1].waivable]
    accepted = [x for x in judged if x[1].waivable]
    # JSON's shape, as the refusal record carries it to the explain step
    extra = {"accepting": True, "accepted": len(accepted), "accepted_pairs": [
        list(p) for p in sorted({(v.detail["producer"], v.detail["consumer"]) for _h, v in accepted})]}
    if declined and all(v.detail.get("rewritten") for _h, v in declined):
        extra["pins"] = sorted({int(k) for _h, v in judged for k in v.detail.get("rows") or ()})
    return declined, waived + accepted, extra


def _scoreboard_hazards(fl, rest, haz):
    mine = list(fl)
    for inf in rest:
        hit = [h for h in haz
               if h.i == inf.i and h.j == inf.j and h.reg == inf.reg
               and inf.note == "uncovered scoreboard dep (verify_barriers "
                               "%s): %s" % (h.rule, h.note)]
        if not hit:
            return None
        mine.extend(hit)
    return mine


# the sched_waived note's words for a floor pair the reach cannot prove (_unproven_floor_pairs):
# its tier failed with the pair standing, which it may not raise or could not raise to the law
UNPROVEN_REACH_NOTE = ("kept as main does: the scheduler could not prove the window is NVIDIA's own, "
                       "and the failed tier left it below the law")


def _unproven_floor_pairs(waived, r, texts, addrs, origins, pristine_words, *, arch,
                          engine=None, cache=None) -> dict:
    """{waiver key: {"law", "producer", "consumer", "flow_change"}} of the waived floor pairs whose
    window, the original's rows from the producer through the consumer, the original's reach does
    not wholly hold (sched._original_reach, the fill reference's), as the vouch asks of a window
    only the looser walks hold: a pair past a call or a trap the reach cannot see past, or across
    one. The narrow form of the reach rule keeps such a pair at NVIDIA's spacing, as main
    does, only while the edit leaves the program's control flow as it was: "flow_change" is None
    then, else what the edit changed or may have changed (sched._control_flow_change, the vouch's
    own test, asked through ``engine``, the fill's sass_sched engine, so it reads the rows as the
    vouch does), and _waive_pristine
    refuses the tier with it (CFG.md "Rows the reach cannot prove"). The test reads the whole
    program, so a row the edit inserted in the pair's window changes nothing while it is on the
    test's list of rows known not to feed control flow, writes no register a control input is
    computed from, and the program has no control row that takes its landing from a register.
    "law" is the largest floor among the tier's records on the pair."""
    from rsi_core import pristine_waiver as _pw
    floors = [(h, v) for h, v in waived if h.rule == _pw.FLOOR and "key" in (v.detail or {})]
    if not floors:
        return {}
    orig = _text._sched_texts(pristine_words)
    reach = _sched._kept_reach(orig, texts, origins, cache)
    flow = []
    out = {}
    for h, v in floors:
        pcj, pci = v.detail["key"][3:5]
        if pcj is None:
            continue
        # the pair's window, the original's rows from its producer through its consumer: the vouch
        # asks rule (b)'s test of a window the reach does not wholly hold, a pair across a trap
        # among them, and so does the waiver
        lo, hi = sorted((pcj // 16, pcj // 16 if pci is None else pci // 16))
        if all(q in reach for q in range(lo, hi + 1)):
            continue
        if not flow:
            flow.append(_sched._control_flow_change(orig, texts, addrs, origins, arch,
                                                    engine=engine))
        laws = [x.floor for x in getattr(r, "infeasibilities", None) or ()
                if x.i == h.j and x.j == h.i and getattr(x, "floor", None) is not None]
        key = tuple(v.detail["key"])
        prev = out.get(key) or {"law": None}
        if prev["law"] is not None:
            laws.append(prev["law"])
        out[key] = {"law": max(laws, default=None), "producer": h.j, "consumer": h.i,
                    "flow_change": flow[0]}
    return out


def _note_accepted(name, accepted, r, *, label, sink) -> None:
    """Say which pairs ship on the compiler's authority: the ``sched_accepted`` note, one entry per
    pair (the rows, the registers, the spacing and the floor its records name). ``sink["accepted"]``
    takes the original addresses of every path row, for the check of the words that ship."""
    by_pair: dict = {}
    for h, v in accepted:
        pair = by_pair.setdefault((v.detail["producer"], v.detail["consumer"]), {
            "producer": v.detail["producer"], "consumer": v.detail["consumer"],
            "producer_pc": v.detail["producer_pc"], "consumer_pc": v.detail["consumer_pc"],
            "rules": set(), "regs": set(), "spacing": None, "floor": None})
        pair["rules"].add(str(h.kind or h.rule))
        if getattr(h, "reg", ""):
            pair["regs"].add(h.reg)
        for inf in getattr(r, "infeasibilities", None) or ():
            if (inf.i, inf.j) == (v.detail["producer"], v.detail["consumer"]) and inf.floor is not None:
                if inf.reg:
                    pair["regs"].add(inf.reg)
                pair["spacing"] = inf.achieved
                pair["floor"] = max(inf.floor, pair["floor"] or 0)
    pairs = [{**p, "rules": sorted(p["rules"]), "regs": sorted(p["regs"])}
             for _key, p in sorted(by_pair.items())]
    tier = name.replace("+additive", "")
    _session.note_append("sched_accepted", {"label": label, "kernel": _sched._label_kernel(label),
                                            "tier": tier, "pairs": pairs})
    _session.emit("sched-accepted: " + json.dumps({"tier": tier, "pairs": pairs}, sort_keys=True))
    if sink is not None:
        sink["accepted"] = sorted(set(sink.get("accepted") or ()) | {
            pc for _h, v in accepted for pc in v.detail["pcs"]})
        # the shipped-words walk excuses a record of the same rule on the same rows, and no other
        sink["accepted_pairs"] = sorted(set(sink.get("accepted_pairs") or ()) | {
            (h.rule, v.detail["producer_pc"], v.detail["consumer_pc"]) for h, v in accepted}, key=str)


def _note_waived(name, waived, *, label, sink, unproven=None, arch=None) -> None:
    pairs, seen = [], set()
    for h, v in waived:
        # a repair and a verify record of one pair are one; the copy's twin is another
        twin = bool(v.detail.get("copy"))
        if (v.detail["key"], twin) in seen:
            continue
        seen.add((v.detail["key"], twin))
        rule, base, reg, pcj, pci = v.detail["key"]
        trusted = v.detail.get("sched_liveness_rows") or ()
        pairs.append({"rule": rule, "kind": base, "reg": reg,
                      "producer_pc": pcj, "consumer_pc": pci,
                      "spacing": v.detail["spacing"],
                      "pristine_spacing": v.detail["pristine_spacing"],
                      "inserted_rows": v.detail["inserted_rows"],
                      **({"copy": True} if twin else {}),
                      **({"case": _sched.UNPROVEN_REACH,
                          "law": unproven[tuple(v.detail["key"])]["law"],
                          "arch": arch, "note": UNPROVEN_REACH_NOTE}
                         if unproven and tuple(v.detail["key"]) in unproven else {}),
                      # the waiver took the scheduler's liveness on trust: say so, in its words
                      **({"sched_liveness_rows": len(trusted), "why": v.why} if trusted else {})})
    # an additive result reports the tier every reader knows (minimal-pin), and says it was additive
    additive = "+additive" in name
    tier = name.replace("+additive", "")
    extra = {"additive": True} if additive else {}
    _session.note_append("sched_waived", {
        "label": label, "kernel": _sched._label_kernel(label), "tier": tier,
        "pairs": pairs, **extra})
    _session.emit("sched-waived: " + json.dumps({"tier": tier, "pairs": pairs, **extra},
                                                sort_keys=True))
    if sink is not None:
        got = sink.setdefault("keys", [])
        for _h, v in waived:
            # twins are rechecked on the copy image
            into = sink.setdefault("copy_keys", []) if v.detail.get("copy") else got
            if tuple(v.detail["key"]) not in into:
                into.append(tuple(v.detail["key"]))


# FORCE ships only the barrier walk's verdict on one pair of rows, which the fill's gates give
# after it solved every free stall: a "scoreboard" record (sched_constraints.scoreboard_record) whose
# walk rule is S1 to S7. Any other record keeps a result out, because it names one row (an encoding,
# a pin plan), or a wait the scheduler does not check (wait_keep's keep-* refusals), or comes from a
# check that refuses before the fill solves anything: sass_sched's fill_partial then returns the
# input's stalls, so ktime's own rows would ship at the stall ktime emitted them with (a foreign-wait
# record, a keep-transfer). An overflow summary (token "unsb-overflow")
# names only the newest of the writes it folds, so the others, which may be ktime's, are judged by no
# one: it never ships either, as the waiver's accept rule never accepts one.
# A record without its walk fields is refused.
_FORCEABLE_WALK_RULES = frozenset(("S1", "S2", "S3", "S4", "S5", "S6", "S7"))

# FORCE also ships one record of a single row, and only on rows of the forms named here: the
# barrier walk's S5 missing-readb, a row that reads its sources late with no read barrier, on an
# mbarrier init (SYNCS.EXCH.64 with no destination), a tcgen05.cp (UTCCP, every shape of it), and
# since the reported case a tcgen05.mma (UTCQMMA, UTCOMMA or UTCHMMA) or a tcgen05.commit (UTCBAR).
# ptxas leaves such rows readb-less and interleaves its own uniform address arithmetic among a
# kernel's inits. That breaks the run of inits the pristine waiver judges, and the waiver judges no
# UTCCP, UTCQMMA, UTCOMMA or UTCBAR at all and a UTCHMMA only in a run of them, so no tier proved a
# large tcgen05 kernel and no capture of it could be built. A
# record ships only when its row is the compiler's, with the original program's text, a row the
# fill was not asked to rewrite, whose word is the original's but for a longer stall or more waits,
# with no read barrier in it, so the uninstrumented kernel carries the same record. The walk names
# no overwriter for such a row, so a row ktime inserted that writes a register the row reads late
# would leave only this record, on the compiler's row: a record ships only when no row ktime
# inserted may overwrite one before the compiler's own next write of it (``late_read_check``).
# Every other record of one row still refuses.
_FORCEABLE_ONE_ROW = frozenset((("S5", "missing-readb"),))
#: the forms of one row force ships, past a row's guard: an mbarrier init, which is a SYNCS.EXCH.64
#: whose destination is URZ (the barrier walk reads an init so: barrier_rules.syncs_init_address),
#: and every shape of UTCCP, UTCQMMA, UTCOMMA, UTCHMMA and UTCBAR. A SYNCS.EXCH.64 that
#: returns a value is no init, and USYNCS and UTCIMMA are not named
_FORCEABLE_ONE_ROW_FORM = re.compile(
    r"^\s*(?:@!?U?P[0-7T]\s+)?(?:SYNCS\.EXCH\.64\s+URZ\s*,|(?:UTCCP|UTCQMMA|UTCOMMA|UTCHMMA|UTCBAR)[.\s])")

#: what force needs to judge a record of one row: the fill's program (``texts``) and its input high
#: words (``his``), the rows the fill was asked to rewrite (``free``), the original's program as
#: ``sched._ptxas_of`` gives it (``ptxas``: texts, high words, addresses, and each row's original
#: row or None) and ``late_why`` (``late_read_check``)
OneRowContext = namedtuple("OneRowContext", "texts his free ptxas late_why")


def late_read_check(texts, his, addrs, origins, pristine_words, *, arch):
    """``why(row)``: why a row ktime inserted may overwrite a register ``row`` reads late, on a path
    from it before the compiler's own next write of it, or why that cannot be judged, or None when
    every row that may do so is the compiler's. The walk is the accept rule's
    (``pristine_waiver.late_read_overwriters``), on the fill's program read once as
    ``recheck_waived`` reads it (``waiver_programs`` with no engine), with no jump-table landings of
    its own, so a transfer that reading cannot resolve keeps out a record whose walk reaches it. A
    program it cannot read answers so for every row, and a walk that fails answers so for its row,
    so force declines and never raises. Each row is walked once."""
    from rsi_core import pristine_waiver as _pw
    prog: list = []
    answers: dict = {}

    def why(row):
        if row not in answers:
            answers[row] = walk(row)
        return answers[row]

    def walk(row):
        if not prog:
            try:
                prog.append(waiver_programs(None, arch, list(texts), list(his), list(origins),
                                            pristine_words, list(addrs), resolve=True,
                                            hazards=False)[0])
            except Exception as e:  # noqa: BLE001 - judge nothing
                prog.append(e)
        if isinstance(prog[0], Exception):
            return f"the program cannot be read ({type(prog[0]).__name__})"
        try:
            return _pw.late_read_overwriters(prog[0], row)[1]
        except Exception as e:  # noqa: BLE001 - judge nothing
            return f"the walk from row {row} failed ({type(e).__name__})"
    return why


def _one_row_forceable(inf, ctx, shipped) -> bool:
    """Whether force ships the record ``inf`` of one row: the walk's rule and kind are in
    ``_FORCEABLE_ONE_ROW``, and the row is of a form ``_FORCEABLE_ONE_ROW_FORM`` names, with the
    original's text, not in ``ctx.free``, with the original's word but for a longer stall or more
    waits in ``shipped()`` (the result's high words, or None), no read barrier in the original's
    word, and no row ktime inserted that may overwrite what it reads late (``ctx.late_why``).
    Without ``ctx`` nothing ships. A freed row is kept out because ``sched._PendingFill.
    filled_words`` may still change its yield after the words checked here are packed; on a kept
    row it only restores the compiler's own wait masks. A row that a
    dead-run fold marked JUNCTION may still have its stall lowered after this check, by plan.py's
    ``_settle_junctions``, so the check does not cover such a row."""
    if (getattr(inf, "walk_rule", None), getattr(inf, "walk_kind", None)) not in _FORCEABLE_ONE_ROW:
        return False
    if ctx is None or ctx.texts is None or ctx.free is None or ctx.ptxas is None \
            or ctx.late_why is None or inf.j != -1 or not 0 <= inf.i < len(ctx.texts) \
            or inf.i in ctx.free:
        return False
    orig_texts, orig_his, _addrs, rows = ctx.ptxas
    p = rows[inf.i] if inf.i < len(rows) else None
    if p is None or p >= len(orig_texts) or orig_texts[p].strip() != ctx.texts[inf.i].strip():
        return False
    if not _FORCEABLE_ONE_ROW_FORM.match(ctx.texts[inf.i]):
        return False
    from rsi_core import ctrl as _c
    if _c.get(orig_his[p], "rbar", hi=True) != _c.BARRIER_NONE:
        return False
    words = shipped()
    if words is None or inf.i >= len(words) or not _c.only_waits_longer(words[inf.i], orig_his[p]):
        return False
    return ctx.late_why(inf.i) is None


def _why_not_forced(inf, origins, ctx=None, shipped=lambda: None) -> str | None:
    """Why force does not ship the record ``inf``, in words a person reads in ktime's refusal (as
    the end of "force ships ... and here ..."), or None when it does. ``ctx`` (a ``OneRowContext``)
    and ``shipped`` let a record of one row ship by name (``_one_row_forceable``)."""
    walk = getattr(inf, "walk_rule", None)
    if inf.rule == "scoreboard" and walk is None:
        return "the scheduler's scoreboard record carries no barrier walk rule to judge it by"
    if inf.rule != "scoreboard":
        # one sentence for every other rule: a pin plan, an encoding, a check made before any
        # stall is scheduled, a wait the scheduler does not check, a timing record made after the
        # solve (guard, raw, alloc-drain), and rules not yet known
        return (f"the scheduler's {inf.rule!r} record is not the barrier walk's verdict on a pair "
                "of rows or on a single SYNCS.EXCH.64, UTCCP, UTCQMMA, UTCOMMA, UTCHMMA or UTCBAR "
                "row, which are the only records force ships")
    if "unsb-overflow" in (getattr(inf, "walk_tokens", None) or ()):
        return ("the barrier walk folded several writes into one summary record, which names only "
                "the newest of them, so the others, which may be rows ktime inserted, would ship "
                "judged by no one")
    if walk not in _FORCEABLE_WALK_RULES:
        return f"the hazard is the barrier walk's rule {walk}, and force ships only rules S1 to S7"
    if inf.j == -1 and 0 <= inf.i < len(origins) and origins[inf.i] not in ("new", None) \
            and _one_row_forceable(inf, ctx, shipped):
        return None
    if inf.i < 0 or inf.j < 0 or inf.i == inf.j:
        return "the scheduler's record names one row, not a pair"
    if inf.i >= len(origins) or inf.j >= len(origins):
        return "the scheduler's record names a row the program does not have"
    if "new" in (origins[inf.i], origins[inf.j]):
        return ("one of the pair's rows is a row ktime inserted, and ktime's clock rows must be "
                "proven, so they never corrupt what they measure")
    if None in (origins[inf.i], origins[inf.j]):
        return "one of the pair's rows has no recorded origin, so it cannot be judged the compiler's"
    return None


def _shipped_of(r, his):
    """``shipped()`` for ``_why_not_forced``: the failed result ``r``'s high words packed on ``his``
    by the call ``sched._PendingFill.filled_words`` makes on the result force ships, once, or None
    when there are no words or they do not pack. That call passes no ``allow_hazards``, which
    sass_sched's PartialFillResult.packed_his does not take, and which the scheduler's guide keeps
    for study."""
    got: list = []

    def shipped():
        if not got:
            try:
                got.append(None if his is None else r.packed_his(his))
            except Exception:  # noqa: BLE001 - no words, so nothing of one row ships
                got.append(None)
        return got[0]
    return shipped


def force_scan(failed, *, origins, one_row=None):
    """``(forced, why)``: ``forced`` is ``force_tier``'s answer; when it is None, ``why`` says in
    plain words why nothing ships (the first minimal-pin result's first record force declines).
    ``one_row`` (a ``OneRowContext``) lets a record of one row of a named form ship
    (``_one_row_forceable``); it names its row as both pcs."""
    why = None
    for name, r in failed:
        if name.split("+")[0] != "minimal-pin":
            continue
        if r.pin_violations:
            why = why or "the fill's answer changes the control word of a pinned row"
            continue
        if not r.infeasibilities:
            why = why or "the scheduler's refusal carries no record of a pair to judge"
            continue
        shipped = _shipped_of(r, None if one_row is None else one_row.his)
        pairs = []
        for inf in r.infeasibilities:
            declined = _why_not_forced(inf, origins, one_row, shipped)
            if declined is not None:
                why = why or declined
                break
            pairs.append({"rule": inf.rule, "i": inf.i, "j": inf.j, "origin_i": origins[inf.i],
                          "origin_j": origins[inf.j if inf.j >= 0 else inf.i],
                          "reg": getattr(inf, "reg", None),
                          "note": str(getattr(inf, "note", "") or "")})
        else:
            # each record also carries the barrier walk's own fields, by which ktime's restore
            # knows the record again when its recheck finds it; every record above came
            # from one of r's records, in order
            return (r, name, [dict(p, walk_rule=inf.walk_rule,
                                   walk_kind=getattr(inf, "walk_kind", None),
                                   walk_tokens=list(getattr(inf, "walk_tokens", None) or ()))
                              for p, inf in zip(pairs, r.infeasibilities)]), None
    return None, why or "no tier at the minimal pin failed with records force could judge"


def force_tier(failed, *, origins, one_row=None):
    """``(result, name, pairs)`` of the first failed minimal-pin result in ``failed`` (the fill's
    ``(name, result)`` list, reference attempts first) whose every blocker is the barrier walk's
    record of a pair of two of the compiler's own rows, or of one compiler row of a named form
    (``_why_not_forced``), or None. A row ktime inserted (origin "new") on a pair, any other record
    of one row, a record of another rule, a pin violation or a failure with no record keeps the
    result out. ``pairs`` holds one record per blocker ({"rule", "i", "j", "origin_i", "origin_j",
    "reg", "note"}; a record of one row has j -1 and its row's pc as both origins), which the forced
    build ships unproven (sched._PendingFill.force, ``--sched-force-unproven``)."""
    return force_scan(failed, origins=origins, one_row=one_row)[0]


from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
