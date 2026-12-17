"""Read chosen output buffers when a launch's watchdog fires.

A ``run_cubin@1`` item may carry ``"salvage": {"outputs": [i, ...], "snapshots": n, "interval_s":
t}``. When a launch passes ``eval_timeout_s`` the item still fails, but its error envelope carries
those outputs read ``live`` (n reads, t s apart, while the kernel still runs: words that change
belong to progressing warps, words that stay to waiting ones) and ``after_kill`` (the final bytes).
With ``"on_error": true`` a failed request (a launch fault) also gets one final ``after_error``
read; opt-in, so a fault is never labelled a hang.

This works because the parent owns every arena: ``dev.KernelSession`` creates it with
``cuMemCreate`` in this process and sends the worker an fd, so the worker's death unmaps only
its own mapping. On the B300 a parent-side copy of a buffer a kernel spins on took 0.01-0.07 ms
and saw its progress, and the bytes survived SIGKILL and CUDA error 700. The reads run in the
session's timeout handler (``_fire_hang_hook``) around ``_stop_worker(force=True)``, while the
arenas are mapped. The worker's own deadline sits ``worker_extra_s`` later, so the parent fires
first (with equal deadlines every live read saw the kernel gone). Entries are encoded like
``result.outputs[i]`` plus ``index``."""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

# Salvage keys a payload may carry; anything else is refused.
SALVAGE_KEYS = frozenset({"outputs", "snapshots", "interval_s", "on_error"})
SALVAGE_MAX_SNAPSHOTS = 8
SALVAGE_DEFAULT_SNAPSHOTS = 2
SALVAGE_DEFAULT_INTERVAL_S = 0.25
SALVAGE_MIN_INTERVAL_S = 0.01
SALVAGE_MAX_INTERVAL_S = 2.0
# For an output whose own return mode sends no bytes: large ones to the volume, small inline.
SALVAGE_NONE_RETURN = {"mode": "volume", "inline_up_to": 1 << 20}
KIND = "run_cubin_salvage@1"
# How long past the live reads the worker's deadline waits.
WORKER_MARGIN_S = 1.0
# The copy rate the worker's deadline budgets for (pessimistic; pageable copies
# on the B300 run several GB/s).
COPY_BYTES_PER_S = 1e9
# Host memory one hang's reads may hold before encoding; past it the live reads are cut (the
# final read is always taken).
MAX_HOST_BYTES = 2 << 30


def normalize_salvage(spec: Any, *, n_outputs: int,
                      label: str = "payload.salvage") -> Optional[dict]:
    """The validated spec, or None: ``outputs`` (indices or "all"), ``snapshots`` (0..8, default
    2), ``interval_s`` (0.01..2.0, default 0.25), ``on_error`` (default false)."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"{label} must be a dict {{outputs?, snapshots?, "
                         f"interval_s?}}")
    unknown = sorted(k for k in spec if k not in SALVAGE_KEYS)
    if unknown:
        raise ValueError(f"{label}: unknown keys {unknown}; the keys are "
                         f"{sorted(SALVAGE_KEYS)}")
    outs = spec.get("outputs", "all")
    if outs == "all":
        outs = list(range(int(n_outputs)))
    if (not isinstance(outs, list) or not outs
            or not all(isinstance(i, int) and not isinstance(i, bool)
                       for i in outs)):
        raise ValueError(f"{label}.outputs must be \"all\" or a non-empty "
                         f"list of output indices")
    bad = [i for i in outs if not 0 <= i < int(n_outputs)]
    if bad:
        raise ValueError(f"{label}.outputs names {bad}: the item has "
                         f"{n_outputs} outputs")
    if len(set(outs)) != len(outs):
        raise ValueError(f"{label}.outputs repeats an index: {outs}")
    snaps = spec.get("snapshots", SALVAGE_DEFAULT_SNAPSHOTS)
    if (isinstance(snaps, bool) or not isinstance(snaps, int)
            or not 0 <= snaps <= SALVAGE_MAX_SNAPSHOTS):
        raise ValueError(f"{label}.snapshots must be an int in "
                         f"0..{SALVAGE_MAX_SNAPSHOTS}")
    interval = spec.get("interval_s", SALVAGE_DEFAULT_INTERVAL_S)
    if isinstance(interval, bool) or not isinstance(interval, (int, float)):
        raise ValueError(f"{label}.interval_s must be a number")
    interval = float(interval)
    if not SALVAGE_MIN_INTERVAL_S <= interval <= SALVAGE_MAX_INTERVAL_S:
        raise ValueError(f"{label}.interval_s must be in "
                         f"{SALVAGE_MIN_INTERVAL_S}..{SALVAGE_MAX_INTERVAL_S} s")
    on_error = spec.get("on_error", False)
    if not isinstance(on_error, bool):
        raise ValueError(f"{label}.on_error must be true or false")
    return {"outputs": list(outs), "snapshots": snaps, "interval_s": interval,
            "on_error": on_error}


def _salvage_return(output: dict, nbytes: int) -> dict:
    """The output's own return spec, unless it sends no bytes; then the whole buffer through the
    volume spec (the default 16 MiB prefix would cut off a packed member past it)."""
    ret = dict(output.get("return") or {"mode": "inline"})
    if ret.get("mode") == "none":
        ret = dict(SALVAGE_NONE_RETURN, max_bytes=max(1, int(nbytes)))
    return ret


class HangSalvage:
    """The hook ``dev.KernelSession`` calls at its watchdog (``before_kill``, ``after_kill``) and
    after a failed request (``after_error``, only with ``on_error``). Never raises: failed reads go
    to ``errors``.

    A live read only copies to host: encoding could outlast the worker's margin, so everything
    is encoded after the kill, the final read first so it claims the inline budget. The final
    read uses the output's own return spec; a live read past the inline budget or the item's
    ``wire_cap`` goes to the volume, else rides as its sha256 alone."""

    def __init__(self, spec: dict, outputs_norm: list, views: dict,
                 torch, encode: Callable, wire_cap: Optional[int] = None):
        self.spec = dict(spec)
        self._outputs = outputs_norm
        self._views = dict(views)            # output index -> tensor
        self._torch = torch
        self._encode = encode
        self._wire_cap = wire_cap
        self._t0 = time.monotonic()
        self._raw: list = []                 # (phase, t_s, {index: host copy})
        self._encoded = False
        self.snapshots: list = []
        self.errors: list = []
        self.notes: list = []
        self.timeout_s: Optional[float] = None
        # "watchdog" (reads bracket the kill) or "error" (one read after a failed request).
        self.trigger = "watchdog"
        self.error: Optional[str] = None
        self.fired = False
        self._bytes = sum(_nbytes(v) for v in self._views.values())
        fit = (MAX_HOST_BYTES // self._bytes - 1) if self._bytes else self.spec["snapshots"]
        if fit < self.spec["snapshots"]:
            keep = max(0, int(fit))
            self.notes.append(
                f"{self.spec['snapshots']} live reads of {self._bytes} bytes "
                f"each would pass the {MAX_HOST_BYTES}-byte host budget; "
                f"{keep} kept")
            self.spec["snapshots"] = keep

    @property
    def worker_extra_s(self) -> float:
        """How far past the parent's watchdog the worker's deadline must sit: the live reads'
        spacing, their copies at 1 GB/s, and one second. The worker's deadline ends the
        kernel, so it must not fire first."""
        n = self.spec["snapshots"]
        return (n * self.spec["interval_s"] + WORKER_MARGIN_S
                + (n + 1) * self._bytes / COPY_BYTES_PER_S)

    def __call__(self, phase: str, *, timeout_s: Optional[float] = None,
                 error: Optional[str] = None) -> None:
        if phase == "after_error":
            # A failed request: one final read, only when asked, never on top of a watchdog's.
            if not self.spec.get("on_error") or self._encoded or self._raw:
                return
            self.fired = True
            self.trigger = "error"
            self.error = str(error) if error else None
            self._copy("after_error")
            self._encode_all()
            return
        self.fired = True
        if timeout_s is not None:
            self.timeout_s = float(timeout_s)
        if phase == "before_kill":
            # A dispatch its caller stopped waiting for sets the preempt event (a person's call at
            # its ceiling, a cancel): the reads it would take are for no one, so they stop.
            from ._worker_ipc import PREEMPT_EVENT
            preempt = PREEMPT_EVENT.get()
            for k in range(self.spec["snapshots"]):
                if k and preempt is None:
                    time.sleep(self.spec["interval_s"])
                elif k and preempt.wait(self.spec["interval_s"]):
                    self.errors.append(f"live reads stopped after {k}: the dispatch was stopped")
                    break
                self._copy("live")
        elif phase == "after_kill":
            self._copy("after_kill")
            self._encode_all()
        else:
            self.errors.append(f"unknown phase {phase!r}")

    def _copy(self, phase: str) -> None:
        t = round(time.monotonic() - self._t0, 4)
        try:
            host = {i: _host_copy(self._views[i]) for i in self.spec["outputs"]}
            self._raw.append((phase, t, host))
        except Exception as exc:                        # noqa: BLE001 — reported
            self.errors.append(f"{phase} at {t} s: {type(exc).__name__}: {exc}")

    def _encode_one(self, i: int, host, total: int, final: bool):
        """-> (entry, total): the output's own return spec, then for a live read past the inline
        budget the volume, then the sha256 alone."""
        first = _salvage_return(self._outputs[i], _nbytes(host))
        tries = [first]
        if not final:
            # The same bytes, never inline.
            vol = {k: v for k, v in first.items()
                   if k not in ("inline_up_to", "head_bytes")}
            vol["mode"] = "volume"
            if vol != first:
                tries.append(vol)
        last = None
        for ret in tries:
            wire = self._acct["wire"]
            try:
                entry, got = self._encode(
                    self._torch, host, ret, total_returned=total,
                    label=f"salvage.outputs[{i}]", acct=self._acct,
                    spec=self._outputs[i].get("spec"))
            except Exception as exc:                    # noqa: BLE001 — next form
                self._acct["wire"] = wire
                last = exc
                continue
            if (not final and self._wire_cap is not None
                    and self._acct["wire"] > self._wire_cap):
                # N+1 inline reads of one output would sink the result leg: take this one back.
                self._acct["wire"] = wire
                last = ValueError(f"a live read past the {self._wire_cap}-"
                                  f"character inline wire ceiling")
                continue
            return {"index": i, **entry}, got
        entry = {"index": i, "nbytes": _nbytes(host), "encoding": "none",
                 "returned_bytes": 0,
                 "omitted": f"{type(last).__name__}: {last}"}
        digest = _sha256(host)
        if digest is not None:
            entry["sha256"] = digest
        return entry, total

    def _encode_all(self) -> None:
        if self._encoded:
            return
        self._encoded = True
        self._acct = {"wire": 0, "trial": 0}
        total = 0
        # The final read claims the budget first.
        order = sorted(range(len(self._raw)),
                       key=lambda k: self._raw[k][0] not in ("after_kill", "after_error"))
        encoded = {}
        for k in order:
            phase, t, host = self._raw[k]
            outs = []
            for i in self.spec["outputs"]:
                if i not in host:
                    continue
                entry, total = self._encode_one(
                    i, host[i], total, final=phase in ("after_kill", "after_error"))
                outs.append(entry)
            encoded[k] = {"phase": phase, "t_s": t, "outputs": outs}
        self.snapshots = [encoded[k] for k in range(len(self._raw))]
        self._raw = []

    def result(self) -> dict:
        """The envelope's ``salvage`` block."""
        self._encode_all()
        out = {"kind": KIND, "trigger": self.trigger,
               "timeout_s": self.timeout_s,
               "outputs": list(self.spec["outputs"]),
               "snapshots": self.snapshots}
        if self.error:
            out["error"] = self.error
        if self.errors:
            out["errors"] = list(self.errors)
        if self.notes:
            out["notes"] = list(self.notes)
        return out


def _nbytes(view) -> int:
    """The bytes a read of ``view`` copies (0 when unknown: the read reports the failure)."""
    try:
        if hasattr(view, "numel") and hasattr(view, "element_size"):
            return int(view.numel()) * int(view.element_size())
        return len(bytes(view)) if view is not None else 0
    except Exception:                                   # noqa: BLE001
        return 0


def _host_copy(view):
    """A host copy of ``view`` now."""
    if hasattr(view, "detach") and hasattr(view, "to"):
        return view.detach().to("cpu", copy=True)
    return bytes(view)


def _sha256(host):
    import hashlib
    try:
        if hasattr(host, "numpy"):
            return hashlib.sha256(memoryview(host.contiguous().numpy()).cast("B")).hexdigest()
        return hashlib.sha256(bytes(host)).hexdigest()
    except Exception:                                   # noqa: BLE001
        return None


def arm(session, spec: Optional[dict], outputs_norm: list, out_specs,
        views, torch) -> Optional[HangSalvage]:
    """Hang ``spec``'s hook on ``session`` (None when no salvage was asked). It reads uint8
    views of the outputs (``_output_byte_views``), else ``views``, else the current outputs."""
    if spec is None:
        disarm(session)
        return None
    byte_views = getattr(session, "_output_byte_views", None)
    if callable(byte_views):
        chosen = byte_views(out_specs, spec["outputs"])
    else:
        seq = views if views is not None else session._current_outputs(out_specs)
        chosen = {i: seq[i] for i in spec["outputs"]}
    from .one_off_run import _MAX_INLINE_WIRE_BYTES, _output_return
    hook = HangSalvage(spec, outputs_norm, chosen, torch, _output_return,
                       wire_cap=_MAX_INLINE_WIRE_BYTES)
    session._hang_hook = hook
    return hook


def disarm(session) -> Optional[HangSalvage]:
    """Take the hook off ``session``; returns it (None when none was)."""
    if session is None:
        return None
    hook = getattr(session, "_hang_hook", None)
    try:
        session._hang_hook = None
    except Exception:                                   # noqa: BLE001
        pass
    return hook if isinstance(hook, HangSalvage) else None


def attach_to_exc(exc: BaseException, session) -> None:
    """Disarm ``session`` and stash a fired hook's block on ``exc`` for the error envelope."""
    hook = disarm(session)
    if hook is not None and hook.fired:
        try:
            exc._kbox_salvage = hook.result()
        except Exception:                               # noqa: BLE001
            pass
