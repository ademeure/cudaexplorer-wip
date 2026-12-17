"""Fair forks: a shared serve's ops fork speculations only while the box has cores for them.

The SASS editor's scheduler forks speculative children beside its own work (rsi_core.speculate), and a
speculating exact apply uses about 1.8 cores where a serial one uses 1. On a box without the cores, one
person's forks slow everyone else's ops: two 8,731-row exact applies on 2 cores took 31 s each with
forks and 24 s each without, and a person who did not fork took 30 s beside one who did.

So the serve keeps a gate record (``rsi_core.speculate.write_gate``) in a directory of its own under
``$TMPDIR/kscope-fork-gate-<uid>/`` (``rsi_core.pidreclaim``, so a dead serve's directory is removed
when the next one starts, and nothing under the workdir, which a hosted studio saves, ever holds it).
The record holds the CPU demand of the ops that hold a capacity slot (``FairGate.demand``, the CPUs each
op kind keeps busy at once, ``op_demand``), the CPUs those ops may use (``KSCOPE_FORK_CPUS``, else the
CPUs this process may run on) and the PSI file of the serve's CPU pressure. The serve rewrites it on
every take and give-back of a slot, and every ``REFRESH_S`` from one thread, and removes it at
shutdown. Waiters don't count, since they use no CPU.

Each op carries the record's path (``cfg.fork_gate``). ``op_worker.run_op_here`` holds it as a word for
the op (``applied``), and the workflow batches the op starts carry it as a plan field
(``rsi_core.speculate.carrier``). At every speculation fork the process reads the record, and the fork
starts only while the record is fresh (``LEASE_S``), ``FORK_CORES * demand <= cpus``, and the serve's CPU
pressure, where it reads, is under ``PRESSURE_MAX``. Anything else means no fork. That is always
correct, because a refused speculation runs serially and gives the same bytes. ``KSCOPE_FAIR_FORKS=0``
turns it off, so every op forks as it did before."""
from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import weakref
from typing import Optional, Tuple

from rsi_core import pidreclaim, proc, speculate


def enabled() -> bool:
    """Whether this serve gates its ops' forks (KSCOPE_FAIR_FORKS, on unless "0")."""
    return os.environ.get("KSCOPE_FAIR_FORKS", "1").strip() != "0"


def fork_cpus_word() -> Tuple[Optional[int], Optional[str]]:
    """``KSCOPE_FORK_CPUS``, the CPUs a serve's ops may use, as (count, None); (None, None) when it is
    unset; (None, why) when it is not a whole number of 1 or more, which refuses every fork."""
    raw = os.environ.get("KSCOPE_FORK_CPUS")
    if raw is None:
        return None, None
    if not re.fullmatch(r"\s*[0-9]+\s*", raw) or int(raw) < 1:
        return None, (f"KSCOPE_FORK_CPUS={raw!r} is not a whole number of CPUs (1 or more), so this "
                      "serve's ops fork no speculation")
    return int(raw), None


def op_demand(op_name: str, body=None) -> int:
    """The CPUs one ``op_name`` op keeps busy at once, the most its kind can: a ktime build its
    planning trials or shard builds, a ktime check its planning trials (``ktime.driver.workflow.
    cpu_demand``), a recompile its wave of compilers (``pipeline.COMPILE_WAVE_JOBS``), and so does every
    sweep save (``sweep_plan_edit`` with save), which may rebuild its kernel, and one for every other op (a
    SASS trace builds one workflow batch). It reads only the request: the dispatcher asks while it holds
    the request's lanes, so where a sweep save goes is never worked out here, as the front counts every
    save as a build too (admission.builds)."""
    if op_name == "ktime":
        from ..ktime.driver import workflow as _ktime_workflow
        from .op_table import _is_ktime_check
        return _ktime_workflow.cpu_demand(check=_is_ktime_check(op_name, body))
    if op_name == "sweep_plan_edit" and isinstance(body, dict) and body.get("save") is True:
        op_name = "recompile"
    if op_name == "recompile":
        from .. import pipeline
        return pipeline.COMPILE_WAVE_JOBS
    return 1


class ForkGate:
    """One serve's gate record. ``publish`` is its FairGate's ``on_change``, and ``start``'s thread
    calls it every REFRESH_S as well, so the last write always holds the demand now and a fresh stamp."""

    def __init__(self) -> None:
        self._dir = pidreclaim.make("kscope-fork-gate", flat_prefix="kscope-fork-gate-")
        self.path = os.path.join(self._dir, "gate.json")
        self.slots = None                       # the FairGate, set once it exists
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # read once: a serve's environment and cgroup do not change while it runs
        self._cpus, self._refused = fork_cpus_word()
        self._pressure = proc.cpu_pressure_path()

    def start(self) -> None:
        """Write the first record and keep rewriting it until ``close``."""
        said = self._publish_saying(None)
        ref, stop = weakref.ref(self), self._stop

        def _refresh(said) -> None:
            # holds the gate only while it writes, so a serve nobody closed still goes away
            while not stop.wait(speculate.REFRESH_S):
                gate = ref()
                if gate is None:
                    return
                said = gate._publish_saying(said)
                del gate
        thread = threading.Thread(target=_refresh, args=(said,), daemon=True, name="fork-gate")
        thread.start()
        # kept only once it runs, since close joins it: a serve whose start failed closes its gate, and a
        # join of a thread that never started would raise there in place of the start's own error
        self._thread = thread

    def _publish_saying(self, said: Optional[str]) -> Optional[str]:
        """``publish``, saying on stderr why it failed the first time it fails that way; -> the failure
        now said (None: it wrote). A write that raises is tried again at the next refresh, since a
        lease nobody renews means no forks."""
        try:
            self.publish()
            return None
        except Exception as exc:                # noqa: BLE001 - the lease runs out meanwhile
            why = f"{type(exc).__name__}: {exc}"
            if why != said:
                print(f"[serve] fork gate {self.path}: the record could not be written ({why}), so "
                      "the ops fork no speculation until it is", file=sys.stderr, flush=True)
            return why

    def publish(self) -> None:
        """Rewrite the record with the demand held now. A write that fails removes the old record when
        it can, and otherwise leaves it to run out its lease, so readers say no within LEASE_S; the
        failure then raises to the caller."""
        slots = self.slots
        if slots is None:
            return
        with self._lock:
            if self._stop.is_set():
                return                          # closed: the record is gone and stays gone
            try:
                cpus = (self._cpus if self._cpus is not None or self._refused is not None
                        else proc.effective_cpu_count())
                speculate.write_gate(self.path, slots.demand(), cpus, pressure=self._pressure,
                                     refused=self._refused)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(self.path)
                raise

    def close(self) -> None:
        """Stop rewriting the record and remove it: the serve is going, so its ops' forks say no."""
        self._stop.set()
        with self._lock:
            for gone in (lambda: os.unlink(self.path), lambda: os.rmdir(self._dir)):
                with contextlib.suppress(OSError):
                    gone()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(5.0)


def op_gate(srv) -> Optional[str]:
    """The gate file an op of the serve ``srv`` carries, or None when it does not gate forks."""
    gate = getattr(srv, "_fork_gate", None)
    return gate.path if gate is not None else None


@contextlib.contextmanager
def applied(cfg):
    """Hold ``cfg``'s gate file as a word on this process's forks for one op. No gate (a test
    config) leaves forks as they were."""
    path = getattr(cfg, "fork_gate", None)
    if not path:
        yield
        return
    with speculate.allow(None, speculate.gate_admit(path)):
        yield
