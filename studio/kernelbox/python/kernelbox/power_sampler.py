"""``benchmark.power``: GPU power during a run_cubin@1 item's timed launches, sampled on its
own thread (docs/BENCH_POWER.md). On by default (``"raw"`` adds the readings); the server's
``KBOX_POWER_SAMPLES=0`` turns it off.

NVML: the driver buffers board power every 20 ms (``nvmlDeviceGetSamples``), each sample about
a 30 ms average, the fastest source. GetPowerUsage, the SM clock and event reasons cost 1-2 us;
on a Modal RTX PRO 6000 all three change on one 100 ms tick, the clock and the reasons at only
some ticks (step responses, docs/BENCH_POWER.md). ``POWER_INSTANT`` and energy cost 2.6-11 ms
and are never read during launches. A daemon
thread polls the cheap reads every :data:`POLL_S` within :data:`MAX_DUTY` and drains the
buffer; energy is read at the window edges. Nothing reports power the window did not
produce: statistics start at the first in-window change, readings are time-weighted, and
``note`` says when data was too thin."""
from __future__ import annotations

import base64
import json
import math
import threading
import time
import zlib

# The request's words have one home, kerneltools.power, and the raw series' decoders one,
# kerneltools.phased, because KernelScope validates and decodes with them too. They are bound here
# under the names KernelBox has always used (CAPABILITY: a client sends the request key only to a
# server that lists it; the NOT_HONOURED notes: written by the router when a worker sent no echo).
from kerneltools.phased import (  # noqa: F401  (re-exported)
    ARTIFACT_KIND, QUIET_REASONS, RAW_KIND_V1, RAW_KIND_V2, decode_raw)
from kerneltools.power import (  # noqa: F401  (re-exported)
    CAPABILITY, NOT_HONOURED, RAW_NOT_HONOURED, RAW_VALUE, REQUEST_KEY, check_power)

RESULT_KEY = "power"
RAW_RESULT_KEY = "raw"
#: the MCP server setting (kernelbox.mcp.settings) and its variable
SETTING = "power_samples"
SETTING_ENV = "KBOX_POWER_SAMPLES"
RAW_KIND = RAW_KIND_V1
# Appended to an older worker's refusal of the key.
REFUSED_HINT = ("the GPU worker predates benchmark.power: redeploy it, or omit "
                "benchmark.power")
SERVER_OFF_HINT = ("this server's KBOX_POWER_SAMPLES=0 sends benchmark.power false "
                   "with every timed item that does not set it: unset it until the "
                   "worker is redeployed")

# The thread's poll period for the cheap reads: a tenth of GetPowerUsage's 100 ms between changes.
POLL_S = 0.01
# A poll that took t is followed by a wait of at least t * (1 / MAX_DUTY - 1).
MAX_DUTY = 0.1
#: the driver's power-sample buffer (~2.4 s deep) is drained this often
DRIVER_DRAIN_S = 1.0
# A stalled driver call must not hold a finished benchmark: its timings return, the report says so.
STOP_WAIT_S = 2.0
#: fewer readings than this inside the window give no mean_w / max_w
MIN_READINGS = 4
# Energy edges lag up to one ~100 ms refresh: within +-10% from 1 s, none below.
MIN_ENERGY_WINDOW_MS = 1000.0
# GetPowerUsage is a ~1 s average on Ampere (not GA100) and newer.
POLLED_AVERAGE_S = 1.0
MIN_BUSY = 0.5
# Past this, raw rows keep every k-th, as benchmark.samples.
MAX_ROWS = 20000
COLUMNS = ("t_us", "mw", "sm_mhz", "reasons")

#: NVML clocks-event reason bits and their names (nvml.h)
REASON_BITS = (
    (0x1, "gpu_idle"), (0x2, "applications_clocks"), (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"), (0x10, "sync_boost"), (0x20, "sw_thermal"),
    (0x40, "hw_thermal"), (0x80, "hw_power_brake"), (0x100, "display_clocks"),
)
# Reasons silent about the timed launches, left out of ``throttle`` (their one definition is
# kerneltools.phased's, which KernelScope's summaries read too).
_QUIET_REASONS = frozenset(QUIET_REASONS)

# Used when the binding lacks the constant.
_FI_TOTAL_ENERGY = 83
_TOTAL_POWER_SAMPLES = 0

# ── phased items ───────────────────
#: the raw series of a phased item
RAW_KIND_PHASED = RAW_KIND_V2
#: During a phased item's pre phase the driver buffer is drained, and the temperature read, this
#: often, because the settle rule judges the last 300 ms by both (§7.1, §13.5).
PRE_DRAIN_S = 0.1
PRE_TEMP_S = 0.1
#: the phases that drain and read the temperature that often: pre, and the idle baseline that
#: the first phased item in a container measures, which the settle rule judges the same way
FAST_PHASES = ("pre", "baseline")
#: the trailing completion times a phased raw body keeps at most, evenly decimated (Appendix A.3)
MAX_TRAILING = 4096
#: the readings a phased item's poll may add to today's three. None joins the poll by default:
#: each is read at phase edges only until M3 has measured its cost and passed its on-against-off
#: A/B (§7.1, §13.3), so a dev run names the ones to add.
POLL_EXTRAS = ("mem_mhz", "temp_c", "mem_temp_c", "pstate")
# the clocks-event time counters (cumulative ns) by reason, and the pynvml constant that names each
# field: only a constant the binding defines is read, so no field id is ever guessed
_COUNTER_FIELDS = (
    ("sw_power_cap", "NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP"),
    ("sync_boost", "NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST"),
    ("sw_thermal", "NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN"),
    ("hw_thermal", "NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN"),
    ("hw_power_brake", "NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN"),
)
# what each phased reading is read with, under the quantity names kerneltools.phased_stats uses
_PHASED_SOURCES = {"mem_mhz": "GetClockInfo(MEM)", "mem_temp_c": "FI_DEV_MEMORY_TEMP",
                   "pstate": "GetPerformanceState", "sm_mhz": "GetClockInfo(SM)",
                   "reasons": "GetCurrentClocksEventReasons"}


class PowerUnavailable(Exception):
    """No power reading can be taken here; the message says why."""


def off_status(bench: dict | None) -> dict | None:
    """``{"off": why}`` when this timed item must not be sampled, else None."""
    if isinstance(bench, dict) and bench.get(REQUEST_KEY) is False:
        return {"off": "benchmark.power is false"}
    return None


def wants_raw(bench: dict | None) -> bool:
    """Does this timed item ask for the readings themselves?"""
    return isinstance(bench, dict) and bench.get(REQUEST_KEY) == RAW_VALUE


def check_request(value, label: str = "benchmark.power") -> None:
    """Refuse anything but true, false or "raw" (0 or "off" is refused, not read as off)."""
    check_power(value, label)


def reason_names(bits: int) -> list:
    """The names of the clocks-event reason ``bits`` set (unknown bits as hex)."""
    names, known = [], 0
    for bit, name in REASON_BITS:
        known |= bit
        if bits & bit:
            names.append(name)
    rest = bits & ~known
    if rest:
        names.append(hex(rest))
    return names


def _not_found(nvml, exc: BaseException) -> bool:
    """Is ``exc`` NVML_ERROR_NOT_FOUND (no sample newer than asked)?"""
    code = getattr(nvml, "NVML_ERROR_NOT_FOUND", 6)
    return getattr(exc, "value", None) == code or type(exc).__name__ == "NVMLError_NotFound"


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


def _field_value(nvml, v):
    """One ``c_nvmlFieldValue_t``'s value, or None when it did not answer."""
    if int(getattr(v, "nvmlReturn", 1)) != 0:
        return None
    t = int(v.valueType)
    val = v.value
    if t == getattr(nvml, "NVML_VALUE_TYPE_UNSIGNED_INT", 1):
        return int(val.uiVal)
    if t == getattr(nvml, "NVML_VALUE_TYPE_UNSIGNED_LONG", 2):
        return int(val.ulVal)
    if t == getattr(nvml, "NVML_VALUE_TYPE_UNSIGNED_LONG_LONG", 3):
        return int(val.ullVal)
    if t == getattr(nvml, "NVML_VALUE_TYPE_SIGNED_LONG_LONG", 4):
        return int(val.sllVal)
    if t == getattr(nvml, "NVML_VALUE_TYPE_DOUBLE", 0):
        return int(round(float(val.dVal)))
    return None


# Per (nvml module, handle): the probe's energy call costs 2-11 ms, so once per board.
_PROBES: dict = {}
_PROBES_LOCK = threading.Lock()
_PROBE_STATE = ("sources", "_pu", "_clk", "_rs", "_energy", "_fi", "_drv", "_ph")


class _Reader:
    """NVML calls chosen once per board: ``poll()`` -> ``(mw, sm_mhz, reasons)``, ``energy()``
    -> mJ, ``driver(since_us)`` -> newer samples; ``sources`` names what answered."""

    def __init__(self, nvml, handle):
        self.nvml, self.h = nvml, handle
        key = (id(nvml), id(handle))
        with _PROBES_LOCK:
            hit = _PROBES.get(key)
        if hit is not None and hit[0] is nvml and hit[1] is handle:
            for name, value in hit[2].items():
                setattr(self, name, dict(value) if name == "sources" else value)
            if hit[3] is not None:
                raise PowerUnavailable(hit[3])
            return
        # A refusal is not cached: a board mid reset is probed again.
        self._probe(nvml, handle)
        self._remember(key, nvml, handle, None)

    def _remember(self, key, nvml, handle, refusal) -> None:
        state = {n: getattr(self, n, None) for n in _PROBE_STATE}
        state["sources"] = dict(self.sources)
        with _PROBES_LOCK:
            _PROBES[key] = (nvml, handle, state, refusal)

    def _probe(self, nvml, handle) -> None:
        self.sources = {}
        self._fi = None
        self._pu = self._clk = False
        self._rs = None
        try:
            nvml.nvmlDeviceGetPowerUsage(handle)
            self._pu = True
            self.sources["power"] = "GetPowerUsage"
        except Exception as e:                         # noqa: BLE001
            self.sources["power_error"] = _short(e)
        try:
            nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)
            self._clk = True
        except Exception:                              # noqa: BLE001 — optional
            pass
        for name in ("nvmlDeviceGetCurrentClocksEventReasons",
                     "nvmlDeviceGetCurrentClocksThrottleReasons"):
            fn = getattr(nvml, name, None)
            if fn is None:
                continue
            try:
                fn(handle)
                self._rs = fn
                break
            except Exception:                          # noqa: BLE001 — optional
                continue
        self._energy = None
        try:
            nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            self._energy = "call"
            self.sources["energy"] = "GetTotalEnergyConsumption"
        except Exception as e:                         # noqa: BLE001
            fi = getattr(nvml, "NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION", _FI_TOTAL_ENERGY)
            try:
                if _field_value(nvml, nvml.nvmlDeviceGetFieldValues(handle, [fi])[0]) \
                        is not None:
                    self._energy, self._fi = "field", fi
                    self.sources["energy"] = "TOTAL_ENERGY_CONSUMPTION"
            except Exception:                          # noqa: BLE001
                pass
            if self._energy is None:
                self.sources["energy_error"] = _short(e)
        self._drv = False
        if hasattr(nvml, "nvmlDeviceGetSamples"):
            try:
                self._samples(0)
                self._drv = True
                self.sources["driver"] = "TOTAL_POWER_SAMPLES"
            except Exception as e:                     # noqa: BLE001 — optional
                self.sources["driver_error"] = _short(e)
        if not (self._pu or self._drv or self._energy):
            raise PowerUnavailable(
                "this board answers no NVML power or energy reading ("
                + "; ".join(self.sources.get(k, "?") for k in
                            ("power_error", "energy_error")) + ")")

    @property
    def has_driver(self) -> bool:
        return self._drv

    @property
    def has_energy(self) -> bool:
        return self._energy is not None

    def poll(self):
        nvml, h = self.nvml, self.h
        mw = clk = rs = None
        if self._pu:
            mw = int(nvml.nvmlDeviceGetPowerUsage(h))
        if self._clk:
            try:
                clk = int(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM))
            except Exception:                          # noqa: BLE001
                clk = None
        if self._rs is not None:
            try:
                rs = int(self._rs(h))
            except Exception:                          # noqa: BLE001
                rs = None
        return mw, clk, rs

    def energy(self):
        try:
            if self._energy == "call":
                return int(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h))
            if self._energy == "field":
                return _field_value(self.nvml, self.nvml.nvmlDeviceGetFieldValues(
                    self.h, [self._fi])[0])
        except Exception:                              # noqa: BLE001
            return None
        return None

    def _samples(self, since_us: int):
        try:
            _typ, got = self.nvml.nvmlDeviceGetSamples(
                self.h, getattr(self.nvml, "NVML_TOTAL_POWER_SAMPLES",
                                _TOTAL_POWER_SAMPLES), int(since_us))
        except Exception as exc:                       # noqa: BLE001
            if _not_found(self.nvml, exc):
                return []          # NVML's word for "no sample newer than since"
            raise
        return [(int(s.timeStamp), int(s.sampleValue.uiVal)) for s in got]

    def driver(self, since_us: int):
        return [s for s in self._samples(since_us) if s[0] > since_us]

    # ── the readings only a phased item takes (§7.1) ──

    def probe_phased(self) -> None:
        """Find which of a phased item's readings this board answers (memory clock, GPU and
        memory temperature, P-state, the clocks-event time counters), once per board as the first
        probe was, so a phased item never calls what failed."""
        if getattr(self, "_ph", None) is not None:
            return
        nvml, h = self.nvml, self.h
        ph = {"mem": False, "temp": None, "mem_temp": None, "pstate": False, "counters": {}}
        try:
            nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_MEM)
            ph["mem"] = True
        except Exception as e:                         # noqa: BLE001 — optional
            self.sources["mem_mhz_error"] = _short(e)
        sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
        for how, name in (("V", "nvmlDeviceGetTemperatureV"), ("plain", "nvmlDeviceGetTemperature")):
            fn = getattr(nvml, name, None)
            if fn is None:
                continue
            try:
                fn(h, sensor)
                ph["temp"] = how
                break
            except Exception as e:                     # noqa: BLE001 — optional
                self.sources["temp_c_error"] = _short(e)
        fi = getattr(nvml, "NVML_FI_DEV_MEMORY_TEMP", None)
        if fi is not None and self._fields([fi]).get(fi) is not None:
            ph["mem_temp"] = fi
        try:
            nvml.nvmlDeviceGetPerformanceState(h)
            ph["pstate"] = True
        except Exception as e:                         # noqa: BLE001 — optional
            self.sources["pstate_error"] = _short(e)
        named = {name: getattr(nvml, const) for name, const in _COUNTER_FIELDS
                 if getattr(nvml, const, None) is not None}
        got = self._fields(list(named.values())) if named else {}
        ph["counters"] = {name: fid for name, fid in named.items() if got.get(fid) is not None}
        self._ph = ph
        self._remember((id(nvml), id(h)), nvml, h, None)

    def _fields(self, ids) -> dict:
        """``{field id: value}`` for the NVML fields that answered."""
        try:
            vals = self.nvml.nvmlDeviceGetFieldValues(self.h, list(ids))
        except Exception:                              # noqa: BLE001 — optional
            return {}
        return {fid: _field_value(self.nvml, v) for fid, v in zip(ids, vals)
                if _field_value(self.nvml, v) is not None}

    @property
    def phased_sources(self) -> dict:
        """Each phased quantity's NVML call, under kerneltools.phased_stats' names."""
        ph = getattr(self, "_ph", None) or {}
        out = {}
        if self._pu:
            out["power_w"] = self.sources.get("power", "GetPowerUsage")
        if self._clk:
            out["sm_mhz"] = _PHASED_SOURCES["sm_mhz"]
        if self._rs is not None:
            out["reasons"] = (_PHASED_SOURCES["reasons"]
                              if self._rs.__name__.endswith("EventReasons")
                              else "GetCurrentClocksThrottleReasons")
        if ph.get("mem"):
            out["mem_mhz"] = _PHASED_SOURCES["mem_mhz"]
        if ph.get("temp"):
            out["temp_c"] = "GetTemperatureV" if ph["temp"] == "V" else "GetTemperature"
        if ph.get("mem_temp") is not None:
            out["mem_temp_c"] = _PHASED_SOURCES["mem_temp_c"]
        if ph.get("pstate"):
            out["pstate"] = _PHASED_SOURCES["pstate"]
        if ph.get("counters"):
            out["counters"] = {n: c for n, c in _COUNTER_FIELDS if n in ph["counters"]}
        if self._drv:
            out["driver"] = "TOTAL_POWER_SAMPLES"
        if self._energy is not None:
            out["energy"] = self.sources.get("energy")
        return out

    def read(self, quantities) -> tuple:
        """``({quantity: value or None}, failed)``: one call per quantity this board answers;
        ``failed`` counts the calls that raised, which read as None."""
        out, failed = {}, 0
        for q in quantities:
            try:
                out[q] = self._read_one(q)
            except Exception:                          # noqa: BLE001 — counted, never raised
                out[q] = None
                failed += 1
        return out, failed

    def _read_one(self, q):
        nvml, h, ph = self.nvml, self.h, getattr(self, "_ph", None) or {}
        if q == "mw":
            return int(nvml.nvmlDeviceGetPowerUsage(h)) if self._pu else None
        if q == "sm_mhz":
            return int(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM)) if self._clk else None
        if q == "reasons":
            return int(self._rs(h)) if self._rs is not None else None
        if q == "mem_mhz":
            return int(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_MEM)) if ph.get("mem") \
                else None
        if q == "temp_c":
            sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
            if ph.get("temp") == "V":
                got = nvml.nvmlDeviceGetTemperatureV(h, sensor)
            elif ph.get("temp") == "plain":
                got = nvml.nvmlDeviceGetTemperature(h, sensor)
            else:
                return None
            return int(getattr(got, "temperature", got))
        if q == "mem_temp_c":
            fid = ph.get("mem_temp")
            return None if fid is None else self._fields([fid]).get(fid)
        if q == "pstate":
            return int(nvml.nvmlDeviceGetPerformanceState(h)) if ph.get("pstate") else None
        raise ValueError(f"unknown reading {q!r}")

    def counters(self) -> dict | None:
        """``{reason: cumulative ns}`` of the clocks-event time counters this board answers, or
        None when it answers none."""
        named = (getattr(self, "_ph", None) or {}).get("counters") or {}
        if not named:
            return None
        got = self._fields(list(named.values()))
        return {name: got.get(fid) for name, fid in named.items()}

    def conditions(self) -> dict:
        """The board's facts a phased result's ``conditions`` records (§8.1), each read once;
        a fact the board does not answer is left out and its error kept under ``errors``."""
        nvml, h = self.nvml, self.h
        out: dict = {}
        errors: dict = {}

        def text(x):
            return x.decode() if isinstance(x, bytes) else str(x)

        def get(key, fn, conv=lambda x: x):
            try:
                out[key] = conv(fn())
            except Exception as e:                     # noqa: BLE001 — a fact may be missing
                errors[key] = _short(e)
        get("board", lambda: nvml.nvmlDeviceGetName(h), text)
        get("uuid", lambda: nvml.nvmlDeviceGetUUID(h), text)
        get("vbios", lambda: nvml.nvmlDeviceGetVbiosVersion(h), text)
        get("driver", lambda: nvml.nvmlSystemGetDriverVersion(), text)
        limits: dict = {}
        for key, name in (("enforced", "nvmlDeviceGetEnforcedPowerLimit"),
                          ("default", "nvmlDeviceGetPowerManagementDefaultLimit")):
            try:
                limits[key] = round(int(getattr(nvml, name)(h)) / 1e3, 3)
            except Exception as e:                     # noqa: BLE001
                errors[f"power_limit_{key}"] = _short(e)
        try:
            lo, hi = nvml.nvmlDeviceGetPowerManagementLimitConstraints(h)
            limits["min"], limits["max"] = round(int(lo) / 1e3, 3), round(int(hi) / 1e3, 3)
        except Exception as e:                         # noqa: BLE001
            errors["power_limit_range"] = _short(e)
        out["power_limit_w"] = limits
        get("mig", lambda: nvml.nvmlDeviceGetMigMode(h),
            lambda m: "enabled" if int(m[0]) else "disabled")
        get("compute_processes", lambda: nvml.nvmlDeviceGetComputeRunningProcesses(h),
            lambda ps: [{"pid": int(p.pid),
                         "used_mib": (None if getattr(p, "usedGpuMemory", None) is None
                                      else int(p.usedGpuMemory) // (1 << 20))} for p in ps])
        if errors:
            out["errors"] = errors
        return out


class PowerSampler:
    """Samples one window of timed launches; ``nvml`` is pynvml or a fake.
    :class:`PowerUnavailable` when no source answers."""

    def __init__(self, nvml, handle, *, clock=time.monotonic, wall=time.time,
                 poll_s: float = POLL_S, sleep=None, energy: bool = True,
                 phased: bool = False, poll_extra=(), pause_run: bool = False):
        self._reader = _Reader(nvml, handle)
        # Off for a window that cannot reach MIN_ENERGY_WINDOW_MS anyway.
        self._energy_on = bool(energy)
        self._clock, self._wall = clock, wall
        self._poll_s = max(0.0, float(poll_s))
        self._stop = threading.Event()
        # A phased item's thread also wakes for an edge read or a phase change (§7.1).
        self._wake = threading.Event()
        self._phased = bool(phased)
        if sleep is not None:
            self._sleep = sleep
        else:
            self._sleep = self._wake_wait if self._phased else self._stop.wait
        if self._phased:
            self._init_phased(poll_extra)
            # A dev arm (§13.3): no NVML call at all while the idle and measured phases run; the
            # driver buffer, which holds about 2.4 s, is drained when post starts instead.
            self._pause_run = bool(pause_run)
        self._thread = None
        self._rows: list = []
        self._driver_rows: list = []
        self._drain_lock = threading.Lock()
        self._driver_error = None
        self._polls = 0
        self._poll_t = [None, None]
        self._nvml_s = 0.0
        self._errors = 0
        self._error = None
        self.t0 = self.t1 = self.w0 = None
        self.e0 = self.e1 = None
        self._stuck = False

    @property
    def sources(self) -> dict:
        return dict(self._reader.sources)

    def start(self) -> None:
        if self._phased:
            self._start_phased()
            return
        self.e0 = self._reader.energy() if self._energy_on else None
        self.w0 = self._wall()
        self.t0 = self._clock()
        self._thread = threading.Thread(target=self._run, name="kbox-power",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Close the window, stop the thread, read energy and drain the buffer; idempotent."""
        if self.t1 is not None or self.t0 is None:
            return
        self.t1 = self._clock()
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=STOP_WAIT_S)
            if self._thread.is_alive():
                # Stuck in an NVML call: later appends are past t1 or refused by the drain lock.
                self._stuck = True
        if self._phased:
            # a phased item reads energy at the edges its sequencer names, never at stop
            self._bounded(self._drain_phased)
            return
        # The closing calls are bounded too; after one stalls, the second is not tried.
        done, self.e1 = (self._bounded(self._reader.energy)
                         if self._energy_on else (True, None))
        if done:
            self._bounded(self._drain_driver)

    def _bounded(self, fn):
        """``(True, fn())``, or ``(False, None)`` after ``STOP_WAIT_S``, the call left running."""
        box: list = []

        def run():
            try:
                box.append((True, fn()))
            except BaseException as exc:               # noqa: BLE001 — re-raised below
                box.append((False, exc))
        t = threading.Thread(target=run, name="kbox-power-stop", daemon=True)
        t.start()
        t.join(timeout=STOP_WAIT_S)
        if not box:
            self._stuck = True
            return False, None
        ok, val = box[0]
        if not ok:
            raise val
        return True, val

    def _run(self) -> None:
        clock, poll = self._clock, self._reader.poll
        rows, stop, sleep, poll_s = self._rows, self._stop, self._sleep, self._poll_s
        rest = 1.0 / MAX_DUTY - 1.0
        last = None
        drain_next = (clock() + DRIVER_DRAIN_S) if self._reader.has_driver else math.inf
        n = 0
        first = t = None
        while not stop.is_set():
            t = clock()
            try:
                mw, clk, rs = poll()
            except Exception as e:                     # noqa: BLE001 — keep polling
                self._errors += 1
                self._error = _short(e)
            else:
                n += 1
                if first is None:
                    first = t
                key = (mw, clk, rs)
                if key != last:
                    rows.append((t, mw, clk, rs))
                    last = key
            if t >= drain_next:
                # The driver's buffer, whether or not the cheap reads answer.
                self._drain_driver()
                drain_next = clock() + DRIVER_DRAIN_S
            spent = clock() - t
            self._nvml_s += spent
            wait = max(poll_s, spent * rest)
            if wait:
                sleep(wait)
        self._polls = n
        self._poll_t = [first, t]

    def _drain_driver(self) -> None:
        """Keep driver samples newer than the last kept, under a lock (the thread and a
        timed-out stop() may both drain)."""
        if self.w0 is None or not self._reader.has_driver:
            return
        # Bounded: a thread stuck in nvmlDeviceGetSamples holds the lock, and stop() must return.
        if not self._drain_lock.acquire(timeout=2.0):
            self._stuck = True
            return
        try:
            since = (self._driver_rows[-1][0] if self._driver_rows
                     else int(self.w0 * 1e6))
            try:
                got = self._reader.driver(since)
            except Exception as e:                     # noqa: BLE001 — optional
                if self._driver_error is None:
                    self._driver_error = _short(e)
                return
            self._driver_rows.extend(g for g in got if g[0] > since)
        finally:
            self._drain_lock.release()

    def report(self, *, busy_ms: float | None = None, warm: bool = False,
               launches: int = 1, raw: bool = False) -> dict:
        """The compact block (``raw`` adds readings). ``busy_ms``: summed GPU time of the timed
        pairs; ``warm``: an untimed launch preceded every sample."""
        if self.t0 is None or self.t1 is None:
            return {"unavailable": "the sampler never ran a window"}
        t0, t1 = self.t0, self.t1
        window_s = max(t1 - t0, 1e-9)
        win_ms = window_s * 1e3
        rows = [r for r in self._rows if t0 <= r[0] <= t1]
        notes = []
        polled = [(r[0], r[1]) for r in rows if r[1] is not None]
        # A polled reading averages the second before it: only changes that old count.
        changes = [c for c in _changes(polled) if c[0] >= t0 + POLLED_AVERAGE_S]
        lo_us, hi_us = self.w0 * 1e6, self.w0 * 1e6 + win_ms * 1e3
        drv = [d for d in self._driver_rows if lo_us <= d[0] <= hi_us]
        out: dict = {}
        if drv and len(drv) >= len(changes):
            out["counter"] = "TOTAL_POWER_SAMPLES"
            seg = _driver_segments(drv, hi_us)
            n, interval = len(drv), _period_ms([(t / 1e6, v) for t, v in drv])
        elif polled:
            out["counter"] = self._reader.sources.get("power", "GetPowerUsage")
            seg = _segments(polled, changes[0][0], t1) if changes else []
            n, interval = len(changes), _period_ms(changes)
        else:
            out["counter"] = "energy"
            seg, n, interval = [], 0, None
        out["n"] = n
        if interval is not None:
            out["interval_ms"] = interval
        out["window_ms"] = round(win_ms, 3)
        if busy_ms is not None and busy_ms >= 0:
            out["busy"] = round(min(1.0, busy_ms / win_ms), 3)
        stats = _weighted_stats(seg) if n >= MIN_READINGS else None
        if stats:
            out["mean_w"] = round(stats["mean"] / 1e3, 1)
            out["max_w"] = round(stats["max"] / 1e3, 1)
        elif out["counter"] != "energy":
            notes.append("%d reading%s in %.1f ms: no mean_w/max_w (%d needed%s)" % (
                n, "" if n == 1 else "s", win_ms, MIN_READINGS,
                "; GetPowerUsage averages the last ~1 s, so only its readings "
                "from 1 s into the window count" if out["counter"] != "TOTAL_POWER_SAMPLES"
                else ""))
        if self.e0 is not None and self.e1 is not None:
            de = int(self.e1 - self.e0)
            out["energy_mj"] = de
            if win_ms < MIN_ENERGY_WINDOW_MS:
                notes.append("window under %.0f ms (the energy counter refreshes "
                             "every ~100 ms): no energy_mean_w" % MIN_ENERGY_WINDOW_MS)
                out.pop("energy_mj")
            elif de <= 0:
                notes.append("the energy counter did not move: no energy_mean_w")
            else:
                out["energy_mean_w"] = round(de / win_ms, 1)
        elif self._energy_on and self._reader.has_energy:
            notes.append("the energy counter did not answer at the window's edges")
        elif out["counter"] == "energy":
            notes.append("no power reading on this board, and the energy counter is "
                         "read only for a benchtime of at least %.1f s: no figure"
                         % (MIN_ENERGY_WINDOW_MS / 1e3))
        bits = 0
        for r in rows:
            if r[3] is not None:
                bits |= r[3]
        loud = [x for x in reason_names(bits) if x not in _QUIET_REASONS]
        if loud:
            out["throttle"] = loud
        busy = out.get("busy")
        if busy is not None:
            per = max(1, int(launches or 1))
            share = min(1.0, busy * ((1.0 + 1.0 / per) if warm else 1.0))
            if share < MIN_BUSY:
                notes.append(
                    "the kernel fills ~%.0f%% of the window (%s; the rest: L2 prep "
                    "and host gaps): the window's power, not the kernel's" % (
                        100 * share, "timed and warm launches" if warm
                        else "timed launches"))
        if self._stuck:
            notes.append("the sampler thread was still inside an NVML call 2 s "
                         "after the window closed")
        if self._errors:
            notes.append("%d NVML poll%s failed (%s)" % (
                self._errors, "" if self._errors == 1 else "s", self._error))
        if self._driver_error is not None and not drv:
            notes.append("the driver's sample buffer failed (%s)" % self._driver_error)
        if notes:
            out["note"] = "; ".join(notes)
        if raw:
            out[RAW_RESULT_KEY] = self._encode(rows, drv)
        return out

    def _encode(self, rows, drv) -> dict:
        stride = max(1, math.ceil(len(rows) / MAX_ROWS))
        kept = rows[::stride]
        t0, span = self.t0, self._poll_t
        w0_us = int(round(self.w0 * 1e6))
        body = {
            "kind": RAW_KIND, "columns": list(COLUMNS),
            "data": {"t_us": [int(round((r[0] - t0) * 1e6)) for r in kept],
                     "mw": [r[1] for r in kept],
                     "sm_mhz": [r[2] for r in kept],
                     "reasons": [r[3] for r in kept]},
            "rows": len(kept), "rows_total": len(rows), "stride": stride,
            "polls": self._polls,
            "poll_hz": (round((self._polls - 1) / (span[1] - span[0]), 1)
                        if None not in span and span[1] > span[0] and self._polls > 1
                        else None),
            "nvml_s": round(self._nvml_s, 6),
            "driver": {"t_us": [d[0] - w0_us for d in drv], "mw": [d[1] for d in drv],
                       **({"error": self._driver_error}
                          if self._driver_error is not None else {})},
            "window": {"t0_monotonic_s": round(t0, 6), "t1_monotonic_s": round(self.t1, 6),
                       "t0_unix_s": round(self.w0, 6), "ms": round((self.t1 - t0) * 1e3, 3),
                       "energy_mj": (None if None in (self.e0, self.e1)
                                     else int(self.e1 - self.e0))},
            "units": {"t_us": "us after the window opened (polled rows: host monotonic; "
                              "driver samples: host unix clock)",
                      "mw": "milliwatts", "sm_mhz": "MHz",
                      "reasons": "NVML clocks-event reason bits"},
            "sources": self.sources,
            "rule": "a polled row is the first poll that saw a new value; the driver's "
                    "samples are its own, one every ~20 ms"}
        data = zlib.compress(json.dumps(body, separators=(",", ":")).encode(), 6)
        return {"kind": RAW_KIND, "encoding": "zlib+b64", "rows": len(kept),
                "data": base64.b64encode(data).decode("ascii")}

    # ── a phased item ──
    #
    # One thread and one reader, as for an unphased window, from the start of setup to the end of
    # teardown. Every poll is kept with its bracket (two reads of the monotonic clock around the
    # NVML calls), because an unchanged value must read as "unchanged since", never as fresh. The
    # driver buffer's host-unix stamps are mapped onto the monotonic clock by the offset read back
    # to back at each drain. The energy counter and the clocks-event counters are read only at the
    # phase edges the sequencer names, on this thread, while no timed work runs (§7.5).

    def _init_phased(self, poll_extra) -> None:
        extra = tuple(poll_extra or ())
        bad = sorted(set(extra) - set(POLL_EXTRAS))
        if bad:
            raise ValueError(f"poll_extra names {bad}; a phased poll may add {list(POLL_EXTRAS)}")
        self._reader.probe_phased()
        self._poll_extra = tuple(q for q in POLL_EXTRAS if q in extra)
        self._mode = "setup"
        self._polled: list = []        # (t, t_after, {quantity: value})
        self._energy_rows: list = []   # (t, t_after, mJ or None, edge)
        self._counter_rows: list = []  # (t, edge, {reason: ns})
        self._offsets: list = []       # (t, unix minus monotonic, half the bracket), per drain
        self._drv_mono: list = []      # (t on the monotonic clock, mW)
        self._marks: list = []         # (phase, t)
        self._edge_req = None
        self._edge_lock = threading.Lock()
        self._edge_busy = threading.Event()   # an edge read the thread took is running
        self._edge_misses: list = []

    @property
    def phased(self) -> bool:
        return self._phased

    def _wake_wait(self, s) -> None:
        if self._wake.wait(s):
            self._wake.clear()

    def _start_phased(self) -> None:
        self.w0 = self._wall()
        self.t0 = self._clock()
        # The board's facts and the first edge are read before the thread exists, so no two
        # threads ever call NVML at once.
        self._conditions = self._reader.conditions()
        self._edge_now("start")
        self._thread = threading.Thread(target=self._run_phased, name="kbox-power-phased",
                                        daemon=True)
        self._thread.start()

    def mark(self, phase: str) -> float:
        """Phase ``phase`` starts now -> its time on the monotonic clock. During a phase in
        :data:`FAST_PHASES` the thread drains the driver buffer and reads the temperature every
        100 ms."""
        t = self._clock()
        self._marks.append((str(phase), t))
        self._mode = str(phase)
        self._wake.set()
        return t

    def edge(self, label: str) -> bool:
        """Read the energy counter, the clocks-event counters and every reading now, labelled
        ``label``, on the sampler thread, and wait for it (at most STOP_WAIT_S) -> whether it was
        read. The caller runs no timed work meanwhile, because an energy read during launches
        once shifted kernel time (§7.5). On a timeout a request the thread has not taken yet is
        withdrawn, so it never runs during the timed work that follows; one it has taken may
        still be running, which :meth:`edge_busy` says."""
        if self.t0 is None:
            raise RuntimeError("a phase edge needs a started sampler")
        thread = self._thread
        if thread is None or not thread.is_alive():
            self._edge_now(label)
            return True
        done = threading.Event()
        with self._edge_lock:
            self._edge_req = (label, done)
        self._wake.set()
        if done.wait(STOP_WAIT_S):
            return True
        with self._edge_lock:
            if self._edge_req is not None and self._edge_req[1] is done:
                self._edge_req = None          # not taken: withdrawn, it never runs
        self._stuck = True
        self._edge_misses.append(str(label))
        return False

    def edge_busy(self) -> bool:
        """Is an edge read that the thread took still running (its NVML calls stuck)?"""
        return self._edge_busy.is_set()

    @property
    def has_driver(self) -> bool:
        """Does the board's driver power-sample buffer answer? The settle rule and the idle
        baseline need its samples (§13.5)."""
        return self._reader.has_driver

    def _serve_edge(self) -> None:
        with self._edge_lock:
            req, self._edge_req = self._edge_req, None
            if req is not None:
                self._edge_busy.set()
        if req is not None:
            try:
                self._edge_now(req[0])
            finally:
                self._edge_busy.clear()
                req[1].set()

    def _note_failed(self, failed: int) -> None:
        if failed:
            self._errors += failed
            self._error = "a phased reading raised"

    def _edge_now(self, label: str) -> None:
        clock, reader = self._clock, self._reader
        t = clock()
        vals, failed = reader.read(("mw", "sm_mhz", "reasons") + POLL_EXTRAS)
        self._polled.append((t, clock(), vals))
        self._note_failed(failed)
        if self._energy_on and reader.has_energy:
            t = clock()
            mj = reader.energy()
            self._energy_rows.append((t, clock(), mj, str(label)))
        t = clock()
        got = reader.counters()
        if got is not None:
            self._counter_rows.append((t, str(label), got))

    def _run_phased(self) -> None:
        clock, reader = self._clock, self._reader
        stop, poll_s = self._stop, self._poll_s
        rest = 1.0 / MAX_DUTY - 1.0
        base = ("mw", "sm_mhz", "reasons") + self._poll_extra
        drain_next = clock() if reader.has_driver else math.inf
        temp_next = -math.inf
        mode = None
        n = 0
        first = t = None
        while not stop.is_set():
            self._serve_edge()
            if self._mode != mode:
                mode = self._mode
                if reader.has_driver:
                    # a phase's drain period starts with it, so pre's first drain is not 1 s late
                    drain_next = min(drain_next, clock())
            if self._pause_run and mode == "run":
                self._sleep(DRIVER_DRAIN_S)
                continue
            pre = mode in FAST_PHASES
            qs = base
            t = clock()
            if pre and "temp_c" not in base and t >= temp_next:
                qs = base + ("temp_c",)
                temp_next = t + PRE_TEMP_S
            vals, failed = reader.read(qs)
            self._polled.append((t, clock(), vals))
            self._note_failed(failed)
            n += 1
            if first is None:
                first = t
            if clock() >= drain_next:
                self._drain_phased()
                drain_next = clock() + (PRE_DRAIN_S if pre else DRIVER_DRAIN_S)
            spent = clock() - t
            self._nvml_s += spent
            wait = max(poll_s, spent * rest)
            if wait:
                self._sleep(wait)
        self._serve_edge()
        self._polls = n
        self._poll_t = [first, t]

    def _drain_phased(self) -> None:
        """Keep the driver samples newer than the last kept, each mapped onto the monotonic clock
        by the unix-to-monotonic offset read back to back now, under the drain lock."""
        if self.w0 is None or not self._reader.has_driver:
            return
        if not self._drain_lock.acquire(timeout=2.0):
            self._stuck = True
            return
        try:
            a = self._clock()
            w = self._wall()
            b = self._clock()
            off = w - (a + b) / 2.0
            self._offsets.append(((a + b) / 2.0, off, (b - a) / 2.0))
            since = (self._driver_rows[-1][0] if self._driver_rows
                     else int(self.w0 * 1e6))
            try:
                got = sorted(self._reader.driver(since))
            except Exception as e:                     # noqa: BLE001 — optional
                if self._driver_error is None:
                    self._driver_error = _short(e)
                return
            for ts, mw in got:
                if ts > since:
                    self._driver_rows.append((ts, mw))
                    self._drv_mono.append((ts / 1e6 - off, mw))
                    since = ts
        finally:
            self._drain_lock.release()

    def phased_body(self, *, extra: dict | None = None) -> dict:
        """The ``bench_power_raw@2`` body of Appendix A.3, not yet encoded: times are integer
        microseconds after the sampler started (the start of setup), on the monotonic clock.
        ``extra`` adds the sequencer's parts (phases, interval boundaries, the %globaltimer fit,
        trailing completion times)."""
        from kerneltools.phased_stats import (
            RAW_COUNTER_COLUMNS, RAW_DRIVER_COLUMNS, RAW_ENERGY_COLUMNS, RAW_POLLED_COLUMNS)
        if self.t0 is None or not self._phased:
            raise RuntimeError("a phased raw body needs a started phased sampler")
        t0 = self.t0

        def us(t):
            return None if t is None else int(round((t - t0) * 1e6))
        rows = list(self._polled)
        stride = max(1, math.ceil(len(rows) / MAX_ROWS))
        kept = rows[::stride]
        polled = {c: [] for c in RAW_POLLED_COLUMNS}
        for t, ta, vals in kept:
            polled["t_us"].append(us(t))
            polled["t_after_us"].append(us(ta))
            for c in RAW_POLLED_COLUMNS[2:]:
                polled[c].append(vals.get(c))
        starts = sorted(t for t, _ta, _v in rows)
        gaps = sorted(b - a for a, b in zip(starts, starts[1:]) if b > a)
        drv = list(self._drv_mono)
        energy = list(self._energy_rows)
        counters = list(self._counter_rows)
        body = {
            "kind": RAW_KIND_PHASED, "t0_monotonic_s": round(t0, 6),
            "t0_unix_s": round(self.w0, 6),
            "polled": {"columns": list(RAW_POLLED_COLUMNS), "data": polled, "rows": len(kept),
                       "rows_total": len(rows), "stride": stride},
            "driver": {"columns": list(RAW_DRIVER_COLUMNS), "t_us": [us(t) for t, _ in drv],
                       "mw": [mw for _, mw in drv],
                       **({"error": self._driver_error}
                          if self._driver_error is not None else {})},
            "energy": {"columns": list(RAW_ENERGY_COLUMNS),
                       "data": {"t_us": [us(r[0]) for r in energy],
                                "t_after_us": [us(r[1]) for r in energy],
                                "mj": [r[2] for r in energy], "edge": [r[3] for r in energy]}},
            "counters": {"columns": list(RAW_COUNTER_COLUMNS),
                         "data": {"t_us": [us(r[0]) for r in counters],
                                  "edge": [r[1] for r in counters],
                                  "counters": [r[2] for r in counters]}},
            "marks": [{"name": name, "t_us": us(t)} for name, t in self._marks],
            "clock_maps": {"unix": [{"t_us": us(t), "offset_s": round(off, 6),
                                     "err_us": round(err * 1e6, 3)}
                                    for t, off, err in self._offsets]},
            "poll": {"polls": len(rows), "requested_ms": round(self._poll_s * 1e3, 3),
                     "period_ms": (round(gaps[len(gaps) // 2] * 1e3, 3) if gaps else None),
                     "nvml_s": round(self._nvml_s, 6), "extra": list(self._poll_extra),
                     "errors": self._errors,
                     **({"edges_missed": list(self._edge_misses)} if self._edge_misses else {}),
                     **({"stuck": True} if self._stuck else {})},
            "sources": self._reader.phased_sources,
            "units": {"t_us": "us after the start of setup, on the host monotonic clock",
                      "mw": "milliwatts", "mj": "millijoules", "counters": "cumulative ns",
                      "reasons": "NVML clocks-event reason bits", "pstate": "P-state number"},
        }
        if extra:
            body.update(extra)
        return body

    def phased_raw(self, *, extra: dict | None = None) -> dict:
        """:meth:`phased_body` in the ``benchmark.power.raw`` wire block (zlib and base64)."""
        body = self.phased_body(extra=extra)
        data = zlib.compress(json.dumps(body, separators=(",", ":")).encode(), 6)
        return {"kind": RAW_KIND_PHASED, "encoding": "zlib+b64", "rows": body["polled"]["rows"],
                "data": base64.b64encode(data).decode("ascii")}

    def series(self, *, extra: dict | None = None):
        """The readings so far as a ``kerneltools.phased_stats.Series`` on the host axis."""
        from kerneltools.phased_stats import series_from_raw
        return series_from_raw(self.phased_body(extra=extra))

    def conditions(self) -> dict:
        """The board's facts for a phased result's ``conditions`` (:meth:`_Reader.conditions`),
        read once when the sampler started."""
        import copy
        return copy.deepcopy(getattr(self, "_conditions", None) or {})


def _changes(series):
    """Points where ``v`` changes; the first, measured before the window, is not one."""
    out = []
    it = iter(series)
    try:
        _t, prev = next(it)
    except StopIteration:
        return out
    for t, v in it:
        if v != prev:
            out.append((t, v))
            prev = v
    return out


def _period_ms(points):
    ts = [t for t, _v in points]
    d = sorted(b - a for a, b in zip(ts, ts[1:]))
    if not d:
        return None
    return round(d[len(d) // 2] * 1e3, 3)


def _segments(series, start, end):
    """``[(value, seconds)]``: the step function ``series`` held over [start, end]."""
    pts = [(t, v) for t, v in series if t <= end]
    segs = []
    for i, (t, v) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else end
        a, b = max(t, start), min(nxt, end)
        if b > a:
            segs.append((v, b - a))
    return segs


def _driver_segments(drv, hi_us):
    """In-window driver samples as ``[(value, seconds)]``, each standing until the next."""
    segs = []
    for i, (t, v) in enumerate(drv):
        nxt = drv[i + 1][0] if i + 1 < len(drv) else max(hi_us, t)
        if nxt > t:
            segs.append((v, (nxt - t) / 1e6))
        elif i + 1 == len(drv):
            segs.append((v, 1e-6))
    return segs


def _weighted_stats(segs):
    """Time-weighted mean / min / median / max of ``[(value, seconds)]``."""
    total = sum(d for _v, d in segs)
    if not segs or total <= 0:
        return None
    mean = sum(v * d for v, d in segs) / total
    srt = sorted(segs)
    half, acc, p50 = total / 2.0, 0.0, srt[-1][0]
    for v, d in srt:
        acc += d
        if acc >= half:
            p50 = v
            break
    return {"mean": mean, "min": srt[0][0], "p50": p50, "max": srt[-1][0]}
