"""Orientation tools: ``kbox_orient``, ``kbox_help`` and ``server_status``."""
import asyncio
import concurrent.futures
import contextvars
import functools
import logging
import threading
import time
from typing import Annotated

from pydantic import Field
from rsi_core import exact_ints

from rsi_core import l2_policy
from kernelbox import _bench_span
from kernelbox import power_sampler as _power
from kernelbox._run_bench_spec import BENCH_PRE_STEPS_CAPABILITY as _BENCH_PRE_STEPS_CAPABILITY
from kernelbox._run_bench_spec import phased_spec as _phased_spec
from kernelbox.release_package import NO_HARNESS_REFUSAL as _NO_HARNESS_REFUSAL
from kernelbox import compileiq as _ciq
from kernelbox import served_catalog as _served_catalog
from kerneltools import phased as _phased
from kerneltools import quantize as _quantize
from kernelbox import returns_store as _returns_store
from kernelbox.ncu_run import NCU_PROFILE_MODES as _NCU_PROFILE_MODES

from kernelbox.mcp import app
from kernelbox.mcp import auth
from kernelbox.mcp import batch_jobs as _batch_jobs_mod
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp import help as mcp_help
from kernelbox.mcp import limits as mcp_limits
from kernelbox.mcp import profile_items
from kernelbox.mcp import settings as mcp_settings
from kernelbox.mcp import shape
from kernelbox.mcp import state
from kernelbox.mcp import validate
from kernelbox.mcp.tools import blobs as blob_tools
from kernelbox.mcp.tools import build as build_tools
from kernelbox.mcp.tools import gpu as gpu_tools
from kernelbox.mcp.tools import profile as profile_tools
from kernelbox.mcp.tools import run as run_tools
from kernelbox.mcp.tools import sass as sass_tools
from kernelbox.mcp.tools.registry import tool
from kernelbox.mcp import gpu_queue

log = logging.getLogger("kbox.mcp")

# These tools belong to the studio in an Everything deployment.
_CAPTURE_RECIPES = (
    ("where the cycles go", "ktime", ("uv run cx.py --studio describe ktime",)),
    ("values per SASS row", "sass_trace and sass_trace_get", ("uv run cx.py --studio describe sass_trace",)),
    ("SASS inside CUDA", "inline_sass", ("uv run cx.py --studio describe inline_sass",)),
)


#: KernelScope tools the pointers name, with their keys; checked against
#: KernelScope's own catalog (tests/mcp/test_admin_tools_instead.py).
_KSCOPE_TOOLS = (("profile", ("name", "function", "profile")),
                 ("profile_source", ("name", "run_id")),
                 ("sass_textedit", ("name", "function", "dump_only")),
                 ("h5_diff", ("path_a", "dataset_a", "path_b", "dataset_b")))

#: NCU for a standard token, through KernelScope's own (admin) token. Only
#: where the tier is the reason. 'sections', not the default 'metrics', which
#: keeps no per-instruction page for profile_source.
_KSCOPE_NCU = ("NCU counters: KernelScope's `profile` reaches Nsight "
               "Compute on the full package, even where "
               "capabilities.profile_cubin is false for your tier. "
               "Use the KernelScope MCP tool profile {name, "
               "function, profile: \"sections\"} (it profiles through "
               "KernelBox with KernelScope's own token, admin when its "
               "operator gave it one; its default profile \"metrics\" keeps "
               "no per-instruction page, \"sections\", \"detailed\" and "
               "\"full\" do), then profile_source {name, run_id} for the "
               "per-instruction page.")


def _sass_instead(caps: dict, takes_source: bool = True) -> str:
    """What to use for SASS without disassemble_kernel; ``takes_source`` is False where this server
    takes no source string (validate.unjailed_source_refusal), so return_compiled is no way here."""
    here = "sass_analyze here (a cubin), " if caps.get("sass_analyze") else ""
    compiled = "run_cubin's return_compiled (a source you run), " if takes_source else ""
    return (f"SASS: {here}{compiled}or "
            "the KernelScope MCP tool sass_textedit {name, function, "
            "dump_only: true}.")


#: KernelScope's profile calls this same server, so only timing and traces help.
_NO_NCU_INSTEAD = ("No Nsight Compute on this deployment "
                   "(capabilities.profile_unavailable says why): time with "
                   "run_cubin's benchmark, and find where the cycles go with "
                   "the ktime and sass_trace tools of a KernelScope serve's "
                   "/mcp.")

_HARNESS_INSTEAD = ("A check against a reference without run_harness: run a "
                    "reference kernel as an earlier item of the same "
                    "run_cubin_batch and name it in the candidate's "
                    "repeat.reference {item: k} (atol/rtol for a tolerance "
                    "compare: kbox_help('repeat')). Or compare two runs' "
                    "output buffers with the KernelScope MCP tool h5_diff "
                    "{path_a, dataset_a, path_b, dataset_b}.")


#: Modal's cap on what one item's GPU dispatch returns (kernelbox._gpu_client._MAX_RESPONSE_BYTES).
#: A copy, because importing _gpu_client imports the Modal SDK; tests/test_inline_return_cap.py
#: checks that the two agree.
_MODAL_REPLY_ITEM_BYTES = 64 << 20


def _max_return_total_bytes(st) -> int:
    """The raw inline bytes one item may return: the worker's cap, and where the GPU is Modal's (a
    router whose GPU backend is Modal, addressed directly or not) the most whose base64 fits
    Modal's reply cap of an item (_MODAL_REPLY_ITEM_BYTES, _gpu_client's), less 8 MiB for the rest
    of the result, because that cap refuses a larger reply after the GPU work."""
    # imported here: the router reaches the run modules lazily, as validate does
    from kernelbox import _run_returns
    cap = _run_returns._MAX_RETURN_TOTAL_BYTES
    if st.settings.gpu_backend == "modal":
        cap = min(cap, _MODAL_REPLY_ITEM_BYTES * 3 // 4 - (8 << 20))
    return cap


#: The capabilities of run fields that reach a store: staged inputs, and returns kept for fetch_blob.
_STORE_FIELD_CAPS = ("run_cubin_seed_file", "run_cubin_seed_artifact", "run_cubin_expected_file",
                     "run_cubin_cubin_file", "run_cubin_return_head", "run_cubin_return_volume")


def _unavailable_instead(caps: dict, takes_source: bool = True) -> dict:
    out = {}
    for name in ("profile_cubin", "profile_cubin_batch"):
        if caps.get(name) is False:
            out[name] = (_NO_NCU_INSTEAD if "profile_unavailable" in caps
                         else _KSCOPE_NCU)
    if caps.get("disassemble_kernel") is False:
        out["disassemble_kernel"] = _sass_instead(caps, takes_source)
    if caps.get("run_harness") is False:
        out["run_harness"] = _HARNESS_INSTEAD
    return out


def _capture_recipe(tool_form: str, cmds: tuple) -> str:
    return (f"{tool_form}, on the KernelScope MCP in Everything. From a checkout run "
            + " then ".join(cmds))


def _source_recipe(st, caps: dict) -> str:
    if validate.unjailed_source_refusal(st, "kernel_source") is not None:
        return ("This server takes no source. Build the cubin elsewhere, then use "
                "sass_analyze(cubin_b64, arch).")
    if caps.get("disassemble_kernel"):
        return ("Use disassemble_kernel with kernel_source and target_arch to compile "
                "on the CPU without launching a GPU.")
    return ("For a GPU run, add return_compiled={sass: 'spans', resources: true, cubin: true} "
            "to the kernel_source item. Read compiled in the reply. On Modal the run is billed.")


def _before_you_run(st, status: dict, catalog: dict) -> dict:
    """What a first GPU call needs and no reply says until too late: the
    default GPU, whether NCU is there, and a cold machine's wait and cost."""
    caps = status.get("capabilities") or {}
    out = {"gpu_type": _gpu_type_note(catalog)}
    why = caps.get("profile_unavailable")
    if caps.get("profile_cubin") and catalog.get("local_probe_error"):
        prof = ("Your tier permits profile_cubin (Nsight Compute), but the local GPU probe "
                "failed. Tools marked available describe your permissions. Running or "
                "profiling a kernel still requires a working GPU.")
    elif caps.get("profile_cubin"):
        prof = "profile_cubin (Nsight Compute) is available to you."
    elif why:
        prof = ("NCU profiling (profile_cubin) is not available on this "
                f"deployment: {str(why).rstrip('.')}.")
    else:
        prof = ("profile_cubin (Nsight Compute) is admin-only on this "
                "server (its ncu runs as root through sudo, KBOX_NCU_SUDO=1): "
                "your tier cannot use it here; any tier may on a Modal "
                "deployment or a server whose ncu does not run as root.")
    if not caps.get("profile_cubin"):
        prof += (" Instead, time with run_cubin's benchmark, and find where the "
                 "cycles go with the ktime and sass_trace tools of a "
                 "KernelScope serve's /mcp.")
        if not why:
            prof += " " + _KSCOPE_NCU
    out["profiling"] = prof
    out["blocking_calls"] = _blocking_calls_note(st)
    from kernelbox.backends import get_config
    if get_config().gpu == "modal":
        placement = st.server_config.get("placement_s", st.settings.placement_s)
        try:
            out["cold_gpu"] = _cold_gpu_note(float(placement), catalog)
        except Exception as e:                           # noqa: BLE001 — advisory
            out["cold_gpu"] = ("unknown here (%s): see kbox_help('server_status') "
                               "for placement_s" % type(e).__name__)
    return out


def _blocking_calls_note(st) -> str:
    n = float(getattr(st.settings, "sync_pending_s", 0.0) or 0.0)
    tools = "run_cubin, run_cubin_batch, run_harness and profile_cubin[_batch]"
    if n <= 0:
        return (f"{tools} wait for their result: this server never answers "
                "pending (KBOX_MCP_SYNC_PENDING_S is 0).")
    return (f"{tools} still running after {n:g} s (or the call's wait_s) answer "
            "{pending: true, submission_id}: the run goes on, batch_result "
            "collects it, batch_cancel stops it, and a server restart or deploy "
            "loses it.")


def _gpu_type_note(catalog: dict) -> str:
    """What an omitted gpu_type runs on, and which types this caller may name
    (a standard token only the opened ones, not even the default's name)."""
    ran = ("A result's gpu.device_name and gpu.sm_arch name the GPU that "
           "ran; gpu.gpu_type_requested is there only when you named one. "
           "gpu.note says when the board is not the catalog's Modal board "
           "for that type. \"H100\" is always an H100 board and \"H200\" an "
           "H200. A local box's gpu_catalog row names its own "
           "board (facts.device_name), so there the note only says it "
           "differs from Modal's.")
    probe = catalog.get("local_probe_error")
    if probe:
        return (f"this server's GPU probe failed ({str(probe).rstrip('.')}), "
                "so it cannot say which GPU a run lands on and no gpu_type "
                "is selectable; server_status says more. " + ran)
    default = catalog.get("omitted_gpu_type_runs_on",
                          catalog.get("default_gpu_type"))
    sel = [g.get("gpu_type") for g in catalog.get("gpus") or []
           if g.get("selectable")]
    text = (f"an omitted gpu_type runs on {default}, this server's default "
            "(gpus.omitted_gpu_type_runs_on), whatever arch you built for: "
            "a cubin for another arch fails to load. ")
    if not sel:
        text += ("Your tier can name no gpu_type here (no gpus[] entry is "
                 "selectable), so omit it and build for the default's arch. ")
    else:
        text += (f"To run elsewhere, name a gpu_type gpus[] marks selectable "
                 f"({', '.join(map(str, sel))}). ")
        # The label, not runs_on: a local box's runs_on can be a board name.
        if catalog.get("default_gpu_type", default) not in sel:
            text += (f"{default} itself is not selectable at your tier: omit "
                     "gpu_type to run on it. ")
    return text + ran


def _cold_gpu_note(placement_s: float, catalog: dict) -> str:
    from kerneltools.gpu_catalog import idle_tail_line
    from kernelbox import _gpu_warm as eg        # the bounds, without Modal
    # the served catalog's price, which a non-Modal backend leaves out (and so this cost)
    price = next((g.get("price_per_hour_usd") for g in catalog.get("gpus") or []
                  if g.get("gpu_type") == "B200"), None)
    cost = (f" (the longest window {idle_tail_line(price, 'B200', eg.GPU_WARM_MAX_S)[1]})"
            if isinstance(price, (int, float)) and not isinstance(price, bool) else "")
    return (
        "A call to a GPU with no machine up first waits for Modal to start "
        "one: often seconds, but a cold B200 can take 3-5 minutes. The server "
        f"waits up to {placement_s:g} s for that (server_status "
        "config.placement_s) on top of the run's own budget "
        "(config.gpu_task_timeout_s), so the wait is not charged to the run; "
        "Modal bills a GPU while its machine is up, not while you wait for "
        "one. Runs on the untrusted lane use single-use machines, so any call "
        "can start cold. server_status().your_posture names your lane. "
        "Trusted pools stay billed while idle after a run (normally 5 s, plus "
        "shutdown time). Check window_s and idle_tail_usd with "
        "gpu_warm(action='status'). For trusted pools, keep_warm_s on "
        "run_cubin_batch, submit_cubin_batch or gpu_warm(action='set') changes "
        "the shared window until reset or redeploy. Use 0.."
        f"{eg.GPU_WARM_MAX_S} s. Modal applies a {eg.GPU_WARM_OFF_WINDOW_S} s floor"
        + cost + ".")


def _sass_block() -> dict:
    """server_status's SASS fields: which SASS tools work here (their capabilities) and what the
    editor has loaded (sass_fastload). The capabilities come first: their import waits until the
    SASS package has finished loading, which another thread may still be doing, and sass_fastload
    read a partly loaded package as an error (AttributeError: partially initialized module)."""
    capabilities = sass_tools._sass_capabilities()
    return {"fastload": _sass_fastload(), "capabilities": capabilities}


def _slow_status_work(boot=None) -> dict:
    """The calls of server_status and kbox_orient that load a module or a bundle the first time,
    made here so that they never run on the event loop, where the first status made them while
    every other caller waited. With cuda-edit on the host, the SASS capabilities import
    sass_sched and open its bundle (sched_unavailable_reason), and the seed patterns import NumPy:
    with cold files on a busy box that took seconds. -> _sass_block(). The GPU's driver is not
    among them: a status never loads it (locality_facts), and kbox_orient probes it on its own."""
    # Keep the original router metric scoped to the capability probe.
    # Neither the rest of the warm-up nor a later retry changes this record.
    started = time.monotonic()
    try:
        sass = _sass_block()
    except BaseException as exc:
        if boot is not None:
            boot["sass_probe_error"] = type(exc).__name__
        raise
    if boot is not None:
        boot["sass_probe_s"] = round(time.monotonic() - started, 3)
    _seed_pattern_names(), _seed_tuning_names(), _seed_digest_names()
    _sanitizer_tools(), _result_spill_budget(), _result_spill_methods()
    profile_tools.profile_admin_only_here()
    return sass


class StatusWork:
    """One run of _slow_status_work on a thread of its own (kbox-status-warmup), shared by the boot's
    warm-up and every status that comes while it runs (st.status_work). ``result`` is a Future of
    its SASS block, or of its failure, which the run logs once; ``ended`` is when it ended.
    ``after_failure`` is the failure of the run before it, ``after``, when that one failed: this
    run retries it, and the capabilities a status reports meanwhile are older than that failure."""

    def __init__(self, after: "StatusWork | None" = None, *, boot=None):
        self.started = time.monotonic()
        self.ended: float | None = None
        self.result = concurrent.futures.Future()
        self.said_stuck = False
        self.after_failure = after.failure() if after is not None else None
        self._awaited = None
        threading.Thread(target=self._run, args=(boot,), name="kbox-status-warmup", daemon=True).start()

    def failure(self) -> "str | None":
        """The run's failure, as the log and a status say it, or None while it runs or once it has
        succeeded."""
        if not self.result.done() or self.result.exception() is None:
            return None
        failure = self.result.exception()
        return f"{type(failure).__name__}: {failure}"

    def _run(self, boot) -> None:
        # The log says a failure once for each run of the same one in a row, since a status retries
        # a failed run every STATUS_REFRESH_S (at once before any run has succeeded), and says when
        # a run succeeds after one.
        try:
            sass = _slow_status_work() if boot is None else _slow_status_work(boot)
        except BaseException as exc:  # noqa: BLE001 - a status answers with it
            failure = exc if isinstance(exc, Exception) else RuntimeError(f"{type(exc).__name__}: {exc}")
            said = f"{type(failure).__name__}: {failure}"
            if said != self.after_failure:
                log.warning("server_status could not load the SASS tools or the run vocabularies: %s "
                            "(said once while each retry fails the same way)", said)
            self.ended = time.monotonic()
            self.result.set_exception(failure)
        else:
            if self.after_failure is not None:
                log.warning("server_status loaded the SASS tools and the run vocabularies again, "
                            "after: %s", self.after_failure[:300])
            self.ended = time.monotonic()
            self.result.set_result(sass)

    def awaited(self) -> "asyncio.Future":
        """The run's Future as the running event loop sees it, made once and shared by every status
        that waits for it: a status that stops waiting then leaves nothing on the run (asyncio.shield
        takes its callback back), and the run's failure counts as read even when no status is left
        to read it, so asyncio never logs it as never retrieved."""
        loop = asyncio.get_running_loop()
        if self._awaited is None or self._awaited.get_loop() is not loop:
            self._awaited = asyncio.wrap_future(self.result, loop=loop)
            self._awaited.add_done_callback(_read_failure)
        return self._awaited


def _read_failure(done: "asyncio.Future") -> None:
    if not done.cancelled():
        done.exception()


def start_status_warmup(st, *, boot=None) -> StatusWork:
    """Share boot work with the first status while the server starts accepting requests."""
    st.status_work = StatusWork(boot=boot)
    return st.status_work


#: The SASS block of this call, made off the event loop by _probe_off_loop for server_status and
#: kbox_orient to read; unset on a direct call, which makes it in place.
_probed = contextvars.ContextVar("kbox_status_probed", default=None)
#: How long a status may wait for that work, counted from the work's start as a call's wait for the
#: GPU's driver probe is (s): after it a status answers at once that the server is still warming up,
#: so no status waits longer than this. The first status took 15 s and more on a busy box
#: with cold files.
STATUS_WARMUP_WAIT_S = 20.0
#: Work in flight for longer than this is taken for stuck (s): a status then says that it is taking
#: longer than it should, and the log says so once.
STATUS_PROBE_STALE_S = 60.0


#: How old the last run may get before a status starts another, off the loop (s): a capability that
#: comes after the first run, such as the sass_sched bundle an install adds, shows on the first
#: status after that refresh ends. The status that starts it, and every status while it runs,
#: answers at once from the run before.
STATUS_REFRESH_S = 30.0


async def _probe_off_loop(st) -> None:
    """The prepare step (registry.tool) of server_status and kbox_orient: _slow_status_work off the
    event loop, so that each then runs on the loop with every slow part done. One run is in flight
    at a time (st.status_work, which the boot's warm-up starts), and every status that comes while
    it runs shares it, so a hung import holds one thread, never one per status. Once a run has
    succeeded (st.status_good), a status takes no thread at all: it answers on the loop from that
    run's SASS block and the editor's sass_fastload as it is now, so a status never waits behind GPU
    work that fills the loop's worker threads; and once the last run ended more than
    STATUS_REFRESH_S ago, it starts another, which the statuses after it answer from. Before any run
    has succeeded, a status waits for the run in flight: when the run fails, the call answers with
    the failure, never making that work again on the event loop, and the next status starts another
    run; when the run has not ended within STATUS_WARMUP_WAIT_S of its start, the call answers that
    the server is still warming up, at once for a status that comes later than that."""
    work = st.status_work
    ended = work is not None and work.result.done()     # read once: a run may end meanwhile
    if ended and work.result.exception() is None:
        st.status_good = work
    good = st.status_good
    if good is not None:
        now = time.monotonic()
        stuck = not ended and now - work.started > STATUS_PROBE_STALE_S
        if ended and now - work.ended > STATUS_REFRESH_S:
            st.status_work = StatusWork(after=work)
        elif stuck and not work.said_stuck:
            work.said_stuck = True
            log.warning("server_status's refresh of the SASS tools and the run vocabularies has run "
                        "%.0f s and not ended; every status answers from the run before, which ended "
                        "%.0f s ago, until it does", now - work.started, now - good.ended)
        block = dict(good.result.result(), fastload=_sass_fastload())
        # the refresh hangs, or it failed, or it retries one that failed: the answer says how old
        # the capabilities are when it is made (server_status_tool), after kbox_orient's wait for
        # the GPU's driver too
        if stuck or (ended and work is not good) or (not ended and work.after_failure is not None):
            block["made_at"] = good.ended
        _probed.set(block)
        return
    if work is None or ended:      # none yet, or the last one failed
        work = st.status_work = StatusWork(after=work)
    age = time.monotonic() - work.started
    if not work.result.done() and age > STATUS_PROBE_STALE_S:
        if not work.said_stuck:
            work.said_stuck = True
            log.warning("server_status's slow work has run %.0f s and not ended; every status "
                        "answers that the server is warming up until it does", age)
        raise RuntimeError(
            "warming up: server_status is still loading the SASS tools and the run vocabularies, "
            f"for {age:.0f} s so far, which is longer than it should take; ask again later")
    left = STATUS_WARMUP_WAIT_S - age
    if left > 0:
        try:
            # shielded: a status that stops waiting never cancels the work the others share
            await asyncio.wait_for(asyncio.shield(work.awaited()), left)
        except Exception:  # noqa: BLE001 - the wait's deadline or the work's own failure, told apart below
            pass
    # Whether the run has ended tells the deadline from the work's own failure: since Python 3.11
    # asyncio.TimeoutError is TimeoutError, which the work itself may raise.
    if not work.result.done():
        raise RuntimeError(
            "warming up: server_status is still loading the SASS tools and the run vocabularies "
            f"({time.monotonic() - work.started:.0f} s so far); ask again in a few seconds")
    failure = work.result.exception()
    if failure is not None:     # the run has logged it
        raise RuntimeError("server_status could not load the SASS tools or the run vocabularies: "
                           + f"{type(failure).__name__}: {failure}"[:300])
    _probed.set(work.result.result())


async def _prepare_orient(st) -> None:
    """kbox_orient's prepare step: server_status's, since it reports a status, and the GPU's
    driver probe for the catalog it lists, both off the event loop. The probe starts first, so
    that its bound and the status's run side by side, and the wait for the probe after the status
    ends at the same bound after kbox_orient's start, even for a probe that only starts then, as
    one does when a cached failure of the driver's has expired meanwhile: kbox_orient waits for
    one bound, never for one after the other, and says that bound when it cuts the wait for the
    driver short, since kbox_orient takes no time of its caller's."""
    from kerneltools import gpu_arch
    started = time.monotonic()
    _served_catalog.start_device_probe()
    await _probe_off_loop(st)
    await _served_catalog.probe_device_off_loop(
        most=gpu_arch.LOCAL_PROBE_WAIT_S - (time.monotonic() - started),
        limit_said=(f"kbox_orient waits {gpu_arch.LOCAL_PROBE_WAIT_S:g} s at most, for its "
                    "status and the driver together"))


@tool(name="kbox_orient", structured_output=True, prepare=_prepare_orient)
def kbox_orient_tool(st) -> dict[str, object]:
    """ONE call to plan a session: every tool with whether it is available at
    YOUR tier, the selectable GPUs, the limits and vocabularies you can plan
    around (batch caps, byte caps, timeouts, seed patterns, priority
    classes), your tier, and the recipes — which tools in which order — for
    the common jobs. Read it before the first GPU call; kbox_help(<tool>) is
    the long form of any tool. before_you_run says which GPU an omitted
    gpu_type means, whether you can profile, and what a cold GPU costs in
    time and money. Reply: {ok, your, tools, gpus, limits, before_you_run,
    vocabularies, recipes, next}."""
    from kernelbox.served_catalog import served_catalog
    status = server_status_tool(st)
    caps = status.get("capabilities") or {}
    instead = caps.get("unavailable_instead") or {}
    tools = []
    for name, desc in sorted(app._tool_descriptions().items()):
        desc = str(desc or "")
        gate = caps.get(name)
        tools.append({"name": name,
                      "available": gate if isinstance(gate, bool) else True,
                      "one_line": (desc.split(". ")[0] or desc)[:200],
                      **({"instead": instead[name]} if name in instead else {})})
    # how old the capabilities behind tools[].available are, when the last check of them failed
    age = ({"sass_capabilities_age_s": status["sass_capabilities_age_s"]}
           if "sass_capabilities_age_s" in status else {})
    limits = {k: v for k, v in caps.items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}
    limits["rate_limit_rpm"] = st.server_config.get("rate_limit_rpm")
    vocabularies = {k: v for k, v in caps.items() if isinstance(v, list)}
    gpus = served_catalog(admin=auth._is_admin())
    return {
        "ok": True,
        "your": {"tier": status.get("your_tier"), "agent": status.get("agent"),
                 "posture": status.get("your_posture"),
                 "batching": "many cells per item, many items per call: "
                             "kbox_help('batching')",
                 "priority_classes": list(validate._PRIORITY_CLASSES),
                 "whole_step": "set whole_step=true on a run call only if its "
                               "results alone let you resume your work (one run, "
                               "one A/B, one ktime capture): with at most "
                               "limits.short_lane_items items it then goes ahead "
                               "of queued campaign batches. Never split a larger "
                               "step into several such calls.",
                 **({"client": status["your_client"]}
                    if "your_client_state" in status else {})},
        "tools": tools,
        **age,
        "gpus": gpus,
        "limits": limits,
        "before_you_run": _before_you_run(st, status, gpus),
        "vocabularies": vocabularies,
        "recipes": {
            "run a cubin": "gpu_catalog -> run_cubin_batch (items per "
                           "kbox_help('run_cubin'), plan per kbox_help('plan'))",
            "check against PyTorch": "run_harness, where tools lists it "
                                     "available (your own Python test file; "
                                     "its contract, an example and what its "
                                     "benchmark times: kbox_help('harness'))",
            "fire and poll": "submit_cubin_batch -> batch_status(submission_id, wait_s=30) "
                             "(returns when the job ends) until terminal -> batch_result",
            "big outputs": (
                "outputs[].return = {mode: 'volume'} -> fetch_blob(path) pages "
                "(whole buffer up to 256 MiB; max_bytes takes a prefix, "
                "flagged truncated: true); {mode: 'none'} for pass/fail only"
                if caps.get("fetch_blob") and caps.get("run_cubin_return_volume") else
                "Use outputs[].return = {mode: 'inline', max_bytes: 4096} for up to "
                "4 KiB. Use {mode: 'none'} with expected to check the result without "
                "returning the buffer."),
            "profile a cubin": "profile_cubin (not on every "
                               "deployment: before_you_run.profiling says; "
                               "read summary_header first: "
                               "it states the clock and cache frame; "
                               "kbox_help('profile_cubin') says what NCU cannot see)",
            "see the SASS of your source": _source_recipe(st, caps),
            "SASS": "sass_analyze(cubin_b64, arch) -> sass_lookup(opcode, arch) -> "
                    "sass_reschedule / sass_resize (capabilities.sass_* say which are live)",
            # KernelScope's capture verbs: not tools of this server, but the
            # next step once a kernel runs here (kbox_help('overview'))
            **{key: _capture_recipe(tool_form, cmds)
               for key, tool_form, cmds in _CAPTURE_RECIPES},
            "the whole loop": "Read kbox_help('overview') and kbox_help('traps'). See docs/examples.md "
                              "for experiments and the KernelScope MCP help topic loop in Everything.",
        },
        "next": "kbox_help('overview'); kbox_help('errors') before writing a retry loop",
    }


@tool(name="kbox_help", structured_output=True)
def kbox_help_tool(topic: Annotated[object, Field(
        description="One topic name, a comma-separated string of names, or "
                    "a list of names (several docs in one call). Omit it "
                    "to list every topic.")] = None) -> dict[str, object]:
    """Return the long-form doc of a tool or a concept topic. Tool
    descriptions stay short; read the full doc here when you need it. Pass
    one topic, a comma-separated string or a list to fetch several in one
    call, or no topic to list them all. Start with
    'overview,run_cubin,plan,errors,traps' in one call, and read 'sass' before
    you write or edit SASS. 'run_cubin' is the
    item schema's short form and lists its sections ('run_cubin.outputs',
    'run_cubin.benchmark', ...; together they are the whole schema); every
    tool name is a topic too (a tool without a long form
    returns its description). A reply with several topics holds what fits
    in about 40 KB (the first topic comes back whole unless the rest of the
    reply leaves no room); the rest are named in more, to ask for in
    another call. One call takes at most 96 topics and lists at most 10
    unknown names. Reply: one topic -> {ok,
    topic, doc}; several -> {ok, docs: [{topic, doc}], more?, note?,
    unknown?, unknown_count?, available_topics?}; none -> {topics, hint};
    an unknown topic or too many -> {ok: false, error, topics}."""
    table = mcp_help.topics()

    def _all_topics() -> list[str]:
        return sorted(set(table) | set(app._tool_descriptions()))

    if topic is None or (isinstance(topic, str) and not topic.strip()):
        return {
            "topics": _all_topics(),
            "hint": (
                "call kbox_help(topic) with one or more of the listed "
                "topics. Start with 'overview,run_cubin,plan,errors,traps' "
                "in one call; 'run_cubin' lists its sections "
                "(run_cubin.<section>). A reply with "
                "several topics holds what fits in about 40 KB (the first "
                "topic comes back whole unless the rest of the reply "
                "leaves no room); the rest are named in more, to ask for "
                "in another call."),
        }
    if isinstance(topic, list):
        raw_items = topic
    elif isinstance(topic, str):
        if "," in topic:
            raw_items = [t.strip() for t in topic.split(",") if t.strip()]
        else:
            raw_items = [topic.strip()]
    else:
        return {
            "ok": False,
            "error": (
                f"topic must be a topic name, a comma-separated string of "
                f"names or a list of names, not {type(topic).__name__}; "
                f"call kbox_help() with no topic to list them"),
            "topics": _all_topics(),
        }
    if not raw_items:
        return {
            "topics": _all_topics(),
            "hint": ("the topic list is empty: pass at least one of the "
                     "listed topics, e.g. 'overview'."),
        }

    def _resolve(name: object) -> tuple[str | None, str | None, str | None]:
        """-> (topic, doc, error), exactly one of doc and error set."""
        if not isinstance(name, str):
            return None, None, (
                f"each topic must be a string, not {type(name).__name__}")
        key = name.strip().lower()
        if not key:
            return None, None, ("empty topic name: drop it, or omit topic "
                                "to list every topic")
        if key in table:
            return key, table[key], None
        # A tool without a long form: its description.
        short = app._tool_descriptions().get(key) or None
        if short is not None:
            return key, short, None
        if key in mcp_help.GUIDES:
            return None, None, (f"the {key} guide is not installed on this server: "
                                f"KernelScope's help {{topic: \"{key}\"}} serves it too")
        for cand in table:
            if cand in mcp_help.GUIDES:
                continue
            if cand.startswith(key) or key.startswith(cand):
                return cand, table[cand], None
        return None, None, (f"unknown topic {_echo(name)}: pick one of "
                            f"the listed topics (each tool name is a topic "
                            f"too)")

    if len(raw_items) > HELP_MAX_TOPICS:
        return {
            "ok": False,
            "error": (f"{len(raw_items)} topics asked; one kbox_help call "
                      f"takes at most {HELP_MAX_TOPICS}. Ask for them in "
                      f"several calls."),
            "topics": _all_topics(),
        }

    if len(raw_items) == 1:
        resolved, doc, err = _resolve(raw_items[0])
        if resolved is None:
            return {
                "ok": False,
                "error": err,
                "topics": _all_topics(),
            }
        return {"ok": True, "topic": resolved, "doc": doc}

    # Topics go in, in the order asked, while the reply fits HELP_REPLY_CAP_BYTES;
    # one that does not is named in ``more`` and the next ones are still tried.
    # The first may use up to HELP_REPLY_LIMIT_BYTES.
    found: list[dict] = []
    unknown: list[dict] = []
    seen: set[str] = set()
    for raw in raw_items:
        resolved, doc, err = _resolve(raw)
        if resolved is None:
            unknown.append({"requested": _echo(raw, quote=False),
                            "error": err})
        elif resolved not in seen:
            seen.add(resolved)
            found.append({"topic": resolved, "doc": doc})
    out: dict = {"ok": not unknown, "docs": []}
    if unknown:
        out["unknown"] = unknown[:HELP_UNKNOWN_SHOWN]
        if len(unknown) > HELP_UNKNOWN_SHOWN:
            out["unknown_count"] = len(unknown)
        out["available_topics"] = _all_topics()
    skipped: list[str] = []

    def _set_more(more: list[str]) -> None:
        out.pop("more", None)
        out.pop("note", None)
        if more:
            out["more"] = more
            out["note"] = (_HELP_MORE_NOTE if out["docs"]
                           else _HELP_MORE_ALONE_NOTE)

    for i, entry in enumerate(found):
        out["docs"].append(entry)
        # Measured with every topic not yet in: the final ``more`` is no longer.
        _set_more(skipped + [e["topic"] for e in found[i + 1:]])
        cap = (HELP_REPLY_CAP_BYTES if len(out["docs"]) > 1
               else HELP_REPLY_LIMIT_BYTES)
        if _reply_bytes(out) > cap:
            out["docs"].pop()
            skipped.append(entry["topic"])
    _set_more(skipped)
    return out


def _echo(name: object, *, quote: bool = True) -> str:
    text = name if isinstance(name, str) else repr(name)
    if len(text) > HELP_ECHO_CHARS:
        text = (text[:HELP_ECHO_CHARS]
                + f"... ({len(text)} characters)")
    return repr(text) if quote else text


#: The client keeps about 50 KB of a tool's text and saves the rest to a file
#: an MCP-only agent cannot read: a reply of several topics stays under this.
HELP_REPLY_CAP_BYTES = 40_000
#: Any reply, whatever was asked (the first topic of several comes back whole within it).
HELP_REPLY_LIMIT_BYTES = 48_000
#: Every topic fits (about 70).
HELP_MAX_TOPICS = 96
HELP_UNKNOWN_SHOWN = 10
HELP_ECHO_CHARS = 60

_HELP_MORE_NOTE = ("the topics in more did not fit in this reply (about "
                   "40 KB); ask for them in another kbox_help call")

_HELP_MORE_ALONE_NOTE = ("the topics in more did not fit in this reply "
                         "beside the rest of it; ask for each one alone in "
                         "another kbox_help call")


def _reply_bytes(out: dict) -> int:
    # FastMCP sends a dict result as this JSON text.
    import pydantic_core
    return len(pydantic_core.to_json(out, fallback=str, indent=2))


def _seed_pattern_names() -> list:
    from kerneltools import run_echoes
    return list(run_echoes.PATTERNS)


def _seed_tuning_names() -> list:
    """The recipe keys this worker understands, then the values newer than their key."""
    from kerneltools import run_echoes
    return (list(getattr(run_echoes, "TUNING_KEYS", ()))
            + list(getattr(run_echoes, "TUNING_VALUES", ())))


def _seed_digest_names() -> list:
    from rsi_core import digest
    return list(digest.available())


def _sanitizer_tools() -> list[str]:
    try:
        from kernelbox.run_sanitizer import TOOLS
    except Exception:
        return []
    return list(TOOLS)


def _result_spill_budget() -> int:
    from kernelbox.result_spill import SPILL_BUDGET_BYTES
    return int(SPILL_BUDGET_BYTES)


@functools.lru_cache(maxsize=1)
def _result_spill_methods() -> frozenset:
    # Memoized: parsing modal_sandbox.py takes ~20 ms, and status polls run on the event loop.
    try:
        from kernelbox.result_spill import spilling_gpu_methods
        return spilling_gpu_methods()
    except Exception:
        return frozenset()


def _grid_symbol_names() -> list:
    from kernelbox import launch_plan
    return list(launch_plan.GRID_SYMBOLS)


def _l2_side_arches() -> tuple:
    from rsi_core.arches import L2_SIDE_ARCHES
    return L2_SIDE_ARCHES


def _place_policy_names() -> list:
    # The alias 'both' is not in POLICIES: a client learns the canonical 'stripe'.
    from kernelbox.locality import POLICIES
    return sorted(POLICIES)


def _short_lane_items(st) -> int:
    q = getattr(st, "gpu_queue", None)
    return q._short_items if isinstance(q, gpu_queue._PriorityGPUQueue) else 0


def _sass_fastload() -> dict:
    # server_status never imports the solver itself, so it reads the editor from sys.modules once a
    # SASS call loaded it. One name, which the kerneltools move retargets; the test
    # test_sass_fastload_status.py fails if it and the loaded package ever part.
    import sys
    se = sys.modules.get("kerneltools.sassedit")
    if se is None:
        return {"engines": {}}
    try:
        return se.cold_start()
    except Exception as e:                                 # noqa: BLE001
        return {"engines": {}, "error": "%s: %s" % (type(e).__name__, e)}


def _your_posture(st) -> dict:
    """The caller's default GPU lane and what it costs; tier is separate."""
    from kernelbox.backends import get_gpu
    if type(get_gpu()).__name__ != "ModalGPU":
        granted = run_tools.trusted_posture_granted(st)
        return {"default": "trusted" if granted else "untrusted",
                "trusted_allowed": granted,
                "why": "this server runs on its local GPU, where posture "
                       "changes nothing; session=true groups a batch in one "
                       "worker (kbox_help('batching'))"}
    if run_tools.trusted_posture_granted(st):
        # Present only while some trusted profiles run single-use or may, by the checks
        # _gpu_client.trusted_profile_batch_on_modal_gpu makes (_gpu_client.warm_profiles_note).
        from kernelbox import _gpu_client
        scope, note = _gpu_client.warm_profiles_note()
        profiles = {None: "runs and NCU profiles reuse warm machines",
                    "some": "runs and NCU profiles reuse warm machines, with the "
                            "exceptions warm_profiles names",
                    "all": "runs reuse warm machines, while NCU profiles run "
                           "single-use for now (warm_profiles says why)"}[scope]
        out = {"default": "trusted", "trusted_allowed": True,
               "why": f"Because your token is on the server's trusted list, {profiles}. "
                      "Compatible items can share one worker session. "
                      "Use posture='untrusted' to isolate one call."}
        if note:
            out["warm_profiles"] = note
        return out
    return {"default": "untrusted", "trusted_allowed": False,
            "why": "Your token is not on the server's trusted list "
                   "(KBOX_TRUSTED_POSTURE_AGENTS). Each Modal batch gets "
                   "one single-use container with separate worker sessions "
                   "for its items. See kbox_help('batching')."}


@tool(name="server_status", structured_output=True, prepare=_probe_off_loop)
def server_status_tool(st) -> dict[str, object]:
    """Report this server's state for your token: uptime, code version,
    config, tier and capabilities. Branch on ``capabilities`` before an
    admin-gated or optional call. ``sass_fastload`` says whether the SASS
    tools started warm ("hit", "loaded") or "built" cold: cold is only
    slower on the first SASS call and never changes an answer.
    kbox_help("server_status") explains every field and state.

    Always present: uptime_s, code_version, started_at, stale_code, config,
    backends, artifact_store, batch_jobs ({open: unfinished async
    submissions, a count: a deploy would lose them}), sass_fastload,
    your_tier, your_class, your_posture, storeless (true when this server
    keeps no store: no staging, artifact store or CompileIQ, and NCU reports
    and power series come back inline), locality and capabilities.

    The SASS tools' capabilities come from a check the server makes again,
    off the event loop, once its last one is 30 s old. When that check has
    failed, runs past a minute or retries one that failed,
    ``sass_capabilities_age_s`` says how old (s) the capabilities a status
    (and kbox_orient's tools list) reports are; the server's log says why.

    ``locality`` (format locality@1, kbox_help('locality')) is what the
    driver says about the GPUs' locality domains (the two die sides of a
    B200 or B300), read without a CUDA context. On a local GPU, ``state``
    is ``reading`` (the first read, in a child process, is still out: ask
    again), ``ready`` or ``unknown`` (``message`` says why; a minute later
    the server reads again). A ready block
    has kernel_driver (the kernel-mode driver, e.g. "620.70.06"),
    kernel_driver_branch, driver_api (cuDriverGetVersion, the user-mode
    driver's, which a cuda-compat library raises over an older kernel
    driver) and one row
    per GPU in ``gpus``: index, name, cc, sm_count, domains,
    sms_per_domain (the guaranteed SMs of each domain), granularity
    ({minimum, recommended} bytes for a buffer on one domain),
    domain_sms (per domain the SMs exec_side's split gives: guaranteed,
    and with_supplemental on the R620 driver API), any_sms (exec_side
    "any": every domain's guaranteed SMs) and locality_sreg (whether
    %locality_domain_id reads true values there: driver API 13050 or
    later, two domains and sm_100 or later), with locality_sreg_why.
    A field that could not be read is null, and ``<field>_why`` says why.
    On Modal ``state`` is ``remote``: Modal's driver is not read from this
    server, and ``message`` says what that means for the locality
    registers (kbox_help('locality'), kbox_help('exec_side')).

    ``code_version`` is the git commit this SERVER PROCESS started from plus
    a dirty flag, and ``stale_code`` is true when a source file changed after
    that start; ``stale_hint`` then says what to do. A stdio MCP server is
    spawned once per session and keeps running its old code, so check these
    before you trust that a fix reached this server.

    ``config`` holds the server's limits (rate_limit_rpm, gpu_eval_timeout_s,
    gpu_task_timeout_s, placement_s, submission_timeout_s, max_queue_depth,
    ...). On Modal a GPU call may wait ``placement_s`` seconds for a machine
    to start, ON TOP of ``gpu_task_timeout_s`` for the run: a cold B200 can
    take 3-5 minutes before the run begins, and that wait is not charged to
    the run.
    ``your_tier`` is admin, standard or person (a token one serve uses for
    many people, each with its own X-Kbox-Client: it compiles, runs and
    profiles, reaches only its own jobs and no store); ``your_class`` is the scheduling
    class of your token (human or llm). ``your_posture`` is the GPU lane
    your runs take when they name no posture. On Modal, ``trusted`` can
    reuse warm machines and group compatible items in a worker session.
    An ``untrusted`` batch gets one single-use container with separate
    sessions for its items. A standard token can be trusted.

    ``capabilities`` maps a feature or tool name to bool | int | list | dict:
    a bool is a tool or feature gate, an int a limit, a list a vocabulary
    (the accepted values). An admin-gated tool reads false at the standard
    tier: branch on it rather than call and get a PermissionError. So does
    every tool a storeless server does not offer, or a person token may not
    call (artifact_*, the blob tools, compileiq_*).
    run_cubin_phased_timing is a dict: the benchmark.phased settings schema
    (kbox-phased@1) with the bounds and defaults this server enforces.

    On a local backend, admins also see ``profiler_serialization``: ``available`` is null
    before the first profile, then a boolean; ``reason`` explains unavailable host locks.
    Profiling remains available when serialization is unavailable.

    CONDITIONAL keys (read them with .get()): gpu_queue (when the server
    runs its GPU queue: admins see who holds the slots, everyone else
    counts); boot (on Modal: the router container's start as unix times,
    container_start, image_ready, module_ready (the router's module
    imported), body_start (Modal called its web function), imports_done and
    app_ready. Its startup block reports phase durations in seconds. On a
    router that scales to zero, imports and store reads overlap. store_wait_s
    measures the time still waiting for those reads after registration.
    That router also reports first_lookups_s and
    sass_probe_s, the seconds of the lookups made for its first request,
    or first_lookups_error and sass_probe_error, an exception's type, and
    trusted_studio_overlap, present when some agent ids are on both
    KBOX_TRUSTED_POSTURE_AGENTS and KBOX_MCP_STUDIO_AGENTS: how many, each
    one's calls taking the single-use lane); your_stats (the submission tracker is on and you are not
    anonymous: recent is the last five runs, by_tool each tool's counts
    and last run); submissions (the tracker is on and you are admin);
    sass_capabilities_age_s (the last check of the SASS tools failed, runs
    past a minute or retries one that failed: how old, in s, the SASS
    capabilities a status reports are); your_client and your_client_state (the request sent an X-Kbox-Client
    header: the sub-client your fair share, rate bucket and ownership are
    keyed by; state used, ignored, invalid, folded or self). Ownership is
    gpu_queue's ``mine``: without a used sub-client it means the same token
    (agent id), so agents that share a token see each other's rows as mine;
    an X-Kbox-Client header narrows it to that sub-client's rows.
    capabilities.unavailable_instead (present when profile_cubin,
    profile_cubin_batch, disassemble_kernel or run_harness reads false for
    you): what to use instead of each. NCU counters: the KernelScope MCP
    tool profile with profile "sections", "detailed", "full" or "full_no_pm" (its default
    "metrics" keeps no per-instruction page for profile_source), which
    profiles through KernelBox with KernelScope's own token; where
    profile_unavailable says this deployment has no NCU, run_cubin's
    benchmark and KernelScope's ktime and sass_trace instead. SASS:
    sass_analyze (when capabilities.sass_analyze is true), run_cubin's
    return_compiled, or KernelScope's sass_textedit {dump_only: true}.
    run_harness (false in the fast package and on a backend that is not
    Modal): a reference item named by repeat.reference, or KernelScope's
    h5_diff. kbox_orient's tools[].instead says the same.
    gpu_app (the Modal backend): the state of KernelBox's GPU app, its own
    Modal app deployed beside this router: ``importing`` (GPU runs wait for
    it; ``message`` says for how long), ``ready``, ``checking`` (its first
    state read is still out: ask again), or a refusal state with ``message``
    saying what to do; ``as_of_s`` is the age of the read it reports.

    ``sass_fastload``: what this server process paid to start its SASS
    tools (``kerneltools.sassedit.cold_start()``). It is ``{"engines": {}}``
    until a SASS tool (``sass_resize``, ``sass_reschedule``, ...) has run
    in this process. A cold state never changes an answer: a cache entry
    that does not fit this container's files, code or settings is computed
    again here, never trusted. It only costs time on the first SASS call.

    - ``engines``: one entry per "<arch>/<mode>" scheduler this process
      loaded. ``tables`` is "hit" (read from the fast-load tables the
      image baked) or "built" (built here: that arch's first schedule
      takes ~15 s longer). ``rw_synth`` is "hit", "built" (audited here,
      ~10-20 s), "kept" (this process had it already) or "none" (the arch
      has no rw_synth tier). "unknown": the engine did not say.
      ``load_s``: the load's wall seconds.
    - ``identity``: the verifier identity behind a ``verified`` verdict.
      ``baked`` is "loaded" (the image's identity bake was read),
      "not read" (no verdict has run yet), "unset" (this image has no bake),
      "unreadable" (the bake file is missing or cannot be parsed, usually
      because its build step failed), "another format" or "seal broken"
      (the file does not fit this code, or was changed: it is ignored). ``hashed`` and ``parsed``: the
      files hashed and module scans run here, ~0 on a warm image (a later image
      layer that changed files makes them grow; the first verdict then
      takes a few seconds longer). ``baked_digests`` and ``baked_reads``:
      the ones the bake answered. ``bundle_stamp`` is "used" (the image's
      ``BUNDLE.VERIFIED.json`` gave the scheduler bundle's digests),
      "none" (no stamp), "rejected" (the stamp is damaged, or the bundle's
      files or pins moved since it was written: the first verdict reads
      the bundle again, ~1.5 GB; if the bundle is no longer what its pins
      say, no edit reads verified) or "not read" (no verdict yet).
    - ``error``: present only when the state could not be read.

    See docs/modal.md in the checkout for startup and verification steps.
    """
    from kernelbox.backends import get_config as get_backend_config
    be = get_backend_config()
    status: dict[str, object] = {
        "uptime_s": round(time.time() - st.start_time, 1),
        # A stdio MCP server never reloads: this is the only visible sign its answers are old.
        **shape._code_status(st.code_version, st.started_at,
                       state._stale_code(st)),
        "config": dict(st.server_config),
        "backends": {"gpu": be.gpu},
        "artifact_store": {"enabled": st.artifact_dir is not None},
    }
    if getattr(st, "boot", None):
        status["boot"] = dict(st.boot)
    if be.gpu == "modal":
        # Never a blocking read here.
        from kernelbox import gpu_app_state
        status["gpu_app"] = gpu_app_state.status()
    if st.gpu_queue:
        raw_queue = st.gpu_queue.status
        status["gpu_queue"] = (raw_queue if auth._is_admin()
                               else gpu_tools._public_queue_status(raw_queue))
    # A deploy loses open submissions (the deploy's smoke check refuses a deploy while any is open).
    status["batch_jobs"] = {"open": st.batch_jobs.open_count()}
    if st.tracker:
        agent = auth.agent_id_var.get()
        if auth._is_admin():
            status["submissions"] = st.tracker.global_stats
        if agent != "anonymous":
            status["your_stats"] = mcp_limits.your_stats(st, agent)
    if be.gpu == "local" and auth._is_admin():
        from kernelbox.profiler_lock import serialization_status
        status["profiler_serialization"] = serialization_status()
    sass = _probed.get() or _sass_block()
    status["sass_fastload"] = sass["fastload"]
    if "made_at" in sass:     # the last refresh of the SASS capabilities hangs or failed
        status["sass_capabilities_age_s"] = round(time.monotonic() - sass["made_at"])
    status["your_tier"] = auth._agent_tier_var.get()
    status["your_class"] = auth._agent_class_var.get()
    status["your_posture"] = _your_posture(st)
    # Storeless mode (mcp/storeless.py): no store, staging or CompileIQ; its replies carry the bytes.
    status["storeless"] = bool(getattr(st.settings, "storeless", False))
    # What the driver says about locality domains (kernelbox.locality_facts): a local server reads
    # its GPUs once in a child process, never on the event loop; Modal's are read at run time.
    from kernelbox import locality_facts
    status["locality"] = locality_facts.status_block(be.gpu)
    # Echoed only when the caller sent X-Kbox-Client (MCP_AUTH.md "Sub-clients").
    client_state = auth._client_state_var.get()
    if client_state != "none":
        status["your_client"] = auth._client_sub_var.get()
        status["your_client_state"] = client_state
    # A key must respect the caller's tier: promising an admin-gated tool is the
    # failure this dict exists to prevent
    # (test_capabilities_never_promise_an_admin_gated_tool). Most keys are hints
    # that save a doomed round trip: the result's own echo is the confirmation,
    # and a client refuses a result that lacks it. Where an older GPU worker
    # (deployed apart from this server) would ignore a key, a validate gate
    # turns its result into an error.
    _is_admin = auth._agent_tier_var.get() == "admin"
    _profile_ok = (not profile_tools.profiling_unavailable(st)
                   and not profile_tools.profile_admin_only_here())
    # The tools this caller may not call here beyond the admin-only ones: a storeless server's and
    # a person token's (ephemeral_stores.refuse_tool). Each reads false.
    _refused = ephemeral_stores.refused_tools(st)
    status["capabilities"] = {
        "run_cubin_repeat": True,
        "run_cubin_salvage": True,
        "run_cubin_salvage_on_error": True,
        # KernelScope sends its default only when this key is present: an older server refuses it.
        "run_cubin_l2_start": list(l2_policy.L2_STARTS),
        "run_cubin_l2_warm_steps": True,
        # gpu_warm action='boot': a container started ahead of a run, outside the GPU queue.
        "gpu_warm_boot": True,
        "run_cubin_repeat_reference": True,
        # Gated: validate._repeat_tolerance_batch_gate.
        "run_cubin_repeat_tolerance": True,
        # Gated: validate._repeat_report_only_batch_gate.
        "run_cubin_repeat_reference_judge": True,
        "run_cubin_bench_launches": True,
        "run_cubin_bench_verify": True,
        "run_cubin_bench_clock": True,
        "run_cubin_bench_refresh": True,
        "run_cubin_bench_verify_sample": True,
        # benchmark.verify_last_launch and readback_last_launch (an older server refuses both
        # by name)
        "run_cubin_bench_verify_last_launch": True,
        "run_cubin_bench_readback_last_launch": True,
        # benchmark.span: each CTA's %globaltimer stamps give the kernel's own time
        _bench_span.SPAN_CAPABILITY: True,
        # benchmark.pre_steps: plan steps before every timed launch, outside the timing
        _BENCH_PRE_STEPS_CAPABILITY: True,
        "run_cubin_bench_poison": True,
        "run_cubin_bench_samples": True,
        _power.CAPABILITY: True,
        # The phased settings schema this server enforces (docs/design/PHASED_TIMING.md §4.3,
        # Appendix A.1), with phased_dev_caps' lifted bounds when it is on, so a client
        # validates benchmark.phased against this server's bounds, not its own copy.
        _phased.CAPABILITY: _phased_spec(),
        "run_cubin_gpu_facts": True,
        "run_cubin_repeat_digests": True,
        # Every output restored before every run; the echo is repeat.restored_outputs.
        "run_cubin_repeat_restore_all": True,
        "run_cubin_plan_globals": True,
        "run_cubin_background_step": True,
        "max_request_body_bytes": st.settings.max_request_body_bytes,
        # The raw inline bytes one item may return in all: KernelScope sizes its direct readback
        # budget under it, so a run is never refused after its GPU work for returning too much.
        "max_return_total_bytes": _max_return_total_bytes(st),
        # eval_timeout_max_s and max_output_bytes, each only where an operator raised it for
        # this caller
        **validate.raised_limits(st),
        "max_plan_steps": validate._MAX_PLAN_STEPS,
        # A kernelParams-path step (tma_desc or cooperative) is still held to 64;
        # KernelScope takes 64 from a server without the key.
        "max_plan_step_params": validate.MAX_PARAMS_PER_STEP,
        "max_run_cubin_items": validate._MAX_RUN_CUBIN_ITEMS,
        "max_profile_cubin_batch_items": profile_items._MAX_PROFILE_CUBIN_ITEMS,
        "max_code_bytes": validate._MAX_CODE_BYTES,
        "max_cubin_bytes": validate._MAX_CUBIN_BYTES,
        "max_batch_status_wait_s": float(getattr(_batch_jobs_mod, "MAX_WAIT_S", 5.0)),
        "batch_status_until": list(_batch_jobs_mod.WAIT_UNTIL),
        "submission_timeout_s": float(st.server_config.get("submission_timeout_s") or 0) or None,
        "run_cubin_seed_patterns": _seed_pattern_names(),
        # Plural 'zeros': the singular 'zero' is a pattern name.
        "run_cubin_seed_fills": ["zeros"],
        "run_cubin_seed_tuning": _seed_tuning_names(),
        "run_cubin_seed_digests": _seed_digest_names(),
        "run_cubin_grid_symbols": _grid_symbol_names(),
        "run_cubin_seed_file": True,
        "run_cubin_expected_file": True,
        # A staged cubin saves the ~0.9 s spawn-arg upload of every warm re-dispatch.
        "run_cubin_cubin_file": True,
        # A compressed cubin (3-4x) keeps a fresh dispatch under Modal's ~8 KiB
        # inline argument limit of a spawned call: 146-178 ms spawn instead of
        # 662-710 ms (a SYNC call, _gpu_client._start_call, carries 2 MiB inline).
        "run_cubin_cubin_z64": True,
        "run_cubin_return_head": True,
        "run_cubin_return_bounded": True,
        "run_cubin_return_volume": True,
        # Gated: validate._return_offset_batch_gate.
        "run_cubin_return_offset": True,
        # Derived from the hardened methods that really spill, never hardcoded: a
        # client must refuse a deploy without it before a sealed run.
        **({"result_spill": True,
            "result_spill_budget_bytes": _result_spill_budget()}
           if _result_spill_methods() else {}),
        "run_cubin_cooperative": True,
        # A gate, not a hint: an older worker ignores tma offset and encodes at the base.
        "run_cubin_tma_offset": True,
        "run_cubin_probe_outputs": True,
        # per_gpu_readback: every GPU's copy of each output of a multi-GPU item
        "run_cubin_per_gpu_readback": True,
        # launch_attrs: a preferred cluster, the cluster policy and size mode, an L2 window
        # and a persisting set-aside, echoed in the result (kbox_help('run_cubin'))
        "run_cubin_launch_attrs": True,
        # launch_attrs.smem_carveout: the preferred shared-memory carveout on every launch
        "run_cubin_smem_carveout": True,
        # profile_cubin's smem_carveout: the same carveout on the profiled launches, echoed in
        # report.smem_carveout
        "profile_cubin_smem_carveout": True,
        # profile_cubin's buffers[i].measured_on: the chip of an sm_side or sm_supplemental map
        # sent as seed bytes; on another chip the worker measures its own map in place
        "profile_cubin_measured_on": True,
        # place: each buffer is made on a locality domain (kernelbox.locality), and the result's
        # mlop.placed carries the driver's read-back of its side.
        "run_cubin_place": _place_policy_names(),
        # exec_side: the worker runs on one locality domain's SMs in a green context; a GPU or
        # driver that cannot refuses by name where the worker starts, and the result's exec_side
        # block confirms it ran there.
        "run_cubin_exec_side": True,
        # exec_side "any" (every domain's guaranteed SMs), exec_sm_count (fewer SMs) and
        # exec_coschedule (the split's coscheduledSmCount); a server without this key refuses
        # them, and the echo names the count the split granted
        "run_cubin_exec_split": True,
        # a thread-block cluster under exec_side: the worker asks cuOccupancyMaxActiveClusters
        # inside the green context, refuses a cluster that fits nowhere there (exec_side_cluster)
        # and echoes exec_side.clusters; a server without this key refuses every cluster there
        "run_cubin_exec_side_cluster": True,
        # The {"fill": "sm_side"} output seed: the SM -> die-side map, made in the worker from the
        # locality registers on driver API 13050 or by a race on the CUDA 13.4 locality API; it refuses by name
        # where it cannot.
        "run_cubin_sm_side": True,
        # The {"fill": "sm_supplemental"} output seed: 1 per supplemental SM, read from
        # %locality_domain_supplemental_sm on driver API 13050; it refuses (no_locality_sreg) elsewhere.
        "run_cubin_sm_supplemental": True,
        "run_cubin_gpu_uuid": True,
        "run_cubin_page_side": list(_l2_side_arches()),
        "run_cubin_numscope": True,
        "run_cubin_numscope_bitwise": True,
        # Gated: validate._numscope_truth_batch_gate.
        "run_cubin_numscope_truth": True,
        # outputs[].reference checks every element against an earlier item's output
        # using the same tolerance as expected (_run_returns.compare_tensors).
        "run_cubin_reference_compare": True,
        # every such compare, and an expected's, says rms_err and takes argmax_row (each row's
        # argmax compared), so a verdict needs no readback
        "run_cubin_compare_summary": True,
        # an expected's compare_elem is the element it is judged as (bf16 riding int16 storage). A
        # server with run_cubin_compare_summary and not this key judged by the
        # expected's elem, which is only its seed pattern's element
        "run_cubin_compare_elem": True,
        # outputs[].seed.nonfinite: NaN, +Inf and -Inf written after a fill (_seed_nonfinite.py)
        "run_cubin_seed_nonfinite": True,
        # A caller that asked and got no sanitizer block must not report the run as clean.
        "run_cubin_sanitizer": True,
        "run_cubin_sanitizer_tools": list(_sanitizer_tools()),
        "run_cubin_coredump": True,
        "stage_blob": st.staging_dir is not None,
        "fetch_blob": st.staging_dir is not None,
        "promote_blob": st.staging_dir is not None,
        "share_blob": st.staging_dir is not None,
        # outputs[].seed {artifact: <handle>}: a weight staged once as shards (_artifact_seed.py)
        "run_cubin_seed_artifact": st.staging_dir is not None,
        "blob_store_policy": {"store_id": blob_tools.store_id(st),
                              "staging_max_bytes": st.settings.staging_max_bytes,
                              "staging_owner_max_bytes": st.settings.staging_owner_max_bytes,
                              "staging_ttl_s": st.settings.staging_ttl_s,
                              "staging_artifact_ttl_s": st.settings.staging_artifact_ttl_s,
                              "returns_ttl_s": st.settings.returns_ttl_s,
                              "returns_admission": _returns_store.admission_policy(),
                              "chunk_max_b64": blob_tools._STAGE_CHUNK_MAX_B64,
                              "fetch_chunk_max_bytes": blob_tools._FETCH_CHUNK_MAX_BYTES},
        "precompile_kernels": _is_admin and build_tools._backend_cpu_precompile(),
        "profile_cubin": _profile_ok,
        "profile_cubin_batch": _profile_ok,
        **({"profile_unavailable": profile_tools.profiling_unavailable(st)}
           if profile_tools.profiling_unavailable(st) else {}),
        "run_harness": run_tools._harness_unavailable(st) is None,
        **({"run_harness_unavailable": _NO_HARNESS_REFUSAL}
           if getattr(st.settings, "package", "") == "fast" else
           {"run_harness_unavailable": why}
           if (why := run_tools._harness_policy_refusal(st)) else {}),
        # Any tier on a local-GPU server, which compiles run_cubin sources in-process already, but
        # with the include jail off no caller of a network server (validate.unjailed_source_refusal).
        "disassemble_kernel": ((_is_admin and build_tools._backend_cpu_precompile())
                               or (build_tools._backend_local_compile()
                                   and validate.unjailed_source_refusal(
                                       st, "disassemble_kernel") is None)),
        # Without it, every profile ran at base clock unsaid: per-cycle figures came out 1.64x low.
        "profile_cubin_clock_controls": list(profile_items._NCU_CLOCK_CONTROLS),
        "profile_cubin_cache_controls": list(profile_items._NCU_CACHE_CONTROLS),
        "profile_cubin_l2_starts": list(l2_policy.NCU_L2_STARTS),
        "profile_cubin_replay_modes": list(profile_items._NCU_REPLAY_MODES),
        "profile_cubin_report": True,
        # The GPU->server result leg dies at ~1.5-1.8 MB; the volume sink avoids it.
        "profile_cubin_report_sinks": list(profile_items._NCU_REPORT_SINKS),
        # The largest .ncu-rep report_max_bytes may ask for; a server without it refuses past 24 MiB.
        "profile_cubin_report_max_bytes": profile_items._MAX_NCU_REPORT_BYTES,
        # ...and an inline one, which rides the GPU result
        "profile_cubin_report_inline_max_bytes": profile_items._MAX_NCU_INLINE_REPORT_BYTES,
        "profile_cubin_sets": list(_NCU_PROFILE_MODES),
        "profile_cubin_setup": True,
        "profile_cubin_seed_patterns": True,
        "profile_cubin_param_bytes": True,
        # A hint, as run_cubin_cooperative: kbox profile and climb why refuse a cooperative item
        # without it, because a server before the reported case profiles it plainly and says ok.
        "profile_cubin_cooperative": True,
        "profile_cubin_tma_desc": True,
        "profile_cubin_place": _place_policy_names(),
        "profile_cubin_max_setup_steps": profile_items._MAX_PROFILE_SETUP_STEPS,
        "input_transform": True,
        "input_transform_schema": _quantize.TRANSFORM_SCHEMA,
        "input_transform_formats": list(_quantize.SUPPORTED_FORMATS),
        "run_cubin_stdout": True,
        # A grouped batch clears shared memory and reused modules' globals between its items
        # (_group_scrub), so a client may put stateful kernels in one session.
        "run_cubin_session_scrub": True,
        # a run_cubin_batch item's own_session runs it outside any grouped session
        "run_cubin_own_session": True,
        # An older server rejects these arguments outright: a client sends them
        # only when the key is present.
        "priority_hint": True,
        "priority_classes": list(validate._PRIORITY_CLASSES),
        # submit_cubin_batch's placement_wait_s, and the most it takes (s); off Modal nothing is placed
        **({"placement_wait_s": mcp_settings.ASYNC_PLACEMENT_MAX_S}
           if st.settings.gpu_backend == "modal" else {}),
        # gpu_warm action "stop" (mcp/pool_stop.py), and whether this caller may pass it force;
        # only Modal has warm pools to stop.
        **({"gpu_warm_stop": True, "gpu_warm_stop_force": gpu_tools.may_force(st)}
           if st.settings.gpu_backend == "modal" else {}),
        "whole_step_hint": True,
        "short_lane_items": _short_lane_items(st),
        "sync_pending_s": float(getattr(st.settings, "sync_pending_s", 0.0) or 0.0),
        "compileiq_result_trials": {"inline_max_bytes": _ciq.TRIALS_INLINE_MAX_BYTES,
                                    "max_bytes": _ciq.TRIALS_MAX_BYTES,
                                    "bundle": st.staging_dir is not None},
        # Integers past 2**53 - 1 are exact decimal strings (a JavaScript client rounded them).
        "big_ints": {"encoding": exact_ints.ENCODING,
                     "above": exact_ints.SAFE_MAX},
        **sass["capabilities"],
    }
    for name in _refused:
        status["capabilities"][name] = False
    if _refused:
        # The run and profile fields that reach a store (ephemeral_stores.REFUSED_FIELDS) refuse
        # here too, so their keys read off: every byte comes back inline.
        status["capabilities"].update({key: False for key in _STORE_FIELD_CAPS})
        status["capabilities"]["profile_cubin_report_sinks"] = ["inline"]
    instead = _unavailable_instead(
        status["capabilities"],
        takes_source=validate.unjailed_source_refusal(st, "kernel_source") is None)
    if instead:
        status["capabilities"]["unavailable_instead"] = instead
    return status
