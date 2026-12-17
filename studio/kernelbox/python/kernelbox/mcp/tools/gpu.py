"""GPU tools: gpu_catalog, gpu_warm, gpu_queue, gpu_queue_cancel, gpu_lease_prefetch and
session_end."""
import asyncio
import logging
import time
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import Field

from kernelbox import served_catalog as _served_catalog
from kernelbox._undead_workers import undead_worker_ages_s     # torch-free: the Modal router
from kernelbox.mcp import auth
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import limits
from kernelbox.mcp import spend
from kernelbox.mcp import validate
from kernelbox.mcp.tools import run as run_tools
from kernelbox.mcp.tools.registry import tool

log = logging.getLogger("kbox.mcp")


@tool(name="gpu_catalog", structured_output=True,
      prepare=lambda st: _served_catalog.probe_device_off_loop())
def gpu_catalog_tool() -> dict[str, object]:
    """The GPU a run without gpu_type lands on (omitted_gpu_type_runs_on,
    null when no GPU is known here; on a local box whose board is not its
    catalog entry's, the board's own name) and the catalog: labels, SM
    arches, which types you may select (gpu_type on run_cubin and the other
    GPU verbs). default_gpu_type is the gpu_type label it maps to, kept for
    older readers.
    $/hour is served on the Modal backend only; the local backend runs on
    one real GPU, so only that GPU's arch is selectable. "H100" is always an
    H100 board and "H200" an H200 (same sm_90a and 132 SMs, more memory and
    bandwidth): a result's gpu.device_name says which ran, and gpu.note says
    when it is not the entry's facts.device_name. See kbox_help('run_cubin')."""
    from kernelbox.served_catalog import served_catalog
    return served_catalog(admin=auth._is_admin())


#: A stop without force: at most STOP_LIMIT stops that happened per caller (``_stop_key``) in any
#: STOP_LIMIT_WINDOW_S, counted apart from the GPU request bucket, so a caller that may not force
#: cannot keep someone else's idle pool cold by stopping it over and over. A caller that may force
#: is held by none (``_stop_warm``).
STOP_LIMIT = 3
STOP_LIMIT_WINDOW_S = 600.0


class _StopLimit:
    """At most ``n`` stops per caller key in any ``window_s`` seconds, in this process."""

    def __init__(self, n: int, window_s: float, clock=time.monotonic):
        self.n, self.window_s, self._clock = n, window_s, clock
        # key -> its stops in the window, each (monotonic time, a ticket of its own)
        self._times: dict = {}

    def take(self, key: str) -> "tuple[float, object]":
        """Count one stop of ``key`` -> (0.0, the stop's ticket for ``give_back``), or (the
        seconds until it may stop again, None), counting nothing."""
        now = self._clock()
        if len(self._times) > 1024:     # callers that went quiet: never a growing table
            self._times = {k: e for k, e in self._times.items()
                           if e and now - e[-1][0] < self.window_s}
        entries = [e for e in self._times.get(key, ()) if now - e[0] < self.window_s]
        if len(entries) >= self.n:
            self._times[key] = entries
            return entries[0][0] + self.window_s - now, None
        ticket = (now, object())
        self._times[key] = entries + [ticket]
        return 0.0, ticket

    def give_back(self, key: str, ticket) -> None:
        """Uncount the stop that ``ticket`` counted, and no other, for a stop that did not
        happen."""
        entries = self._times.get(key)
        if entries and ticket in entries:
            entries.remove(ticket)


def _stop_key() -> str:
    """Whose allowance a stop without force spends. An admin-tier token that keeps sub-clients
    apart is a serve that signs its people in (the self-host install's kscope-admin), so its people
    are keyed by sub-client, and one of them cannot spend everyone's allowance. Such a token may also
    stop with force, which no limit holds, so whoever holds it gains nothing by making ids up. Any
    other token is keyed by itself: its sub-client ids are asserted, not authenticated, so keying by
    them would give its holder three stops per id it makes up. A call that may force
    (``may_force``: one of an admin's token that names none of its sub-clients, which on a token
    that does not keep sub-clients apart is every call) spends no allowance at all, so on such a
    token its own key is spent only by calls whose sub-client id was invalid. A studio's token
    (KBOX_MCP_STUDIO_AGENTS) never gets here: it never gets the trusted lane, whose pool is the
    only one a stop acts on (tools/run.py:trusted_posture_granted)."""
    if auth._agent_subclients_var.get() and auth._is_admin():
        return auth._client_key()
    return auth.agent_id_var.get()


_DEFAULT_STOP_LIMIT = _StopLimit(STOP_LIMIT, STOP_LIMIT_WINDOW_S)
_STOP_LIMIT = _DEFAULT_STOP_LIMIT


def _stop_limiter(st) -> _StopLimit:
    """Return the stop limiter for ``st``, respecting a test monkeypatch of ``_STOP_LIMIT``."""
    if _STOP_LIMIT is not _DEFAULT_STOP_LIMIT:
        return _STOP_LIMIT
    if getattr(st, "_stop_limit", None) is None:
        st._stop_limit = _StopLimit(STOP_LIMIT, STOP_LIMIT_WINDOW_S)
    return st._stop_limit


def may_force(st) -> bool:
    """Whether this caller may stop a pool with force, which cancels other callers' calls: an
    admin-tier token, and only as the token itself. A KernelScope serve with such a token (the
    self-host install's kscope-admin) sends each signed-up person as a sub-client of it and its
    owner's forced stop as the token with no sub-client, so a call that names a sub-client of a
    token that keeps sub-clients apart is a person, and never forces, whatever auth made of the id:
    kept or refused as invalid (auth.named_subclient). Neither does a person-tier token, an
    ordinary agent's standard token, nor a studio's token (KBOX_MCP_STUDIO_AGENTS) at any tier,
    whose calls take the single-use lane, where there is no pool to stop."""
    if auth._is_person() or not auth._is_admin():
        return False
    if auth.agent_id_var.get() in st.settings.studio_agents:
        return False
    return not auth.named_subclient()


@tool(name="gpu_warm", structured_output=True)
async def gpu_warm_tool(st,
                        action: Annotated[str, Field(
                            description="'status' (default): read the window and "
                                        "whether a container is alive; 'set': "
                                        "change the window to keep_warm_s; 'reset': "
                                        "back to the deploy's own window; 'boot': "
                                        "start a container now for a run about to "
                                        "come (outside the GPU queue); 'stop': end "
                                        "the pool's warm containers now.")] = "status",
                        keep_warm_s: Annotated[Any, Field(
                            description="Required with action='set': seconds of "
                                        "idle time kept after each run, 0..600 "
                                        "(0 and 1 apply as Modal's 2 s floor, "
                                        "applied_window_s); anything else is "
                                        "refused (keep_warm_out_of_range)."),
                            run_tools.KEEP_WARM_SCHEMA] = None,
                        gpu_type: Annotated[str | None, Field(
                            description="The pool's GPU label from gpu_catalog "
                                        "(default: the server's).")] = None,
                        posture: Annotated[str | None, Field(
                            description="The pool's posture (default: your "
                                        "lane, server_status().your_posture): "
                                        "'untrusted' (single-use containers, so "
                                        "supported=false) or 'trusted' (granted "
                                        "only to agents the server lists; "
                                        "otherwise downgraded, and the reply says "
                                        "so).")] = None,
                        force: Annotated[bool, Field(
                            description="With action='stop': cancel every call on "
                                        "the pool first, whoever sent it, then "
                                        "stop it (refused with force_not_allowed "
                                        "unless your token may).")] = False
                        ) -> dict[str, object]:
    """Manage a trusted Modal GPU pool. action='status' wakes no GPU.
    'boot' starts or renews a billed worker. 'set' changes billed idle
    time with keep_warm_s (0..600), 'reset' restores the default and
    'stop' ends idle workers. A busy pool normally refuses a stop.
    Single-use pools return supported=false. See kbox_help('gpu_warm').

    Choose the same gpu_type as your runs. The pool defaults to your
    server's GPU and your token's posture (server_status().your_posture).
    Single-use workers and local GPUs return supported=false.

    Check the pool without starting a GPU

    action='status' reads the active containers and the idle window in
    seconds. window_s is the worker's own setting, modal_window_s is the
    setting Modal holds, and window_mismatch flags a difference.
    default_window_s is the deployment default. Status and set replies
    estimate the idle cost after one run in idle_tail_usd and idle_tail_text.
    Shutdown can add billed time while the worker waits for its next input.

    Change the idle window

    action='set' takes keep_warm_s, an integer from 0 to 600. Other values
    are refused with keep_warm_out_of_range. Modal applies a 2 s floor
    (applied_window_s). Every second the GPU stays up is billed at the
    card's price_per_hour_usd. The change applies to this posture and GPU
    type for the whole pool until changed or redeployed. action='reset'
    restores the deployment default (KBOX_TRUSTED_GPU_IDLE_S, normally 5 s).

    Start a worker early

    action='boot' sends an empty input outside the GPU queue to start a
    billed worker or renew its window. Check booting before relying on it.
    When booting=false, gpu_app explains why. A cold pool cancels an
    unclaimed warm-up after 5 minutes. When spawned=false, held_by explains
    why this call sent no new input.

    * recent_boot means a boot went out within 1.5 s or overlapped this
      pool check.
    * input_waiting means a run or warm-up already waits. A warm-up that
      predates a stop can be excluded only if this process still tracks it
      and can confirm both times. After a restart, scale to zero or a boot
      by another process, it still counts.
    * check_failed means the stop time or warm-up could not be checked.

    Stop idle workers

    action='stop' normally refuses a pool with running or queued calls from
    anyone. Check pool_busy and the counts before trying again. A token can
    complete 3 stops in 10 minutes, counted per sub-client where applicable.
    A refused stop consumes no slot. On stop_rate_limited, wait retry_after_s.
    A stop changes neither the idle window nor the spend cap.

    force=true cancels everyone's calls first. Only an admin acting without
    a named sub-client may force a stop (otherwise force_not_allowed).
    This admin has no stop rate limit even without force. A token that does
    not separate sub-clients ignores X-Kbox-Client.

    Inspect stop_at, was (runners, running_inputs, backlog), cancelled,
    not_stopped and note. Shutdown takes time. An older pending input can
    start a worker that refuses the input and exits. A worker cannot refuse
    undated calls from an older deployment. This server cancels any undated
    warm-ups it tracks, but an accepted warm-up may keep the GPU billed for
    its whole window. The reply reports undated_boots in that case.
    Status shows stop_at for 120 s, even if a later run restarted the pool.
    Check the current workers to see whether the pool is still up."""
    if action not in ("status", "set", "reset", "boot", "stop"):
        raise ValueError(f"action must be 'status', 'set', 'reset', 'boot' or 'stop', "
                         f"got {action!r}")
    # A keep_warm_s given is checked whatever the action, since the argument model does not type it.
    run_tools.refuse_bad_keep_warm(keep_warm_s)
    gpu_type = validate._coerce_open_gpu_type(gpu_type)
    posture_eff, posture_meta = run_tools.resolve_posture(st, posture)
    from kernelbox.backends import get_config, get_gpu
    if gpu_type is None:
        # The GPU type runs default to (backends), so a boot or a window acts on the pool those
        # runs use, and the spend cap prices a boot as the GPU it starts (Atlas 4 catalogue 9.8).
        gpu_type = get_config().modal_gpu_type
    if not spend.on_modal():
        return dict({"ok": True, "supported": False, "action": action,
                     "why": f"backend {type(get_gpu()).__name__} has no container "
                            "lifetime to tune; gpu_warm applies only to the "
                            "Modal backend"}, **posture_meta)
    from kernelbox import modal_sandbox as ms
    if action == "set":
        if not ms.keep_warm_s_ok(keep_warm_s):
            raise ms.KeepWarmOutOfRange(keep_warm_s)
        limits._check_rate_limit(st)
        log.info("gpu_warm set agent=%s posture=%s gpu=%s keep_warm_s=%s",
                 auth.agent_id_var.get(), posture_eff,
                 gpu_type or "<default>", keep_warm_s)

        def apply():
            return asyncio.to_thread(ms.gpu_warm_set, posture=posture_eff, gpu_type=gpu_type,
                                     keep_warm_s=keep_warm_s)
        # Under a spend cap the window counts as billed idle time (mcp/spend.py).
        res = await _charged_window(st, posture_eff, gpu_type, keep_warm_s, apply)
    elif action == "reset":
        limits._check_rate_limit(st)
        log.info("gpu_warm reset agent=%s posture=%s gpu=%s",
                 auth.agent_id_var.get(), posture_eff, gpu_type or "<default>")

        def reset():
            return asyncio.to_thread(ms.gpu_warm_reset, posture=posture_eff, gpu_type=gpu_type)
        res = await _charged_window(st, posture_eff, gpu_type, None, reset)
    elif action == "boot":
        # no GPU request: never charged to the rate limit a capture's own dispatch needs
        # (modal_sandbox spaces and expires the boots instead)
        log.info("gpu_warm boot agent=%s posture=%s gpu=%s",
                 auth.agent_id_var.get(), posture_eff, gpu_type or "<default>")
        # A boot starts a billed container: under a spend cap it is counted (mcp/spend.py).
        res = await spend.charged_boot(st, posture_eff, gpu_type, lambda: asyncio.to_thread(
            ms.gpu_warm_boot, posture=posture_eff, gpu_type=gpu_type))
    elif action == "stop":
        res = await _stop_warm(st, posture_eff, gpu_type, force is True)
    else:
        res = await asyncio.to_thread(
            ms.gpu_warm_status, posture=posture_eff, gpu_type=gpu_type)
    if action in ("set", "status"):
        run_tools.add_idle_tail(res)
    res["action"] = action
    res.update(posture_meta)
    return res


async def _stop_warm(st, posture: str, gpu_type, force: bool) -> dict:
    """gpu_warm stop: who may force, the rate limit of a caller that may not, then the stop itself
    (mcp/pool_stop.py)."""
    from kernelbox import modal_sandbox as ms
    from kernelbox.mcp import pool_stop
    if posture != "trusted":
        return ms.gpu_warm_stop(posture=posture, gpu_type=gpu_type)      # supported: false
    if force and not may_force(st):
        log.info("gpu_warm stop gpu=%s: force refused for agent=%s%s", gpu_type,
                 auth.agent_id_var.get(), auth._client_log_suffix())
        return {"ok": False, "code": "force_not_allowed", "gpu_type": gpu_type,
                "error": "This token may not stop a pool with force, which cancels other "
                         "callers' calls",
                "hint": "Stop it without force once nothing runs or waits on it, or cancel your "
                        "own calls with gpu_queue_cancel first."}
    # A caller that may force is held by no limit, with force or without: force, which no limit
    # holds, is open to it anyway. So on an admin's token the KernelScope serve's
    # owner (serve/gpu_warm_stop.py) is held by no limit where its stops reach this server as the
    # token itself: always on a token that does not keep sub-clients apart, where every stop does,
    # and on one that does only where the serve knows the token's name (KSCOPE_KBOX_TOKEN_NAME).
    # Without that name the owner's stops go as the serve's own client id, a key that no other
    # person's stop spends but the limit holds. On any other token every stop, the owner's too,
    # spends the token's one allowance.
    key = None if may_force(st) else _stop_key()
    limiter = _stop_limiter(st)
    if key is not None:
        # Taken now and given back below only when the stop did not happen, so two stops at once
        # cannot both pass a limit with room for one, and a refused or failed one costs nothing.
        wait, ticket = limiter.take(key)
        if wait:
            return {"ok": False, "code": "stop_rate_limited", "gpu_type": gpu_type,
                    "retry_after_s": round(wait, 1),
                    "error": f"At most {STOP_LIMIT} stops without force per caller in "
                             f"{STOP_LIMIT_WINDOW_S / 60:g} minutes",
                    "hint": f"Try again in {wait:.0f} s."}
    log.info("gpu_warm stop agent=%s gpu=%s force=%s%s", auth.agent_id_var.get(), gpu_type, force,
             auth._client_log_suffix())
    res = await pool_stop.stop(st, gpu_type, force=force)
    # A refusal before the write (pool_busy) or a write that failed (stop_failed) stopped nothing.
    # A request cancelled once the stop began (MCP notifications/cancelled) keeps its count: the
    # write runs on in its thread.
    if key is not None and not res.get("ok"):
        limiter.give_back(key, ticket)
    return res


async def _charged_window(st, posture: str, gpu_type, keep_warm_s, apply) -> dict:
    """``apply`` (a set or a reset of a shared pool's window) under the spend cap, with the rate
    limit's token given back when the cap refuses it."""
    try:
        return await spend.charged_window(st, posture, gpu_type, keep_warm_s, apply)
    except spend.Busy:
        limits._refund_rate_limit(st)
        raise


def _public_queue_status(raw: dict) -> dict:
    """Depth and counts, never the agent ids holding slots."""
    active = raw.get("active", {})
    out = {
        "concurrency": raw.get("concurrency", 0),
        "max_queue_depth": raw.get("max_queue_depth", 0),
        "per_agent_cap": raw.get("per_agent_cap", 0),
        "waiting": raw.get("waiting", 0),
        "active_count": sum(active.values()) if isinstance(active, dict) else 0,
        "total_served": raw.get("total_served", 0),
    }
    # submit_cubin_batch jobs waiting for a placement in the waiting pool, not on a slot
    parked = raw.get("parked")
    if isinstance(parked, dict) and parked:
        out["parked_count"] = sum(parked.values())
    # Per-class aggregates only: every caller may see them.
    if raw.get("priority_scheduler"):
        out["priority_scheduler"] = True
        out["scheduler"] = raw.get("scheduler")
    return out


def gpu_queue_snapshot(st):
    q = st.gpu_queue
    return _public_queue_status(q.status) if q is not None else None


@tool(name="gpu_queue", structured_output=True)
def gpu_queue_tool(st) -> dict[str, object]:
    """See which GPU jobs are running, waiting for a slot or waiting for Modal
    to place them. Check waiting_ms and running_ms separately. Rows marked
    mine use the same token and may not be yours if it is shared.
    X-Kbox-Client narrows mine where sub-clients are enabled. Check
    cancellable before gpu_queue_cancel. See kbox_help('gpu_queue').

    The queue covers interactive runs, profiling and agent jobs on this
    server. Each visible row has an id, actor ('human' or 'llm'), tool,
    state, items, waiting_ms, running_ms, age_ms, yields, preempts, mine,
    stoppable and cancellable. A large waiting_ms can explain a slow
    response even when the kernel itself is fast.

    Follow a job

    * waiting means a request is waiting for a GPU slot on this server.
    * waiting_for_placement means no Modal container had taken the call at
      the last check. It can hold a slot here or wait outside those slots
      while the requested GPU type has no container. See waiting_for and
      placement_wait_ms.
    * running means the job holds the GPU. A row with abandoned=true and
      ended_why can remain while a caller's work continues after it leaves.
      cancelling=true means cancellation is in progress.
    * stopping means a call ended before placement. It holds its slot
      until Modal confirms the stop. Cancellation was already requested.

    When cancellable is true you can use gpu_queue_cancel for that row.
    Check mine carefully. It covers all calls with the same token. If
    subclients is true, X-Kbox-Client can narrow it to your sub-client.
    See server_status().your_client_state. The agent and submission_id
    appear only where permitted. A row can include your own client name
    or an opaque client_tag for a different client.

    Read the totals

    totals counts running, waiting_for_placement, waiting, total and any
    stopping jobs, including rows you cannot see. hidden counts withheld
    rows. The server sets visibility (KBOX_MCP_QUEUE_VISIBILITY) to all,
    anon, self or off. Admins can see all rows. scheduler shows the
    priority queue when enabled.

    If a stopped worker has yet to exit, gpu_recovering reports
    killed_workers_alive and longest_s, the time since the oldest stop
    request. Runs wait up to 15 s from that request and then return a
    retryable gpu_recovering refusal. Person tokens never see this field.
    With visibility off, only admins see it."""
    visibility, is_admin, person = st.settings.queue_visibility, auth._is_admin(), auth._is_person()
    if person:
        # A person sees the queue without other callers' identities: no agent, client or
        # submission id on any row but its own sub-client's.
        visibility = "anon" if visibility == "all" else visibility
    out = st.gpu_jobs.entries(visibility=visibility,
                              viewer=auth.agent_id_var.get(),
                              viewer_client=auth._client_sub_var.get(),
                              is_admin=is_admin, owner=gpu_queue.cancel_owner())
    out["subclients"] = bool(auth._agent_subclients_var.get())
    # an operator's (a studio's standard token reads it for its owner): a person hears only the
    # refusal of the run it holds back, and visibility off withholds it as it does every row
    ages = undead_worker_ages_s() if not person and (is_admin or visibility != "off") else []
    if ages:
        out["gpu_recovering"] = {"killed_workers_alive": len(ages),
                                 "longest_s": round(max(ages), 1)}
    q = st.gpu_queue
    if q is not None:
        qst = q.status
        out["queue"] = {k: qst.get(k) for k in
                        ("concurrency", "waiting", "max_queue_depth",
                         "per_agent_cap", "total_served")}
        parked = qst.get("parked") or {}
        if parked:      # batch jobs in the waiting pool, on no slot
            out["queue"]["parked_count"] = sum(parked.values())
        if qst.get("priority_scheduler"):
            out["scheduler"] = qst.get("scheduler")
            out["bg_batch_yields"] = qst.get("bg_batch_yields")
    return out


#: The words a cancelled call ends with: its caller's refusal and its batch job's error
#: (KernelScope's serve/boundary_words.py _CANCELLED matches their start, so change both).
CANCELLED_WORDS = ("Cancelled by its owner with gpu_queue_cancel before it finished; its GPU "
                   "slot frees when the GPU work it started has stopped.")
#: A cancel's note while its stop has not taken hold.
STOPPING_WORDS = ("Its stop was asked but has not taken hold yet, so it holds a GPU slot and its "
                  "place in your per-agent cap until its work ends.")
#: How long gpu_queue_cancel waits for the row to leave before it answers.
CANCEL_WAIT_S = 5.0

_CANCEL_REFUSALS = MappingProxyType({
    # one answer for a row that is gone and a row of someone else's, so a refusal never tells
    # which ids other callers hold
    "unknown_id": ("No GPU request of yours has id {id} now: it finished, was cancelled, is "
                   "someone else's (left alone), or never existed. gpu_queue() marks yours "
                   "cancellable: true."),
    "not_cancellable": ("GPU request {id} cannot be cancelled from here: the call that waits "
                        "on it left no way to stop it, or has ended. Wait for it to finish."),
    "no_subclient": ("GPU request {id} was left alone: require_subclient asks for a sub-client "
                     "your token keeps apart, and this call is none (the token has no "
                     "sub-clients, or the X-Kbox-Client header was missing or not taken)."),
    "not_stoppable": ("GPU request {id} is running GPU work this server cannot stop part way, "
                      "so it was left running: its slot frees when it finishes."),
})


@tool(name="gpu_queue_cancel", structured_output=True)
async def gpu_queue_cancel_tool(st,
                                id: Annotated[int, Field(
                                    description="The id of one of your gpu_queue() rows "
                                                "(cancellable: true), waiting or running.")],
                                require_subclient: Annotated[bool, Field(
                                    description="Refuse (no_subclient) unless this call is a "
                                                "sub-client its token keeps apart, for a "
                                                "caller acting for several people.")] = False
                                ) -> dict[str, object]:
    """Cancel one of your own GPU requests by its gpu_queue() row id, waiting
    or running. Reply: {cancelled: true, id, state_was, freed} (and note
    while freed is false), or {cancelled: false, id, code, error} with code
    unknown_id, not_cancellable, not_stoppable or no_subclient.

    Only a row gpu_queue() shows with cancellable: true can be cancelled:
    exactly your token, and on a token with sub-clients exactly the
    X-Kbox-Client sub-client this call is given (a call with no header, or
    with one the server folded or refused, owns no row). Within one token a
    client id is asserted, not authenticated: it keeps the token's own
    callers apart, as a serve that sets it from its signed-in person does,
    but is no boundary between callers that hold the same token. Any other row
    refuses as an unknown id and is left as it was, for an admin token too.
    The call that waits on the row is stopped: a waiting one leaves the
    queue, and a running one has its GPU work stopped where the backend
    allows (a local worker is killed, a Modal call cancelled). Its slot, and
    its place in your per-agent cap, free when that work has really ended,
    so no new run overlaps it; meanwhile its row says cancelling: true, and a
    second cancel changes nothing. freed says whether the row had gone when
    this answered: false means the stop was asked but its work has not ended
    yet, and note says so. The
    cancelled call's caller, or its batch_result, gets a plain "cancelled"
    error. A row whose caller has gone (a client that restarted) had its
    stop asked then, so a cancel of it only marks it. A live row whose
    running work has no kill switch refuses (not_stoppable) rather than give
    up the wait while the work keeps its slot. Use it when the per-agent GPU
    cap refuses a new run while old runs of yours hold every slot."""
    owner = gpu_queue.cancel_owner()
    if require_subclient and not (owner[2] and owner[1] is not None):
        return _cancel_refused(id, "no_subclient")
    return await cancel_row(st, id, owner)


def _cancel_refused(id, code: str) -> dict:
    log.info("gpu_queue_cancel id=%s refused: %s%s", id, code, auth._client_log_suffix())
    return {"cancelled": False, "id": id, "code": code,
            "error": _CANCEL_REFUSALS[code].format(id=id)}


def stop_row(st, id, owner: "tuple | None", why: str = CANCELLED_WORDS) -> tuple:
    """Claim row ``id`` for ``owner`` (gpu_queue.cancel_owner's tuple, or None for no one) and stop
    the call that waits on it, which then ends with ``why``, or leave the row as it was. ->
    (refusal code or None, its state before: "cancelling" when a cancel had it already)."""
    row, code, first = st.gpu_jobs.claim_cancel(id, owner)
    if code is not None:
        return code, None
    # a caller that left had its stop asked then; a live one is stopped now
    if not (not first or row.get("abandoned") or row["_stop"](why)):
        st.gpu_jobs.unclaim_cancel(row)
        return "not_cancellable", None
    return None, "cancelling" if not first else row["state"]


async def cancel_row(st, id, owner: "tuple | None") -> dict:
    """gpu_queue_cancel's work for ``owner`` (``stop_row``), then a wait of up to CANCEL_WAIT_S for
    the row to go. The page's ``/page/v1/gpu`` cancel names the row's own page agent as its owner
    (mcp/page_gpu.py). -> the tool's reply."""
    code, state_was = stop_row(st, id, owner)
    if code is not None:
        return _cancel_refused(id, code)
    log.info("gpu_queue_cancel id=%s (%s)%s", id, state_was, auth._client_log_suffix())
    # The stop lands on the loop's next turns: wait for the row to close, briefly.
    await st.gpu_jobs.wait_row_closed(id, CANCEL_WAIT_S)
    if id not in st.gpu_jobs.rows:
        return {"cancelled": True, "id": id, "state_was": state_was, "freed": True}
    return {"cancelled": True, "id": id, "state_was": state_was, "freed": False,
            "note": STOPPING_WORDS}


@tool(name="gpu_lease_prefetch", structured_output=True)
def gpu_lease_prefetch_tool(st,
                            seconds: Annotated[float, Field(
                                description="How long to hold the GPU for your run "
                                            "(default 5; a value outside 0..10 is "
                                            "clamped into it).")] = 5.0
                            ) -> dict[str, object]:
    """Ask the co-tenant trainer (if any) to get off the GPU now, ahead of a
    run you are about to submit (while you compile, say), so the run starts
    on a quiet GPU with no drain latency. Held for ``seconds`` (max 10)
    unless a run takes over. No-op when the server has no co-tenant lease
    (KBOX_GPU_LEASE unset), or takes its GPU turns from a broker
    (KBOX_GPU_BROKER), which never holds the GPU ahead of a run: the reply
    says enabled=false."""
    task = asyncio.ensure_future(st.gpu_lease.prefetch(seconds))
    bg_tasks = getattr(st, "_bg_tasks", None)
    if bg_tasks is not None:
        bg_tasks.add(task)

    def _done(done_task):
        if bg_tasks is not None:
            bg_tasks.discard(done_task)
        if not done_task.cancelled():
            exc = done_task.exception()
            if exc is not None:
                log.debug("gpu_lease.prefetch failed: %s: %s", type(exc).__name__, exc)

    task.add_done_callback(_done)
    return {"ok": True, "seconds": min(max(seconds, 0.0), 10.0),
            "enabled": st.gpu_lease.prefetches}


# What stays of the removed ephemeral server mode's session_end: a serve that still holds a session's
# pin (kernelscope's serve/private_remote.py) drops it on this answer.
@tool(name="session_end", structured_output=True)
async def session_end_tool(st) -> dict[str, object]:
    """This server keeps no session apart, so there is nothing to end (supported=false). A serve
    still calls it for a session an older release of it recorded."""
    return {"ok": True, "supported": False, "ended": False,
            "why": "this server keeps no session's GPU containers or results apart, so "
                   "there is nothing to end"}
