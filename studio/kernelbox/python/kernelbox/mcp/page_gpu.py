"""The person's own GPU controls on a page-linked KernelBox: the ``/page/v1/gpu`` actions
(docs/PAGE_LINK.md, "The GPU route"). ``page_link.PageLink`` runs them once the request's origin,
key, time, nonce and signature were checked, as the page's agent ``page:<key id>``.

- ``status``: every trusted pool a page can use, as gpu_warm status reads it (one whose read
  failed is left out); the GPU queue rows of every page; the daily limit in force, its ceiling and
  the day's spend; and the actions this KernelBox serves, so a page can tell an older one.
- ``keep_warm``: one pool's window through gpu_warm set, or back to the deploy's through gpu_warm
  reset when ``keep_warm_s`` is null, under the spend cap (``spend.charged_window``).
- ``cancel``: one row of any page's GPU queue, through gpu_queue_cancel's own work.
- ``limit``: the daily limit in force (``spend.set_limit``).
- ``stop``: everything here that could still cost money. Every page's queued and running GPU work
  and unfinished batch is cancelled, every pool's window is cut to Modal's floor, and the work is
  swept once more for what entered the queue meanwhile. Its reply says what left and what did not,
  and every wait is bounded.
- ``stop_warm``: one trusted pool's warm containers end now, through gpu_warm stop's own work
  (mcp/pool_stop.py). This KernelBox is the person's own, so they may always force it, which
  cancels every call on the pool first, their own run in flight too; without force a busy pool
  answers ``pool_busy``, so the page can ask for one confirm. No rate limit applies.

Every page key is the same person's, so a page acts on every page's work, not only its own
browser's. On a KernelBox that also serves /mcp, the trusted pools are shared with its trusted
agents, so a page's window applies to their runs too, as a gpu_warm set of theirs does."""
from __future__ import annotations

import asyncio
import logging
import time
from types import MappingProxyType

from kernelbox.mcp import auth
from kernelbox.mcp import page_link
from kernelbox.mcp import pool_stop
from kernelbox.mcp import spend
from kernelbox.mcp import validate
from kernelbox.mcp.page_link import Refusal, ToolRefusal

log = logging.getLogger("kbox.mcp")

#: How long the pools' status reads may take, one thread each, before a pool is left out.
READ_WAIT_S = 10.0
#: How long a stop waits for the pools' windows to be cut.
CUT_WAIT_S = 30.0
#: A stop's word on containers still up, each of which stops by itself once its window (now Modal's
#: 2 s floor) and Modal's stop lag of about 35 s have passed. A boot input still waiting for a
#: container is not taken back by FunctionCall.cancel (a cancelled, queued L4 boot ran 8 to 31 min
#: later), so one may start after the stop, and it reads the floor too.
STOPPED_WORDS = ("Any GPU still up stops within about 40 s. One that was still waiting to start may "
                 "still start later, and it then stops within about 40 s.")


def _pool_admin_allowed(st) -> bool:
    """Whether ``/page/v1/gpu`` may mutate shared trusted pools or daily spend limits."""
    settings = getattr(st, "settings", None)
    return bool(getattr(settings, "page_only", False)
                or getattr(settings, "page_pool_admin", False))


def _advertised_actions(st) -> tuple[str, ...]:
    if _pool_admin_allowed(st):
        return tuple(sorted(_ACTIONS))
    return ("cancel", "status")


_POOL_ADMIN_ACTIONS = frozenset({"keep_warm", "limit", "stop", "stop_warm"})


def controller(st):
    """``gpu(action, args, *, agent_id)`` for ``page_link.make_page_app``, over ServerState
    ``st``. A refusal with a code (the spend cap's, keep_warm_out_of_range, a limit's) comes back
    as a ToolRefusal with that code."""
    async def gpu(action: str, args: dict, *, agent_id: str) -> dict:
        # In the route's own task for this action, whose context ends with it.
        auth.enter_page_identity(agent_id)
        if action in _POOL_ADMIN_ACTIONS and not _pool_admin_allowed(st):
            raise ToolRefusal(
                "pool_admin_disabled",
                f"/page/v1/gpu {action!r} is disabled on a mixed-owner server",
                "Set KBOX_PAGE_POOL_ADMIN=1 (or serve page-only with KBOX_PAGE_ONLY=1) "
                "if page keys should control shared pools and limits.",
            )
        # No action waits for the local GPU's driver probe: only Modal's GPU has the warm pools
        # whose gpu_type an action checks against the served catalog, and a cancel or a stop must
        # reach running work even when cuInit hangs.
        try:
            return await _ACTIONS[action](st, args, agent_id)
        except (Refusal, ToolRefusal):
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code:
                raise ToolRefusal(code, str(getattr(exc, "error", None) or exc),
                                  str(getattr(exc, "hint", "") or "")) from None
            raise
    return gpu


# ── the pools ─────────────────────────────────────────────────────────────


def _pool_types() -> list:
    """The GPU types whose trusted pool a page can have used: the ones the catalog offers a
    standard caller, and the server's default."""
    from kernelbox.backends import get_config
    from kernelbox.served_catalog import served_catalog
    out = [g["gpu_type"] for g in served_catalog(admin=False).get("gpus", ())
           if g.get("selectable")]
    default = get_config().modal_gpu_type
    if default and default not in out:
        out.append(default)
    return out


def _retrieved(fut) -> None:
    if not fut.cancelled():
        fut.exception()


async def _bounded(work: dict, wait_s: float) -> "tuple[dict, dict]":
    """Await every awaitable of ``work`` ({name: awaitable}) at once for at most ``wait_s``.
    -> ({name: result}, {name: why it has none}). One still running then goes on by itself."""
    futs = {name: asyncio.ensure_future(aw) for name, aw in work.items()}
    if futs:
        await asyncio.wait(futs.values(), timeout=wait_s)
    done, failed = {}, {}
    for name, fut in futs.items():
        if not fut.done():
            fut.add_done_callback(_retrieved)
            failed[name] = f"no answer within {wait_s:g} s"
        elif fut.exception() is not None:
            exc = fut.exception()
            failed[name] = f"{type(exc).__name__}: {exc}"[:200]
        else:
            done[name] = fut.result()
    return done, failed


def _is_page(agent) -> bool:
    return isinstance(agent, str) and agent.startswith(page_link.PAGE_AGENT_PREFIX)


def _queue(st, agent_id: str) -> list:
    """Every page's GPU queue rows, in gpu_queue's shape: ``mine`` marks this browser's, and
    ``cancellable`` every row a cancel would stop now, since any page may cancel any page's."""
    out = []
    for e in st.gpu_jobs.entries(visibility="all", viewer=agent_id)["entries"]:
        if _is_page(e.get("agent")):
            e["cancellable"] = e["stoppable"]
            out.append(e)
    return out


def _set_window(gpu_type: str, keep_warm_s: int):
    from kernelbox import modal_sandbox as ms
    return lambda: asyncio.to_thread(ms.gpu_warm_set, posture="trusted", gpu_type=gpu_type,
                                     keep_warm_s=keep_warm_s)


def _reset_window(gpu_type: str):
    from kernelbox import modal_sandbox as ms
    return lambda: asyncio.to_thread(ms.gpu_warm_reset, posture="trusted", gpu_type=gpu_type)


# ── the actions ───────────────────────────────────────────────────────────


async def _status(st, args, agent_id) -> dict:
    from kernelbox.mcp.tools import run as run_tools
    warm = []
    if spend.on_modal():
        from kernelbox import modal_sandbox as ms
        pools, failed = await _bounded(
            {t: asyncio.to_thread(ms.gpu_warm_status, posture="trusted", gpu_type=t)
             for t in _pool_types()}, READ_WAIT_S)
        for t, why in sorted(failed.items()):
            log.warning("page gpu status: the %s pool was not read: %s", t, why)
        for t in sorted(pools):                     # cold ones too: the page tells them apart
            run_tools.add_idle_tail(pools[t])
            warm.append(pools[t])
    return {"ok": True, "warm": warm, "queue": _queue(st, agent_id), "spend": spend.status(st),
            "actions": list(_advertised_actions(st))}


def _offered(gpu_type, action: str) -> str:
    """``gpu_type`` as the catalog spells it, when this KernelBox offers it to a page."""
    if not isinstance(gpu_type, str) or not gpu_type.strip():
        raise Refusal(400, "bad_request", f"{action} takes gpu_type, a GPU type of the status's "
                                          "gpu_catalog")
    try:
        label = validate._coerce_open_gpu_type(gpu_type)
    except (ValueError, PermissionError):
        label = None
    if label is None:
        raise ToolRefusal("gpu_type_not_offered",
                          f"This KernelBox offers no GPU type {gpu_type.strip()[:40]!r}",
                          "Choose one its gpu_catalog marks selectable.")
    return label


async def _keep_warm(st, args, agent_id) -> dict:
    from kernelbox import _gpu_warm
    from kernelbox.mcp.tools import run as run_tools
    if not spend.on_modal():     # first: off Modal the gpu_type is never read
        raise ToolRefusal("unsupported", "This KernelBox's GPU is not Modal's, so it keeps no "
                                         "window to set")
    gpu_type = _offered(args.get("gpu_type"), "keep_warm")
    keep = args.get("keep_warm_s")                  # None: back to the deploy's window
    if keep is not None and not _gpu_warm.keep_warm_s_ok(keep):
        raise _gpu_warm.KeepWarmOutOfRange(keep)
    log.info("page gpu keep_warm gpu=%s keep_warm_s=%s", gpu_type, keep)
    apply = _reset_window(gpu_type) if keep is None else _set_window(gpu_type, keep)
    res = await spend.charged_window(st, "trusted", gpu_type, keep, apply)
    run_tools.add_idle_tail(res)
    return dict(res, ok=True)


async def _cancel(st, args, agent_id) -> dict:
    from kernelbox.mcp.tools import gpu as gpu_tools
    row_id = args.get("id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise Refusal(400, "bad_request", "cancel takes id, a row id from the status's queue")
    agent = dict(st.gpu_jobs.owners()).get(row_id)
    # A page row is cancelled as its own page agent would cancel it; any other row is no page's.
    out = await gpu_tools.cancel_row(st, row_id, (agent, None, False) if _is_page(agent) else None)
    if not out.get("cancelled"):
        return {"ok": False, "code": out["code"], "error": out["error"], "hint": ""}
    return dict(out, ok=True)


async def _limit(st, args, agent_id) -> dict:
    usd = args.get("usd_per_day")
    if isinstance(usd, bool) or not isinstance(usd, (int, float)):
        raise Refusal(400, "bad_request", "limit takes usd_per_day, a number of US dollars")
    try:
        await asyncio.to_thread(spend.set_limit, st, usd)
    except spend.LimitRefused:
        raise
    except Exception as exc:                        # noqa: BLE001 — the store failed: nothing changed
        log.warning("page gpu limit: keeping the limit failed: %s", type(exc).__name__)
        raise ToolRefusal("unavailable", "This KernelBox could not keep the new limit, so the "
                                         "one before stays", "Retry in a moment.") from None
    return dict(spend.status(st), ok=True)


def _sweep(st, stopping: dict, left: list) -> None:
    """Cancel every page's queued and running GPU request, as its own page's gpu_queue_cancel
    would, then every page's unfinished batch (pool_stop.sweep)."""
    from kernelbox.mcp.tools import gpu as gpu_tools
    pool_stop.sweep(st, stopping, left,
                    rows=st.gpu_jobs.owned_rows(lambda row: _is_page(row["agent"])),
                    jobs=st.batch_jobs.unfinished(page_link.PAGE_AGENT_PREFIX),
                    why=gpu_tools.CANCELLED_WORDS)


async def _cut(st, gpu_type: str) -> "tuple[dict, float | None]":
    """One pool's window cut to Modal's floor -> (gpu_warm set's reply, the window the page
    controls held for it just before, read under the pool's lock, or None)."""
    sp, was = spend.of(st), []
    set_floor = _set_window(gpu_type, 0)

    async def apply():
        held = sp.budget.windows.get(gpu_type.upper()) if sp is not None else None
        was.append(None if held is None else held[0])
        return await set_floor()
    res = await spend.charged_window(st, "trusted", gpu_type, 0, apply)
    return res, (was[0] if was else None)


async def _stop(st, args, agent_id) -> dict:
    from kernelbox._gpu_warm import GPU_WARM_OFF_WINDOW_S
    from kernelbox.mcp.tools import gpu as gpu_tools
    stopping, left = {}, []
    _sweep(st, stopping, left)
    keep_warm, failed = [], []
    if spend.on_modal():
        sp = spend.of(st)
        pools = {t.upper(): t for t in _pool_types()}
        for gpu in (sp.budget.windows if sp is not None else ()):
            pools.setdefault(gpu, gpu)              # a pool the catalog no longer offers
        cuts = {t: _cut(st, t) for t in pools.values()}
        done, why = await _bounded(cuts, CUT_WAIT_S)
        for t in sorted(cuts):
            res, was = done.get(t, (None, None))
            if not spend.applied(res):
                failed.append({"gpu_type": t, "error": why.get(t) or str(
                    (res or {}).get("state_error") or (res or {}).get("why") or "not applied")})
            elif was is not None and was > GPU_WARM_OFF_WINDOW_S:
                keep_warm.append({"gpu_type": t, "was_s": was})
    _sweep(st, stopping, left)                      # what entered the queue while they were cut
    # The stops land on the loop's next turns: wait for the work to go, briefly.
    await pool_stop.wait_settled(st, stopping, gpu_tools.CANCEL_WAIT_S)
    stayed = [k for k, gone in stopping.items() if not gone()]
    log.info("page gpu stop: %d cancelled, %d not stopped, %d window(s) cut, %d failed",
             len(stopping) - len(stayed), len(left) + len(stayed), len(keep_warm), len(failed))
    return {"ok": True, "keep_warm": keep_warm, "cancelled": len(stopping) - len(stayed),
            "not_stopped": left + stayed, "failed": failed, "note": STOPPED_WORDS}


async def _stop_warm(st, args, agent_id) -> dict:
    if not spend.on_modal():     # first: off Modal the gpu_type is never read
        raise ToolRefusal("unsupported", "This KernelBox's GPU is not Modal's, so it has no warm "
                                         "pool to stop")
    gpu_type = _offered(args.get("gpu_type"), "stop_warm")
    force = args.get("force")
    if force is None:
        force = False
    if not isinstance(force, bool):
        raise Refusal(400, "bad_request", "stop_warm takes force, true or false")
    log.info("page gpu stop_warm gpu=%s force=%s", gpu_type, force)
    return await pool_stop.stop(st, gpu_type, force=force)


_ACTIONS = MappingProxyType({"status": _status, "keep_warm": _keep_warm, "cancel": _cancel,
                             "limit": _limit, "stop": _stop, "stop_warm": _stop_warm})
