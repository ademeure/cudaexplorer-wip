#!/usr/bin/env python3
"""Human-facing view of the shared KernelBox GPU pool.

Calls the MCP `server_status` tool and renders the multi-tenant fairness state:
your class, who's running, queue depth per class, and whether the LLM floor is
met — so a human (or LLM) can see at a glance how the shared pool is allocated
and whether their work is being prioritized.

    python scripts/kbox_status.py            # one-shot
    python scripts/kbox_status.py --watch 2  # refresh every 2s

Env: KBOX_MCP_TOKEN (or --mcp-token), KBOX_MCP_URL (or --mcp-url).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import time



def _bar(frac: float, width: int = 16) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "█" * n + "·" * (width - n)


def format_status(status: dict) -> str:
    """A server_status dict as a shared-pool summary."""
    if not isinstance(status, dict):
        return "(no status)"
    lines = ["KernelBox shared GPU pool — status"]
    cls = status.get("your_class")
    tier = status.get("your_tier")
    cfg = status.get("config") if isinstance(status.get("config"), dict) else {}
    who = []
    if cls:
        who.append(f"class={cls}")
    if tier:
        who.append(f"tier={tier}")
    if who:
        lines.append("  you: " + "  ".join(who))

    q = status.get("gpu_queue") if isinstance(status.get("gpu_queue"), dict) else {}
    concurrency = q.get("concurrency", cfg.get("gpu_concurrency", "?"))
    active = q.get("active")
    active_count = (sum(active.values()) if isinstance(active, dict)
                    else q.get("active_count", 0))
    waiting = q.get("waiting", 0)
    served = q.get("total_served", 0)
    lines.append(f"  pool: {concurrency} slots · {active_count} running · "
                 f"{waiting} waiting · {served} served")

    # Admin-visible only: server_status gates gpu_keepwarm.
    kw = status.get("gpu_keepwarm")
    if isinstance(kw, dict):
        kcfg = kw.get("config") if isinstance(kw.get("config"), dict) else {}
        minc = kcfg.get("min_containers")
        last = kw.get("last_result") if isinstance(kw.get("last_result"), dict) else {}
        if minc:
            lines.append(f"  warm floor: {minc} container(s) "
                         f"({'armed' if last.get('armed') else 'idle'})")

    sched = q.get("scheduler") if isinstance(q.get("scheduler"), dict) else None
    if not q.get("priority_scheduler") or not sched:
        lines.append("  priority scheduler: OFF (FIFO)")
        return "\n".join(lines)

    lines.append("  priority scheduler: ON")
    running = sched.get("running", {}) if isinstance(sched.get("running"), dict) else {}
    pending = sched.get("pending", {}) if isinstance(sched.get("pending"), dict) else {}
    share = sched.get("recent_gpu_share", {}) if isinstance(
        sched.get("recent_gpu_share"), dict) else {}
    lines.append(f"    human:  running {running.get('human', 0)}  "
                 f"pending {pending.get('human', 0)}")
    floor = share.get("llm_floor")
    met = share.get("llm_floor_met")
    llm_share = share.get("llm")
    extra = ""
    if floor is not None and llm_share is not None:
        extra = (f"   (floor {floor:.0%} · recent share {llm_share:.0%} · "
                 f"{'MET' if met else 'BELOW'})")
    lines.append(f"    llm:    running {running.get('llm', 0)}  "
                 f"pending {pending.get('llm', 0)}{extra}")
    if isinstance(llm_share, (int, float)):
        lines.append(f"    share:  human {_bar(1 - llm_share)} "
                     f"llm {_bar(llm_share)}")

    if cls == "human":
        lines.append("  → human-class: your work bursts ahead of background "
                     "LLM campaigns.")
    elif cls == "llm":
        ok = "your floor is being honored" if met else \
            "your floor is below target — it will recover as humans idle"
        lines.append(f"  → llm-class: background, but guaranteed a floor "
                     f"({ok}).")
    return "\n".join(lines)



async def _fetch_status(args) -> dict:
    from _kbox_mcp import (
        _MCPClient, _extract_mcp_payload, _mcp_token_from_env, require_mcp_url,
    )
    url = require_mcp_url(args.mcp_url)
    token = args.mcp_token or _mcp_token_from_env()
    if not token:
        raise SystemExit("Missing MCP token (KBOX_MCP_TOKEN or --mcp-token)")
    async with _MCPClient(url, token,
                          open_timeout_s=args.mcp_open_timeout_s) as client:
        raw, _t = await client.call_tool("server_status", {}, label="server_status")
        return _extract_mcp_payload(raw)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", type=float, default=0.0,
                   help="refresh every N seconds (0 = one-shot)")
    p.add_argument("--mcp-url", default="")
    p.add_argument("--mcp-token", default="")
    p.add_argument("--mcp-open-timeout-s", type=float, default=120.0)
    args = p.parse_args(argv)

    def _once():
        try:
            status = asyncio.run(_fetch_status(args))
        except SystemExit:
            raise
        except Exception as exc:                           # noqa: BLE001
            print(f"  !! status error: {type(exc).__name__}: {exc}")
            return
        print(format_status(status))

    if args.watch <= 0:
        _once()
        return
    try:
        while True:
            print("\x1b[2J\x1b[H", end="")
            print(f"[{time.strftime('%H:%M:%S')}]")
            _once()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
