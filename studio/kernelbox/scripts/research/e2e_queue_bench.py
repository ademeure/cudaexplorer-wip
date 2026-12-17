"""Measure modal.Queue latency against a .remote() baseline: a raw put+get from one
client, a full client -> worker -> client round trip, the same pipelined with N in flight,
and a trivial .remote() call."""
import asyncio
import json
import sys
import time

import modal
from pathlib import Path

from rsi_core import deploy_guard

# The checkout this deploys from (deploy_guard rule B).
REPO = Path(__file__).resolve().parents[4]
# A raw ``modal deploy`` names its environment and ships a clean checkout.
deploy_guard.refuse_raw_modal_deploy("e2e_queue_bench.py", root=REPO)

app = modal.App("kbox-queue-bench")

image = (modal.Image.debian_slim(python_version="3.10")
         .pip_install("fastapi==0.115.0"))

req_q = modal.Queue.from_name("kbox-qb-req", create_if_missing=True)
res_q = modal.Queue.from_name("kbox-qb-res", create_if_missing=True)


@app.function(image=image, region="eu", timeout=600,
              scaledown_window=300)
def worker_loop(max_seconds: int = 60) -> int:
    """Long-running worker moving requests to responses until
    timeout; spawned in the background."""
    import time as _t
    _req = modal.Queue.from_name("kbox-qb-req")
    _res = modal.Queue.from_name("kbox-qb-res")
    t0 = _t.time()
    served = 0
    while _t.time() - t0 < max_seconds:
        try:
            msg = _req.get(timeout=2)
        except Exception:
            continue
        _res.put({"echo": msg, "served_at": _t.time()})
        served += 1
    return served


@app.function(image=image, region="eu", timeout=60)
def noop_remote(payload: dict) -> dict:
    return {"echo": payload, "ok": True}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "measure"

    if cmd == "deploy":
        # Never Modal's default environment or a dirty checkout: ``deploy --env <env>
        # [--allow-dirty]`` or MODAL_ENVIRONMENT (not main).
        env_arg = None
        if "--env" in sys.argv[2:]:
            i = sys.argv.index("--env", 2)
            env_arg = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
        try:
            env = deploy_guard.select(deploy_guard.environment(env_arg))
            print(f"[deploy] {deploy_guard.clean_tree(REPO, '--allow-dirty' in sys.argv[2:])}")
        except deploy_guard.Refused as exc:
            sys.exit(f"[deploy] refused: {exc}. Nothing was deployed.")
        with modal.enable_output():
            app.deploy(environment_name=env)
        print("queue bench app deployed")
        sys.exit(0)

    worker_loop_fn = modal.Function.from_name(
        "kbox-queue-bench", "worker_loop")
    noop_fn = modal.Function.from_name(
        "kbox-queue-bench", "noop_remote")

    def pctls(xs):
        xs = sorted(xs)
        n = len(xs)
        return (f"min={xs[0]:6.1f}  p10={xs[max(0,n//10-1)]:6.1f}  "
                f"p50={xs[n//2]:6.1f}  p90={xs[max(0,(9*n)//10-1)]:6.1f}  "
                f"max={xs[-1]:6.1f}")

    # (1) raw put+get, no worker
    print("\n=== (1) raw put+get on a single queue (no worker) ===")
    try:
        while True:
            req_q.get(timeout=0.5)
    except Exception:
        pass

    xs_put = []
    xs_get = []
    xs_rt = []
    req_q.put("warmup")
    req_q.get()

    for i in range(20):
        t = time.monotonic()
        req_q.put(f"msg{i}")
        xs_put.append((time.monotonic() - t) * 1000)

        t = time.monotonic()
        v = req_q.get()
        xs_get.append((time.monotonic() - t) * 1000)

        t = time.monotonic()
        req_q.put(f"rt{i}")
        _ = req_q.get()
        xs_rt.append((time.monotonic() - t) * 1000)

    print(f"  put       {pctls(xs_put)}")
    print(f"  get       {pctls(xs_get)}")
    print(f"  put+get   {pctls(xs_rt)}")

    # (2) full pipeline through the worker
    print("\n=== (2) worker-in-loop full pipeline (client→worker→client) ===")
    for q in (req_q, res_q):
        try:
            while True:
                q.get(timeout=0.5)
        except Exception:
            pass

    print("  spawning worker_loop...")
    worker_handle = worker_loop_fn.spawn(30)
    time.sleep(2.0)

    xs_pipe = []
    req_q.put({"payload": "warmup"})
    res_q.get(timeout=10)
    for i in range(20):
        t = time.monotonic()
        req_q.put({"payload": f"call{i}"})
        _ = res_q.get(timeout=10)
        xs_pipe.append((time.monotonic() - t) * 1000)

    print(f"  pipeline  {pctls(xs_pipe)}")

    # (3) pipelined burst
    print("\n=== (3) pipelined burst (push N, then drain N) ===")
    for N in [1, 2, 5, 10, 20, 50]:
        try:
            while True:
                res_q.get(timeout=0.2)
        except Exception:
            pass
        t = time.monotonic()
        for i in range(N):
            req_q.put({"payload": f"burst{i}"})
        for _ in range(N):
            res_q.get(timeout=30)
        dt = (time.monotonic() - t) * 1000
        print(f"  N={N:3d}  wall={dt:7.1f} ms   per-call={dt/N:6.1f} ms   "
              f"throughput={1000*N/dt:5.1f} calls/s")

    # (4) baseline .remote()
    print("\n=== (4) baseline .remote() on same image (warmup+20 calls) ===")
    noop_fn.remote({"hello": "warm"})
    xs_remote = []
    for i in range(20):
        t = time.monotonic()
        noop_fn.remote({"i": i})
        xs_remote.append((time.monotonic() - t) * 1000)
    print(f"  remote    {pctls(xs_remote)}")

    print("\n(worker will drain remaining inputs and exit on its own)")
