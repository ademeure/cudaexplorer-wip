"""Isolated CompileIQ search process speaking a JSON-lines objective/score protocol. The only
module importing the optional ``compileiq`` package, run as a child (``python -m
kernelbox.compileiq_worker search.json``); never bundled (NVIDIA EULA). No GPU work: the
coordinator owns compiles, admission and validation. stdout is protocol only."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
from pathlib import Path
import sys
import signal
import tempfile


def main():
    wire = sys.stdout
    # The native engine inherits stdin: keep the score pipe on a private descriptor.
    scores = os.fdopen(os.dup(sys.stdin.fileno()))
    with open(os.devnull) as null:
        os.dup2(null.fileno(), 0)
    def terminate(_signum, _frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    with contextlib.redirect_stdout(sys.stderr):
        from compileiq.ciq import Search
        from compileiq.search_spaces.compilers import PtxasSearchSpace
        from compileiq.types import INVALID_SCORE, SearchConfiguration, WorkerTypes
        from compileiq.utils.helpers import save_compiler_config

        config = json.loads(Path(sys.argv[1]).read_text())
        # The engine's run files (main_config.json, search_space.json) go here when the server
        # names a folder, as it does for a campaign that must keep nothing on disk; else under
        # ~/.cache/compileiq.
        place = {"cache_folder": config["cache_folder"]} if config.get("cache_folder") else {}
        # AsyncWorker may queue a whole population; the lock keeps one objective outstanding, so no
        # GPU contention and unambiguous replies.
        locks = [None, None]

        async def objective(params):
            loop = asyncio.get_running_loop()
            if locks[0] is not loop:
                locks[:] = [loop, asyncio.Lock()]
            async with locks[1]:
                print("objective: exporting controls", file=sys.stderr, flush=True)
                with tempfile.TemporaryDirectory(prefix="kbox-ciq-") as folder:
                    path = Path(folder) / "controls.acf"
                    save_compiler_config(str(path), params)
                    wire.write(json.dumps({"type": "candidate", "acf_b64": base64.b64encode(path.read_bytes()).decode()}) + "\n")
                    wire.flush()
                    reply = await asyncio.to_thread(scores.readline)
                    print("objective: received score", file=sys.stderr, flush=True)
                    if not reply:
                        raise EOFError("MCP coordinator closed the score channel")
                    score = json.loads(reply)["score"]
                    return INVALID_SCORE if score is None else score

        space = PtxasSearchSpace(**{k: config[k] for k in ("version", "variant", "tag") if k in config})
        with Search(objective_function=objective, search_space=space,
                    search_config=SearchConfiguration(problem_type="min", **{k: config[k] for k in ("pool_size", "generations", "mutate_rate", "init_with_true_random_threshold") if k in config}),
                    worker_type=WorkerTypes.ASYNC, disable_progress_bar=True,
                    exit_on_failure=False, **place) as search:
            wire.write(json.dumps({"type": "metadata", "value": search.search_space_resolution_metadata}) + "\n")
            wire.flush()
            search.start()


if __name__ == "__main__":
    main()
