"""``kbox mcp --storeless``: one shared server that keeps no store.

A self-host box runs one KernelBox for its owner and every person, with one GPU queue. Persons'
work must not outlive its reply there, so the server keeps no task store, artifact store or
persistence store, offers no blob staging and no CompileIQ, and sends NCU reports and power series
back inline in the reply (``ephemeral_stores.stores_off``). Its submission tracker and rate
buckets live in memory, and it runs GPU work only on this host's GPU. Its owner's SASS edits keep
the shared verdict store, a hashed cache keyed by cubin sha; a person's never touch it.

It never restarts, and keeps the normal warm worker reserve and, for its owner, the hashed compile
caches. A person-tier request runs in the keep-nothing scope (rsi_core.serve_mode.keep_nothing,
set by the auth middleware), so a guest's work reaches no shared cache and no line of kbox.log.
The mode is strictly opt-in. Only the self-host supervisor passes it, and every
other server, Modal's and Mode C's included, keeps its stores, staging and CompileIQ.
"""
from __future__ import annotations

from kernelbox.mcp.settings import FIELDS_BY_NAME, worker_output_environment

#: The stores --storeless turns off, whatever Mode C's defaults.
STORE_FIELDS = ("task_store", "artifact_store", "persistence_store")


def flag_refusal(s, explicit) -> "str | None":
    """Why the command line cannot start a storeless server, before Mode C fills its defaults, or
    None. A store the operator named is refused rather than silently dropped."""
    named = []
    for name in STORE_FIELDS:
        field = FIELDS_BY_NAME[name]
        if name in explicit:
            named.append(field.flags[0])
        elif name in s.env_set:
            named.append(field.env[0])
    if named:
        return (f"--storeless keeps no store, so it refuses {', '.join(named)}: "
                f"drop {'it' if len(named) == 1 else 'them'}")
    return None


def gpu_refusal(s) -> "str | None":
    """Why a storeless server cannot use its GPU backend, after Mode C (which picks Modal unless
    the command line names a backend), or None. Ordinary Modal dispatch spills a large result into
    the task-store Volume (returns/), a store this mode does not keep, so only this host's GPU
    serves it."""
    if s.gpu_backend != "local":
        return (f"--storeless runs GPU work only on this host's GPU (--gpu-backend local), not "
                f"{s.gpu_backend}: Modal dispatch keeps large results in the task-store Volume. "
                "With --mode-c, name --gpu-backend local")
    return None


def worker_refusal(env=None) -> "str | None":
    """Why a storeless server cannot use the worker output settings it was given, or None. Both
    write a person's kernel output to a lasting file: inherited worker stdout reaches kbox.log
    (the supervisor joins stdout and stderr), and a deploy-wide sanitizer log is a file of its own.
    A warm worker is started before the request it serves, so the request cannot turn them off."""
    env = worker_output_environment(env)
    named = []
    if env.get("KBOX_WORKER_STDOUT", "").strip().lower() == "inherit":
        named.append("KBOX_WORKER_STDOUT=inherit")
    if env.get("KBOX_WORKER_SANITIZER_LOG"):
        named.append("KBOX_WORKER_SANITIZER_LOG")
    if named:
        return (f"--storeless serves persons, whose kernel output must not outlive its reply, so it "
                f"refuses {' and '.join(named)}: unset {'it' if len(named) == 1 else 'them'}")
    return None


def start(s):
    """The settings with every store off and streamable-http served as stateless JSON: a stateful
    MCP session runs each call as the request that opened it, so a later request's identity and
    sub-client would never reach its tool. From here on every worker the server starts runs under its
    Landlock rule set or does not start, unless the server's environment says KBOX_WORKER_CONFINE=on
    or off (_worker_ipc.require_confinement, which imports no torch, as the server's start must not)."""
    from kernelbox import _worker_ipc
    _worker_ipc.require_confinement()
    changes: dict = {name: None for name in STORE_FIELDS}
    if s.transport == "streamable-http":
        changes["stateless_json"] = True
    return s.replace(**changes)
