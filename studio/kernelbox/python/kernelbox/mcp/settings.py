"""Every setting of the KernelBox MCP server, in one table.

A row names the field, its environment variables (the first present wins),
parser, default and, for a flag, the argparse spelling; the CLI and the Modal
entry point read the same rows. Auth tokens are secrets, so auth.py reads them
and no Settings (whose repr can reach a log) holds one. Nothing outside this
module and auth.py reads ``os.environ``.
"""
from __future__ import annotations

from types import MappingProxyType

import dataclasses
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("kbox.mcp")

_TRUE = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"", "0", "false", "no", "off"})


# Parsers: (raw string, env name) -> value, or a ValueError naming the variable.
def _strict(cast, *, lo=None, hi=None, finite=True):
    def parse(raw, name):
        try:
            value = cast(raw.strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"env var {name}={raw!r} is not a valid "
                             f"{cast.__name__}: {exc}") from exc
        if finite and isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"env var {name}={raw!r} coerced to non-finite "
                             f"({value}); use a finite positive number")
        if lo is not None and value < lo:
            raise ValueError(f"env var {name}={value} below minimum {lo}")
        if hi is not None and value > hi:
            raise ValueError(f"env var {name}={value} above maximum {hi}")
        return value
    return parse


def _async_placement(raw, name):
    value = _strict(float, lo=0.0, hi=24 * 3600)(raw, name)
    if value <= 0:
        raise ValueError(
            f"env var {name}={value}: a submit_cubin_batch job would be stopped at its first look "
            f"at Modal, before a cold container can start (that takes seconds to minutes). Set "
            f"it above 0, such as the default {DEFAULT_ASYNC_PLACEMENT_S:g}, or unset it")
    return value


def _lenient(cast, default, *, lo=None, hi=None, warn=False):
    """Malformed -> the default. Without ``warn`` this is kerneltools.knobs (NaN
    -> the default, out of range clamped); with it, the scheduler knobs'
    parser (a warning, and NaN passes to _priority_sched_config's clamps)."""
    def parse(raw, name):
        try:
            value = cast(raw)
        except (TypeError, ValueError):
            if warn:
                log.warning("env %s=%r not a%s %s; using %s", name, raw,
                            "n" if cast is int else "", cast.__name__, default)
            return default
        if value != value and not warn:
            return default
        if lo is not None and value < lo:
            value = lo
        if hi is not None and value > hi:
            value = hi
        return value
    return parse


def _or_default(parse, default):
    """``parse``, but a refusal warns and keeps the default: for knobs read at
    import, where a typo must not stop the router."""
    def wrapped(raw, name):
        try:
            return parse(raw, name)
        except ValueError as exc:
            log.warning("%s; using the default %s", exc, default)
            return default
    return wrapped


def _bool(raw, name):
    return raw.strip().lower() in _TRUE


def _one(raw, name):
    return raw == "1"


def _not_off(raw, name):
    return raw.strip().lower() not in _OFF


def _text(raw, name):
    return raw


def _serve_mode_flag(raw, name):
    """rsi_core.serve_mode's reading of a mode switch: "1" is on, empty or "0" is off, and anything
    else refuses, so a typo never reads as off."""
    value = raw.strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{name}={raw!r} is invalid: use 1 for on, or 0 or unset for off")


def _name(raw, name):
    # Blank is unset, so a fallback variable is consulted.
    return raw.strip()


def _raw(raw, name):
    # Even empty: an empty value means something.
    return raw


def _words(raw, name):
    return frozenset(a.strip() for a in raw.split(",") if a.strip())



def _package(raw, name):
    value = raw.strip().lower()
    if value not in ("", "fast", "full"):
        raise ValueError(f"env var {name}={raw!r} is not one of ['fast', 'full'] (or unset)")
    return value


#: the global scheduling preset's variable (rsi_core.sched_presets.ENV), which the sched_default
#: row reads like any other setting's
SCHED_DEFAULT_ENV = "KG_SCHED_DEFAULT"

def _sched_default(raw, name):
    """The sass_* tools' global scheduling preset (rsi_core.sched_presets): a preset KernelBox runs, an
    old name included, kept by its new name; blank is unset. A lowering, or a name KernelBox does not
    run, stops the server at start-up: a global default never goes below NVIDIA's own spacing."""
    value = raw.strip()
    if not value:
        return None
    from rsi_core import sched_presets
    from kerneltools import sassedit as _se_api
    try:
        spec = _se_api.parse_sched_mode(value, where=name)
        sched_presets.check_global(spec, where=f"the global default ({name})")
    except ValueError as exc:
        raise ValueError(f"sched_default ({name}={raw!r}): {exc}") from None
    return spec.spelling


def _sched_default_flag(raw):
    # argparse keeps an ArgumentTypeError's words; a ValueError would read "invalid value"
    import argparse
    try:
        return _sched_default(raw, "--sched-default")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


_ORIGIN_RE = re.compile(r"(https)://[a-z0-9.-]+(?::([1-9][0-9]{0,4}))?"
                        r"|(http)://(?:localhost|127\.0\.0\.1|\[::1\])(?::([1-9][0-9]{0,4}))?")


def _page_origins(raw, name):
    """Exact page origins, as a browser sends them: https, or http on this machine only. A typo
    stops the server rather than silently refusing the page."""
    origins = _words(raw, name)
    bad = sorted(o for o in origins if not _origin_as_sent(o))
    if bad:
        raise ValueError(f"env var {name}: {bad} are not origins as a browser sends them; write "
                         "each as https://host or https://host:port (lowercase, no path, no "
                         "trailing slash, a port from 1 to 65535 with no leading zero and never "
                         "the scheme's own 443 or 80)")
    return origins


def _origin_as_sent(origin: str) -> bool:
    """Whether a browser could send ``origin`` exactly: a browser writes the port in decimal with
    no leading zero, and leaves the scheme's own port out."""
    m = _ORIGIN_RE.fullmatch(origin)
    if not m:
        return False
    scheme, port = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    return port is None or (int(port) <= 65535
                            and int(port) != {"https": 443, "http": 80}[scheme])


def _sha256_hex(raw, name):
    value = raw.strip()
    if not value:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"env var {name}={raw!r} is not a sha256 (64 lowercase hex digits)")
    return value


def _choice(*choices):
    def parse(raw, name):
        if raw not in choices:
            raise ValueError(f"env var {name}={raw!r} is not one of {list(choices)}")
        return raw
    return parse


def _default_class(raw, name):
    value = str(raw).strip().lower()
    return value if value in ("human", "llm") else "human"


def _queue_visibility(raw, name):
    value = (raw or "all").strip().lower()
    if value in QUEUE_VISIBILITY_VALUES:
        return value
    log.warning("%s=%r invalid; using 'all'. Valid: %s",
                name, value, list(QUEUE_VISIBILITY_VALUES))
    return "all"


def _positive_bytes(raw, name):
    value = _strict(int)(raw, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _lease_drain(raw, name):
    value = _lenient(float, 10.0, lo=0.0)(raw, name)
    return value if math.isfinite(value) else 10.0


def _bg_eval_cap(raw, name):
    # Off unless an operator sets it: with the priority scheduler on, a 2 s default failed every
    # agent item that runs longer, and the ordinary per-item timeout already stops a hung kernel.
    value = _lenient(float, 0.0)(raw, name)
    if not math.isfinite(value):
        return None         # inf is no cap, not a silent 60 s one (E3-17)
    return None if value <= 0 else max(0.05, min(60.0, value))


def _report_wait(raw, name):
    if not str(raw).strip():
        return 20.0
    try:
        return max(0.0, min(120.0, float(raw)))
    except (TypeError, ValueError):
        log.warning("%s=%r is not a number; using %.1fs", name, raw, 20.0)
        return 20.0


QUEUE_VISIBILITY_VALUES = ("all", "anon", "self", "off")
DEFAULT_STORAGE_RPM = 600
DEFAULT_STORAGE_BURST = 100
DEFAULT_SUBMISSION_TIMEOUT_S = 120.0
DEFAULT_GPU_TASK_TIMEOUT_S = 120.0
#: kernelbox.modal_sandbox.DEFAULT_GPU_TIMEOUT's default (a test pins the pair)
DEFAULT_MODAL_GPU_TIMEOUT_S = 300
# A cold worker pays fork + cuInit + cuCtxCreate (~2.5 s) and a cold NVRTC
# compile before it binds its socket: 5 s killed legitimate cold spawns.
DEFAULT_GPU_EVAL_TIMEOUT_S = 10.0
# Modal runs each call in its own GPU container; the local backend has one GPU.
DEFAULT_GPU_CONCURRENCY = MappingProxyType({"local": 1, "modal": 4})
# A submit_cubin_batch job's wait for a Modal placement: the default (KBOX_MCP_ASYNC_PLACEMENT_S),
# and the longest a call may ask for with placement_wait_s (an agent waited 904 s for an
# L4 under the old 1800 s default, with nothing ending the wait sooner).
DEFAULT_ASYNC_PLACEMENT_S = 300.0
ASYNC_PLACEMENT_MAX_S = 1800.0



def worker_output_environment(env=None) -> dict:
    """Read the existing worker-output flags for startup privacy validation."""
    source = os.environ if env is None else env
    return {name: source.get(name, "") for name in
            ("KBOX_WORKER_STDOUT", "KBOX_WORKER_SANITIZER_LOG")}

@dataclass(frozen=True)
class Field:
    """One setting; ``flags`` and ``cli`` (the extra argparse keywords) make it a flag too."""
    name: str
    env: tuple = ()
    parse: Callable | None = None
    default: object = None
    doc: str = ""
    flags: tuple = ()
    group: str | None = None
    cli: dict = dataclasses.field(default_factory=dict)


_QOS, _PROBE, _AUTH = "QoS", "health probe", "authentication"
_TO = _strict(float, lo=0.1, hi=24 * 3600)

#: The table. CLI rows are in the order ``--help`` prints them.
FIELDS: tuple[Field, ...] = (
    # Command line: transport and presets.
    Field("mode_c", doc="Mac/laptop preset", flags=("--mode-c", "--modal-workers"),
          default=False, cli=dict(action="store_true", help=(
              "Mac/laptop preset: run the MCP server locally while Modal handles "
              "GPU work. Defaults to streamable-http on localhost, gpu=modal, local "
              "durable stores, and stateless JSON responses unless explicitly "
              "overridden."))),
    # A self-host's one shared server. Strictly opt-in, so
    # every other server, Modal's and Mode C's included, keeps its stores, staging and CompileIQ.
    Field("storeless", ("KBOX_MCP_STORELESS",), _serve_mode_flag, False,
          "storeless mode, local GPU only: no task, artifact or persistence store, no staging and "
          "no CompileIQ",
          ("--storeless",), cli=dict(action="store_true", help=(
              "Storeless mode, local GPU only (--gpu-backend local): no task, artifact or "
              "persistence store, no blob staging and no CompileIQ, and NCU reports and power "
              "series come back inline in the reply. It never restarts and keeps its compile "
              "caches (KBOX_MCP_STORELESS=1)"))),
    Field("transport", default="stdio", doc="MCP transport", flags=("--transport",),
          cli=dict(choices=["stdio", "sse", "streamable-http"],
                   help="MCP transport (default: stdio)")),
    Field("host", default="127.0.0.1", doc="bind address", flags=("--host",),
          cli=dict(help="Host to bind (default: 127.0.0.1)")),
    Field("port", default=8000, doc="bind port", flags=("--port",),
          cli=dict(type=int, help="Port (default: 8000)")),
    Field("token", doc="single admin bearer token", group=_AUTH),
    Field("tokens_file", doc="tokens JSON file", flags=("--tokens-file",), group=_AUTH,
          cli=dict(help="JSON file mapping tokens to agent IDs")),
    Field("generate_token", default=False, flags=("--generate-token",), group=_AUTH,
          cli=dict(action="store_true", help="Generate a secure random token and exit")),
    Field("selftest", default=False, flags=("--selftest",), group=_PROBE,
          cli=dict(action="store_true", help=(
              "Do NOT start a server. Run the client-side health probe of the MCP/Modal "
              "boundary (token file, reachability, handshake, local-vs-deployed tool "
              "parity, per-agent tier confirmed by observation) and exit 0=ok / 1=FAIL / "
              "2=UNMEASURABLE. Runs no GPU work."))),
    Field("selftest_url", flags=("--selftest-url",), group=_PROBE, cli=dict(
        metavar="URL", help="--selftest only: MCP endpoint to probe (default: KBOX_MCP_URL)")),
    Field("selftest_token_file", flags=("--selftest-token-file",), group=_PROBE, cli=dict(
        metavar="PATH", help="--selftest only: token JSON to probe with (default: "
        "KBOX_MCP_TOKEN_FILE, then ~/.config/kernelbox-mcp/tokens.json)")),
    Field("selftest_timeout", default=60.0, flags=("--selftest-timeout",), group=_PROBE,
          cli=dict(type=float, metavar="SECS",
                   help="--selftest only: per-request deadline (default: 60)")),
    Field("selftest_json", default=False, flags=("--selftest-json",), group=_PROBE,
          cli=dict(action="store_true", help="--selftest only: emit the probe report as JSON")),
    Field("mcp_url", ("KBOX_MCP_URL",), _text, doc="the MCP endpoint --selftest probes"),
    Field("mcp_token_file", ("KBOX_MCP_TOKEN_FILE",), _text,
          doc="the token JSON --selftest probes with"),
    Field("rpm", ("KBOX_MCP_RPM",), _strict(int), 30, "GPU requests/min per agent",
          ("--rate-limit",), _QOS, dict(type=int, metavar="RPM", help=(
              "Max GPU requests/min per agent (default: 30, KBOX_MCP_RPM)"))),
    Field("burst", ("KBOX_MCP_BURST",), _strict(int), 5, "rate-limit burst",
          ("--burst",), _QOS, dict(type=int, help=(
              "Rate limit burst allowance (default: 5, KBOX_MCP_BURST)"))),
    Field("storage_rpm", ("KBOX_MCP_STORAGE_RPM",), _strict(int), DEFAULT_STORAGE_RPM,
          "blob-tool requests/min per agent", ("--storage-rate-limit",), _QOS,
          dict(type=int, metavar="RPM", help=(
              "Max storage requests/min per agent for the blob tools "
              "(stage_blob, fetch_blob, promote_blob, share_blob; default: 600, "
              "KBOX_MCP_STORAGE_RPM)"))),
    Field("storage_burst", ("KBOX_MCP_STORAGE_BURST",), _strict(int), DEFAULT_STORAGE_BURST,
          "blob-tool burst", ("--storage-burst",), _QOS, dict(type=int, help=(
              "Storage rate limit burst allowance (default: 100, KBOX_MCP_STORAGE_BURST)"))),
    Field("gpu_concurrency", ("KBOX_MCP_GPU_CONCURRENCY",), _strict(int), None,
          "concurrent GPU evaluations (unset: 1 on the local backend, 4 on Modal, where "
          "each call bills its own GPU container; 1 serialises)",
          ("--gpu-concurrency",), _QOS, dict(type=int, help=(
              "Max concurrent GPU evaluations (default: local 1, Modal 4; "
              "KBOX_MCP_GPU_CONCURRENCY)"))),
    Field("max_queue", ("KBOX_MCP_MAX_QUEUE",), _strict(int), 20, "GPU queue depth",
          ("--max-queue",), _QOS, dict(type=int, help=(
              "Max queued GPU requests before rejecting (default: 20, KBOX_MCP_MAX_QUEUE)"))),
    Field("gpu_per_agent_cap", ("KBOX_MCP_GPU_PER_AGENT_CAP", "KBOX_GPU_QUEUE_PER_AGENT_CAP"),
          _strict(int), 4, "active+queued GPU requests per non-admin agent",
          ("--gpu-per-agent-cap",), _QOS, dict(type=int, help=(
              "Max active+queued GPU requests for one non-admin agent (default: 4, "
              "KBOX_MCP_GPU_PER_AGENT_CAP; legacy fallback KBOX_GPU_QUEUE_PER_AGENT_CAP)"))),
    Field("timeout", ("KBOX_MCP_TIMEOUT",), _strict(float), DEFAULT_SUBMISSION_TIMEOUT_S,
          "submission wall-clock timeout (s)", ("--timeout",), _QOS, dict(
              type=float, metavar="SECS",
              help="Submission wall-clock timeout (default: 120, KBOX_MCP_TIMEOUT)")),
    Field("gpu_task_timeout", ("KBOX_MCP_GPU_TASK_TIMEOUT_S",), _TO, DEFAULT_GPU_TASK_TIMEOUT_S,
          "default per-GPU-task timeout (s)", ("--gpu-task-timeout",), _QOS, dict(
              type=float, metavar="SECS", help=(
                  "Default per-GPU-task timeout (a tool's timeout_s overrides it) "
                  "(default: 120, KBOX_MCP_GPU_TASK_TIMEOUT_S)"))),
    Field("gpu_eval_timeout", ("KBOX_MCP_GPU_EVAL_TIMEOUT_S",), _TO, DEFAULT_GPU_EVAL_TIMEOUT_S,
          "in-container validation timeout (s)", ("--gpu-eval-timeout",), _QOS, dict(
              type=float, metavar="SECS", help=(
                  "In-container validation timeout passed to the GPU evaluator "
                  "(default: 10, KBOX_MCP_GPU_EVAL_TIMEOUT_S)"))),
    Field("placement_s", ("KBOX_MCP_PLACEMENT_S",), _strict(float, lo=0.0, hi=24 * 3600), 300.0,
          "extra wait for a Modal GPU container to start (s)", ("--placement-s",), _QOS, dict(
              type=float, metavar="SECS", help=(
                  "Seconds a Modal GPU call may wait for a container to be placed, ON TOP of "
                  "the task timeout (a cold B200 took 170-300 s); 0 = the task timeout counts "
                  "from the call (default: 300, KBOX_MCP_PLACEMENT_S)"))),
    Field("async_placement_s", ("KBOX_MCP_ASYNC_PLACEMENT_S",), _async_placement,
          DEFAULT_ASYNC_PLACEMENT_S,
          "wait for a Modal GPU container to start, for a submit_cubin_batch job (s)",
          ("--async-placement-s",), _QOS, dict(
              type=float, metavar="SECS", help=(
                  "Seconds a submit_cubin_batch job may wait for Modal to place it on a GPU, "
                  "on top of its task timeout. It holds no request open, and while a fresh read "
                  "shows no container of its GPU type up, it waits in a pool as large as "
                  "--gpu-concurrency instead of a GPU slot; any other read counts it on a slot. "
                  "A job a fresh read shows on no container at the end is stopped. A call's "
                  "own placement_wait_s (up to 1800) replaces it for that job. "
                  "Blocking calls keep --placement-s "
                  "(default: 300, KBOX_MCP_ASYNC_PLACEMENT_S)"))),
    Field("gpu_backend", ("KBOX_MCP_GPU_BACKEND",), _choice("local", "modal"), "local",
          "where cubins execute", ("--gpu-backend",), "backends", dict(
              choices=["local", "modal"], help=(
                  "Where cubins execute: local C daemon or Modal GPU (default: local; "
                  "KBOX_MCP_GPU_BACKEND)"))),
    Field("modal_gpu", ("KBOX_MCP_MODAL_GPU", "KBOX_VALIDATE_GPU", "KBOX_MODAL_GPU"), _name,
          "H100", "Modal GPU type", ("--modal-gpu",), "backends", dict(
              metavar="TYPE", help=(
                  "Modal GPU type when gpu-backend=modal (default: H100, overridable via "
                  "KBOX_MCP_MODAL_GPU/KBOX_VALIDATE_GPU/KBOX_MODAL_GPU)"))),
    Field("allowed_paths", doc="directories server-side file reads are confined to",
          flags=("--allowed-paths",), group="security", cli=dict(
              nargs="*", metavar="DIR", help=(
                  "Restrict server-side file reads (iterate) to these directories. If "
                  "unset, all paths allowed (local dev only)."))),
    Field("task_store", doc="server state directory (staging/, artifacts/)",
          flags=("--task-store",), group="stores", cli=dict(metavar="DIR", help=(
              "Server state directory: <DIR>/staging holds staged blobs and "
              "<DIR>/artifacts the artifact store (the Modal kbox-task-store volume "
              "layout)"))),
    Field("artifact_store", doc="artifact store directory", flags=("--artifact-store",),
          group="stores", cli=dict(metavar="DIR", help=(
              "Directory for MCP-owned debug artifacts. If omitted and --task-store is "
              "set, defaults to <task-store>/artifacts."))),
    Field("local_state_dir", ("KBOX_MCP_LOCAL_STATE_DIR",), _text, None,
          "base directory of Mode C state", ("--local-state-dir",), "stores", dict(
              metavar="DIR", help=(
                  "Base directory for local Mode C state. In --mode-c this defaults to "
                  "~/.cache/kernelbox/mcp and seeds the state, artifact, and persistence "
                  "stores unless those paths are overridden."))),
    Field("persistence_store", ("KBOX_MCP_PERSISTENCE_STORE",), _text, None,
          "SQLite file for coordinator state", ("--persistence-store",), "stores", dict(
              metavar="SQLITE", help=(
                  "SQLite file used to persist local MCP coordinator state (rate "
                  "limits). In --mode-c this defaults under --local-state-dir."))),
    Field("log_level", ("KBOX_MCP_LOG_LEVEL",), _text, "INFO", "log level",
          ("--log-level",), "observability",
          dict(choices=["DEBUG", "INFO", "WARNING", "ERROR"])),
    Field("log_json", ("KBOX_MCP_LOG_JSON",), _not_off, False, "JSON log lines",
          ("--log-json",), "observability", dict(
              action="store_true", help="Emit logs as JSON (for structured log ingestion)")),
    Field("stateless_json", default=False, doc="Modal-style stateless JSON-RPC over HTTP",
          flags=("--stateless-json",), group="observability", cli=dict(
              action="store_true", help=(
                  "For streamable-http, mirror the Modal-hosted MCP transport: "
                  "stateless_http=True, json_response=True, and reject long-lived "
                  "stream GETs."))),
    Field("subclient_max", ("KBOX_MCP_SUBCLIENT_MAX",), _strict(int, lo=1, hi=4096), 64,
          "live sub-clients per token, a table that only feeds a log line: at the cap a new id "
          "takes the place of the one seen least recently, and is never refused or folded"),
    Field("max_request_mib", ("KBOX_MCP_MAX_REQUEST_MIB",), _strict(float), 64.0,
          "streamable-HTTP POST body cap (MiB)"),
    Field("viewer_base_url", ("KBOX_MCP_VIEWER_BASE_URL",), _text, "",
          "KernelScope viewer base URL for deep links (empty = no link)"),
    Field("trusted_posture_agents", ("KBOX_TRUSTED_POSTURE_AGENTS",), _words, frozenset(),
          "agent ids allowed posture='trusted'"),
    Field("studio_agents", ("KBOX_MCP_STUDIO_AGENTS",), _words, frozenset(),
          "agent ids of a studio's own token (one KernelScope serve for many users): capped "
          "at KBOX_MCP_STUDIO_GPU_CAP at any tier"),
    Field("studio_gpu_cap", ("KBOX_MCP_STUDIO_GPU_CAP",), _strict(int, lo=1), 8,
          "active+queued GPU requests per studio agent, all its users together"),
    # A person token is shared by every person, so each gets a share of its caps.
    Field("person_gpu_cap", ("KBOX_MCP_PERSON_GPU_CAP",), _strict(int, lo=1), 3,
          "GPU jobs running or waiting per person (a person-tier token's sub-client), inside the "
          "token's own caps; one more is refused, not queued. A personal install's KernelBox "
          "runs one GPU job at a time, so 3 is one running and two waiting"),
    # A person's own credential carries the date it lasts until (auth.py:_person_credential). The form without
    # one, which a front older than dated credentials makes and which never ends, is refused unless an operator
    # sets this for such a front (a self-host records it at install, studio/cloud/selfhost/installer.py:
    # undated_choice, and its supervisor hands it to KernelBox alone). Exactly "1" is on, so no value stops the
    # server. It goes the release after the dated form's.
    Field("person_undated_credentials", ("KBOX_MCP_PERSON_UNDATED_CREDENTIALS",), _one, False,
          "1 = take a person's own credential that has no date, as a front older than dated credentials makes "
          "it, and which never ends; any other value, or unset, refuses it with 401. Set it only while such a "
          "front runs against this KernelBox"),
    # The page link (mcp/page_link.py, docs/PAGE_LINK.md): a browser page calls this server directly.
    Field("page_origins", ("KBOX_PAGE_ORIGINS",), _page_origins, frozenset(),
          "comma-separated page origins (https://host, no path) that may link a browser key and "
          "call /page/v1/*; empty = no page routes"),
    Field("page_only", ("KBOX_PAGE_ONLY",), _serve_mode_flag, False,
          "1 = serve only the page routes: no /mcp and no bearer tokens (needs KBOX_PAGE_ORIGINS)"),
    Field("page_pool_admin", ("KBOX_PAGE_POOL_ADMIN",), _serve_mode_flag, False,
          "1 = allow /page/v1/gpu on a mixed-owner server (serving both /mcp and /page/v1/*) "
          "to change shared pool windows, daily limits, or force-stop pools; implied by KBOX_PAGE_ONLY=1"),
    Field("gpu_usd_per_day", ("KBOX_GPU_USD_PER_DAY",), _strict(float, lo=0.0), None,
          "daily GPU spend cap in USD at the catalog's prices, reset at 00:00 UTC; a GPU call "
          "that may pass it is refused with code budget (unset = no cap)"),
    Field("gpu_usd_per_agent_day", ("KBOX_GPU_USD_PER_AGENT_DAY",), _strict(float, lo=0.0), None,
          "each token's share in USD of the daily GPU spend cap, all its sub-clients together "
          "(admin tokens have none), reset at 00:00 UTC; a GPU call that may pass it is refused "
          "with code budget (needs KBOX_GPU_USD_PER_DAY; unset = no share, 0 = only admin tokens "
          "run GPU calls)"),
    Field("gpu_usd_ceiling", ("KBOX_GPU_USD_CEILING",), _strict(float, lo=0.0), None,
          "the highest daily GPU spend cap in USD a page may set through /page/v1/gpu (its limit "
          "action); KBOX_GPU_USD_PER_DAY is the cap at the start and must not be above it (unset "
          "= KBOX_GPU_USD_PER_DAY, so a page may lower the cap but never raise it)"),
    Field("bundle_sha256", ("KBOX_BUNDLE_SHA256",), _sha256_hex, None,
          "the sha256 of the KernelBox bundle this deployment came from, which /page/v1/status "
          "reports (unset = none)"),
    Field("profiling_unavailable", ("KBOX_PROFILING_UNAVAILABLE",), _text, "",
          "a deployment without GPU perf counters (no NCU): the reason, in words. "
          "profile_cubin[_batch] refuse with it before any GPU starts, and "
          "server_status reports capabilities.profile_unavailable (empty = profiling on)"),
    Field("harness", ("KBOX_MCP_HARNESS",), _choice("on", "admin", "off"), "on",
          "who may call run_harness: on (every tier, the default), admin, or off. "
          "The operator's lockdown (sec-defines' P1, 2026-10-07); baked into the "
          "Modal MCP image; a refused caller sees capabilities.run_harness false"),
    Field("package", ("KBOX_PACKAGE",), _package, "",
          "the release package this deployment is: fast (no run_harness, no ncu, five arches) or "
          "full; empty = unset. Set at deploy time and baked into the Modal MCP image; "
          "run_harness refuses in fast and server_status says so"),
    Field("default_class", ("KBOX_MCP_DEFAULT_CLASS",), _default_class, "human",
          "actor class of a token that names none"),
    Field("human_rate_limit_exempt", ("KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT",), _bool, False,
          "human-class callers skip the rate limiters"),
    Field("queue_visibility", ("KBOX_MCP_QUEUE_VISIBILITY",), _queue_visibility, "all",
          "what gpu_queue shows of other callers' work"),
    Field("cpu_precompile_cpu", ("KBOX_MCP_CPU_PRECOMPILE_CPU",),
          _strict(float, lo=0.125, hi=4.0), 0.5, "CPU per precompile worker"),
    Field("cpu_precompile_memory_mb", ("KBOX_MCP_CPU_PRECOMPILE_MEMORY_MB",),
          _strict(int, lo=256, hi=8192), 1024, "memory per precompile worker (MiB)"),
    Field("batch_per_agent_cap", ("KBOX_MCP_BATCH_PER_AGENT_CAP",), _strict(int), 8,
          "unfinished submit_cubin_batch jobs per agent"),
    Field("batch_result_ttl_s", ("KBOX_MCP_BATCH_RESULT_TTL_S",), _strict(float), 600.0,
          "how long a finished batch result is kept (s)"),
    Field("batch_max_jobs", ("KBOX_MCP_BATCH_MAX_JOBS",), _strict(int), 64,
          "batch jobs kept in total"),
    Field("batch_result_max_bytes", ("KBOX_MCP_BATCH_RESULT_MAX_BYTES",), _strict(int, lo=0), 0,
          "bytes of finished batch results kept in total; past it a result a caller has collected "
          "goes first, then one larger than the whole budget, then the oldest, and a caller whose "
          "uncollected results hold more than a quarter of it loses its own first, and from a quarter "
          "on is refused new batch submissions until it collects one (0 = no budget)"),
    Field("batch_call_graph", ("KBOX_MCP_BATCH_CALL_GRAPH",), _not_off, False,
          "read the Modal call graph for batch placement"),
    Field("sync_pending_s", ("KBOX_MCP_SYNC_PENDING_S",), _strict(float, lo=0.0, hi=24 * 3600),
          45.0, "a blocking GPU call (run_cubin[_batch], run_harness, profile_cubin[_batch]) "
                "still running after this many seconds answers pending and runs on as a "
                "batch job (a call's wait_s sets its own); 0 = off: every call waits to "
                "its end"),
    Field("ncu_max_total_buffer_bytes", ("KBOX_NCU_MAX_TOTAL_BUFFER_BYTES",),
          _positive_bytes, 8 << 30, "profile_cubin buffer bytes per item"),
    Field("ncu_report_dir", ("KBOX_NCU_REPORT_DIR",), _text,
          "/var/kbox-task-store/ncu_reports", "where volume-staged .ncu-rep files land"),
    Field("one_off_file_root", ("KBOX_ONE_OFF_FILE_ROOT",), _text, None,
          "the worker's file root (unset: /var/kbox-task-store); the server reads staged .ncu-rep files from its ncu_reports/"),
    Field("ncu_report_wait_s", ("KBOX_NCU_REPORT_WAIT_S",), _report_wait, 20.0,
          "how long to wait for a volume-staged report's commit (s)"),
    Field("ncu_report_ttl_s", ("KBOX_NCU_REPORT_TTL_S",), _strict(float), 3600.0,
          "age at which an unclaimed staged report is swept (s)"),
    Field("staging_max_bytes", ("KBOX_STAGING_MAX_BYTES",), _strict(int), 2 << 30,
          "staged-blob bytes in all; past it the store's least recently used go first, "
          "whichever client's"),
    Field("staging_owner_max_bytes", ("KBOX_STAGING_OWNER_MAX_BYTES",), _strict(int, lo=1), 1 << 30,
          "staged artifact bytes one client keeps; past it its least recently used artifacts go "
          "first, each whole"),
    Field("staging_ttl_s", ("KBOX_STAGING_TTL_S",), _strict(float), 7 * 86400.0,
          "staged-blob age cap (s)"),
    Field("staging_artifact_ttl_s", ("KBOX_STAGING_ARTIFACT_TTL_S",), _strict(float), 72 * 3600.0,
          "a staged artifact's age cap: seconds after its last use, a run that binds it "
          "included (s)"),
    Field("returns_ttl_s", ("KBOX_RETURNS_TTL_S",), _strict(float), 300.0,
          "age at which a returns/ blob is swept (s)"),
    Field("fetch_return_wait_s", ("KBOX_FETCH_RETURN_WAIT_S",), _strict(float), 20.0,
          "fetch_blob's default wait for an uncommitted returns/ blob (s)"),
    # Read when kernelbox._gpu_client and result_spill import (_or_default).
    Field("harness_result_max_bytes", ("KBOX_HARNESS_RESULT_MAX_BYTES",),
          _or_default(_strict(int, lo=1, hi=64 << 20), 16 << 20), 16 << 20,
          "router cap on one run_harness result (bytes; at most the 64 MiB of any GPU result)"),
    Field("harness_results_max_bytes", ("KBOX_HARNESS_RESULTS_MAX_BYTES",),
          _or_default(_strict(int, lo=1, hi=128 << 20), 32 << 20), 32 << 20,
          "router cap on all results of one run_harness dispatch (bytes; at most 128 MiB)"),
    Field("harness_spill_readers", ("KBOX_HARNESS_SPILL_READERS",),
          _or_default(_strict(int, lo=1, hi=64), 4), 4,
          "run_harness spill readers at once in the router; when all are busy a "
          "spilled result fails at once with 'router busy, retry'"),
    Field("result_spill_wait_s", ("KBOX_RESULT_SPILL_WAIT_S",),
          _or_default(_strict(float, lo=1.0, hi=3600.0), 30.0), 30.0,
          "how long the router waits for a spilled GPU result the container has not "
          "committed yet (s, 1 to 3600: the commit can land after the result); for "
          "run_harness it bounds the whole read. A result small enough to come back "
          "inline is never held to it"),
    Field("harness_ext_cache", ("KBOX_HARNESS_EXT_CACHE",), _choice("off", "on"), "off",
          "the run_harness build cache for torch extensions (load_inline / load): on = a "
          "build of the same inputs is stored per workspace (the caller's token, or its "
          "sub-client) in <task store>/ext_cache and loaded instead of rebuilt; off (the "
          "default) = every run builds, exactly as before. Needs a task store"),
    Field("harness_ext_cache_max_bytes", ("KBOX_HARNESS_EXT_CACHE_MAX_BYTES",),
          _strict(int, lo=1 << 20), 512 << 20,
          "build cache: bytes one token may keep, its sub-clients together (and so one "
          "workspace); past it the least recently used entries, then workspaces, go"),
    Field("harness_ext_cache_total_bytes", ("KBOX_HARNESS_EXT_CACHE_TOTAL_BYTES",),
          _strict(int, lo=1 << 20), 4 << 30,
          "build cache: bytes the whole store may keep, every tenant together; past it "
          "the least recently used tokens' caches go"),
    Field("harness_ext_cache_entry_max_bytes", ("KBOX_HARNESS_EXT_CACHE_ENTRY_MAX_BYTES",),
          _strict(int, lo=1 << 10, hi=1 << 30), 64 << 20,
          "build cache: the largest .so it stores"),
    Field("harness_ext_cache_ship_bytes", ("KBOX_HARNESS_EXT_CACHE_SHIP_BYTES",),
          _strict(int, lo=0, hi=1 << 30), 64 << 20,
          "build cache: bytes of a workspace's most recently used entries copied into one "
          "run (at most 16 entries); an entry left out is rebuilt"),
    Field("harness_ext_cache_ttl_s", ("KBOX_HARNESS_EXT_CACHE_TTL_S",),
          _strict(float, lo=60.0), 7 * 86400.0,
          "build cache: an entry unused this long is deleted (s)"),
    Field("power_samples", ("KBOX_POWER_SAMPLES",), _not_off, True,
          "sample the GPU's power during every timed run_cubin item (its "
          "benchmark.power, kernelbox.power_sampler); 0 = an item that does not "
          "say gets benchmark.power false (an item's own true still samples)"),
    Field("phased_dev_caps", ("KBOX_PHASED_DEV_CAPS",), _bool, False,
          "lift benchmark.phased's bounds for a dev deploy's measurements (idle_ms to 10 s, "
          "measure_ms to 60 s, all phases to 90 s) and take benchmark.phased_dev; set on the "
          "router and the GPU app alike; kernelbox.deploy refuses it for --env main"),
    # An owner's cap on a Power run's length on a box whose one GPU many people share
    # (kernelbox._run_bench_spec.phased_spec, which reads it at call time, and
    # _session_phased.benchmark_phased, which then takes no idle baseline). 50 is
    # kerneltools.phased.MAX_PHASE_FLOOR_MS, and 10000 is the highest max of any key without the
    # dev lift. The design is docs/design/PHASED_TIMING.md section 5.1, which the help text does not
    # name, because an agent reads that text without a checkout.
    Field("phased_max_phase_ms", ("KBOX_PHASED_MAX_PHASE_MS",), _strict(int, lo=50, hi=10_000), None,
          "cap each phase of a benchmark.phased item at this many ms, 50 to 10000, which makes "
          "Power a quick estimate of the measured phase alone: pre_ms and post_ms are 0 (no settle "
          "wait, no cool-down), the other keys' max and default drop to the cap, over "
          "phased_dev_caps' lift too, no idle baseline is taken, and the warm-ups stop after the "
          "cap's time. The capability exports the lower numbers and the cap as "
          "limits.max_phase_ms, so KernelScope runs a phased Compare in 2 rounds. Unset, the bounds "
          "and defaults are the schema's own. A self-host page-only GPU studio sets 200 unless its "
          "operator sets a value"),
    Field("persist_threads", ("KBOX_MCP_PERSIST_THREADS",), _strict(int), 4,
          "write-through persistence threads (at least 2)"),
    Field("persist_pending_max", ("KBOX_MCP_PERSIST_PENDING_MAX",), _strict(int), 256,
          "queued write-through writes before new ones are dropped (at least 8)"),
    Field("gpu_lease", ("KBOX_GPU_LEASE",), _text, None,
          "co-tenant lease path (<path>.want / <path>.busy)"),
    Field("gpu_lease_drain_max_s", ("KBOX_GPU_LEASE_DRAIN_MAX_S",), _lease_drain, 10.0,
          "how long a run waits for the co-tenant to drain, or for its turn from the broker (s)"),
    Field("gpu_broker", ("KBOX_GPU_BROKER",), _text, None,
          "cuda-queue broker socket this server takes turns on its local GPU from, instead of KBOX_GPU_LEASE"),
    Field("gpu_broker_sdk", ("KBOX_GPU_BROKER_SDK",), _text, None,
          "cuda-queue checkout whose gpuqueue client holds the broker lease (with KBOX_GPU_BROKER)"),
    Field("gpu_lease_progress_s", ("KBOX_GPU_LEASE_PROGRESS_S",), _strict(float, lo=0.001, hi=300), 300.0,
          "maximum time a local co-tenant lease can run without a completed item or chunk (seconds, up to 300)"),
    Field("priority_sched", ("KBOX_MCP_PRIORITY_SCHED",), _bool, False,
          "the priority (human-first) GPU scheduler"),
    Field("sched_slots", ("KBOX_MCP_SCHED_SLOTS",), _lenient(int, None, warn=True), None,
          "scheduler slots (default: the GPU concurrency; ceiling: the backend's execution "
          "ceiling)"),
    Field("llm_min_share", ("KBOX_MCP_LLM_MIN_SHARE",), _lenient(float, 0.0, warn=True), 0.0,
          "guaranteed llm share of the slots"),
    Field("llm_min_slots", ("KBOX_MCP_LLM_MIN_SLOTS",), _lenient(int, 0, warn=True), 0,
          "guaranteed llm slots"),
    Field("human_headroom", ("KBOX_MCP_HUMAN_HEADROOM",), _lenient(int, 1, warn=True), 1,
          "slots held back for humans"),
    Field("sched_window_s", ("KBOX_MCP_SCHED_WINDOW_S",), _lenient(float, 30.0, warn=True),
          30.0, "fair-share window (s)"),
    Field("sched_reserve_idle", ("KBOX_MCP_SCHED_RESERVE_IDLE",), _bool, False,
          "keep the human headroom even when no human waits"),
    Field("bg_chunk_items", ("KBOX_MCP_SCHED_BG_CHUNK_ITEMS",), _lenient(int, 1, lo=0, hi=64),
          1, "items in one chunk of a background batch, which checks the slot "
             "between backend calls (0 = never yield)"),
    Field("bg_chunk_s", ("KBOX_MCP_SCHED_BG_CHUNK_S",), _lenient(float, 0.25, lo=0.0, hi=2.0),
          0.25, "target seconds of one background backend call of a session batch: "
                "its cheap chunks merge into one call up to it (0 = one chunk per call)"),
    Field("bg_preempt_max", ("KBOX_MCP_SCHED_BG_PREEMPT_MAX",), _lenient(int, 3, lo=0, hi=20),
          3, "kills of one background chunk before it is protected"),
    Field("bg_protect_s", ("KBOX_MCP_SCHED_BG_PROTECT_S",), _lenient(float, 0.5, lo=0.0, hi=2.0),
          0.5, "protection window of a chunk past its kill budget (s)"),
    Field("bg_eval_timeout_max_s", ("KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S",), _bg_eval_cap, None,
          "ceiling on a background item's eval_timeout_s (unset or 0 = no cap)"),
    # An operator's two raised limits. Each default is the worker's own value, a value
    # under it is refused at start or changes nothing, and neither ever reaches a person-tier
    # caller, who keeps the worker's values (validate.eval_timeout_ceiling and
    # raised_output_bytes_cap). They are a self-host install's (docs/SELFHOST.md "Raising your
    # own limits"): neither is in MODAL_IMAGE_ENV, so a Modal deploy keeps the defaults whatever
    # its deploy shell holds.
    Field("eval_timeout_max_s", ("KBOX_MCP_EVAL_TIMEOUT_MAX_S",),
          _strict(float, lo=60.0, hi=120.0), 60.0,
          "most seconds a run_cubin item's eval_timeout_s may be for a caller above the person "
          "tier: 60 unless an operator raises it, at most 120. A person-tier caller keeps 60 and "
          "the two KBOX_MCP_PERSON_ limits below. The submission and task timeouts still bound "
          "the whole call, so a launch that needs all of a raised watchdog may need those raised "
          "too. server_status names a raised value as capabilities.eval_timeout_max_s"),
    Field("max_output_bytes", ("KBOX_MCP_MAX_OUTPUT_BYTES",),
          _strict(int, lo=1 << 20, hi=1 << 40), None,
          "most bytes the outputs of one run_cubin item may request in all for a caller above the "
          "person tier, when that is above the process's own cap (KBOX_ONE_OFF_MAX_OUTPUT_BYTES, "
          "8 GiB). Unset, or for a person-tier caller, the process's cap holds. The item carries "
          "the raised cap to the worker, which checks the resolved sizes against it. "
          "server_status names a raised value as capabilities.max_output_bytes"),
    # A personal install runs one GPU job at a time for its owner and every person, so one person's
    # long launch or profile makes everyone wait. Only a person-tier caller is held to these.
    # At least 1 s, so the worker's own 0.75 s default for an item that names none stays under it.
    Field("person_eval_timeout_max_s", ("KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S",),
          _strict(float, lo=1.0, hi=60.0), 10.0,
          "most seconds one worker wait of a person-tier caller's launch may take: a longer "
          "eval_timeout_s, or a higher worker default (KBOX_KERNEL_TIMEOUT_S), is clamped down to it "
          "and each result's person_limit says so. An item with a benchmark waits for a whole chained "
          "sample under one watchdog, which the worker cannot set apart from the item's standalone "
          "first launch, warmups or one-launch samples, so that whole item's limit is "
          "KBOX_MCP_PERSON_GPU_CALL_MAX_S instead: a hung launch in it holds the GPU up to that "
          "ceiling. The worker never "
          "lets a sanitizer item's watchdog below 30 s or a coredump item's below 15 s, so a "
          "person's is held to that floor"),
    Field("person_gpu_call_max_s", ("KBOX_MCP_PERSON_GPU_CALL_MAX_S",),
          _strict(float, lo=1.0, hi=600.0), 60.0,
          "most seconds one GPU call of a person-tier caller (a run, a batch or a profile, single "
          "or batch) may hold the GPU slot on the local backend: its dispatch deadline, at which "
          "the worker is killed, counting killed attempts of a yielding batch but not time in the "
          "queue or a profile's wait for the profiler, and a profile's timeout_s, the 180 s "
          "default of a section set included. A kernel_source compile counts too: its include "
          "jail's child is killed at the ceiling, and with the jail off a person's kernel_source "
          "is refused. A person's disassemble_kernel compile, which holds no GPU, is held to the "
          "same number. Not applied on Modal, where a call's one deadline also covers import, "
          "queue and placement"),
    Field("sched_short_items", ("KBOX_MCP_SCHED_SHORT_ITEMS",), _lenient(int, 8, lo=0, hi=64),
          8, "background runs declared whole_step with at most this many items "
             "take the short lane (0 = off)"),
    Field("sched_short_starve_s", ("KBOX_MCP_SCHED_SHORT_STARVE_S",),
          _lenient(float, 5.0, lo=0.0, hi=600.0), 5.0,
          "longest wait of bulk background work behind the short lane (s)"),
    Field("task_store_dir", ("KBOX_MCP_TASK_STORE_DIR",), _raw, None,
          "Modal: the task-store volume mount (default: the volume's mount "
          "path; empty = no task store)"),
    Field("allow_stream_get", ("KBOX_MCP_ALLOW_STREAM_GET",), _bool, False,
          "Modal: let long-lived streamable-http GETs through"),
    Field("scaledown_s", ("KBOX_MCP_SCALEDOWN_S",), _strict(int, lo=1, hi=3600), 60,
          "Modal: mcp_server scaledown window (s)"),
    Field("modal_timeout_s", ("KBOX_MCP_TIMEOUT_S",), _strict(int, lo=1, hi=3600), 300,
          "Modal: per-request timeout (s)"),
    # The GPU classes' own Modal timeout. kernelbox.modal_sandbox reads the
    # same variable (DEFAULT_GPU_TIMEOUT, same default and bounds) when it
    # deploys them; the server reads it to stay under it.
    Field("modal_gpu_timeout_s", ("KBOX_MODAL_GPU_TIMEOUT",),
          _strict(int, lo=1, hi=24 * 3600), DEFAULT_MODAL_GPU_TIMEOUT_S,
          "Modal: the GPU Function timeout (s); a GPU call cannot outlive it"),
    Field("min_containers", ("KBOX_MCP_MIN_CONTAINERS",), _strict(int, lo=0, hi=1), 1,
          "Modal: always-on router containers (0 = scale to zero)"),
    Field("nonpreemptible", ("KBOX_MCP_NONPREEMPTIBLE",), _one, False,
          "Modal: run the router on non-preemptible capacity (3x its CPU and memory price). A preempted "
          "router restarts empty: blocking calls in flight and every batch id are lost (production, "
          "2026-10-03); 1 = non-preemptible"),
    # Read at a deploy only (kernelbox.mcp.modal.router_label, through env_value), which refuses a value that
    # is not 10 lowercase hex digits; Settings never reads it (DEPLOY_ONLY), so a router's start never does.
    Field("router_label_suffix", ("KBOX_ROUTER_LABEL_SUFFIX",), _name, None,
          "Modal, at deploy only: the router's address ends in kernelbox-mcp-server-<suffix> (10 lowercase "
          "hex digits, drawn once by studio/cloud/bootstrap.py); unset, Modal's own label"),
    Field("compileiq", ("KBOX_MCP_COMPILEIQ",), _one, False,
          "Modal: build the coordinator with the optional CompileIQ engine "
          "(exactly '1' is on)"),
    # The global level of the scheduling presets (rsi_core.sched_presets): a call's own sched beats it,
    # and it beats the built-in nvidia_mimicry. Checked at start-up, so a bad value never reaches a call.
    Field("sched_default", (SCHED_DEFAULT_ENV,), _sched_default, None,
          "the sass_* tools' scheduling preset when a call names none (sass_reschedule, "
          "sass_resize): nvidia_mimicry (unset), conservative, conservative_edits or exact; old "
          "names work. A "
          "lowering (hardware, nvidia_mimicry+rows) is refused here: only one call's sched may "
          "name it", ("--sched-default",), "sass editing", dict(
              type=_sched_default_flag, metavar="PRESET", help=(
                  "Scheduling preset of the sass_* tools when a call names none: "
                  "nvidia_mimicry (the default), conservative, conservative_edits or exact; "
                  "the old names "
                  "still work. A lowering is refused (KG_SCHED_DEFAULT)"))),
)

FIELDS_BY_NAME = MappingProxyType({f.name: f for f in FIELDS})

#: Fields a deploy alone reads, through env_value: Settings keeps their defaults and never reads them, so
#: a container, whose environment holds its Secrets' keys, never takes one from there.
DEPLOY_ONLY = frozenset({"router_label_suffix"})

#: The Modal entry point's defaults where they differ from the CLI's. Finished batch results keep
#: at most 512 MiB, a quarter of the 2048 MiB of memory the router asks Modal for (4096 MiB with
#: CompileIQ, mcp/modal.py _ROUTER_MEMORY_MIB), which is a request and not a limit.
MODAL_DEFAULTS = MappingProxyType({"rpm": 60, "burst": 10, "gpu_backend": "modal",
                                   "gpu_concurrency": DEFAULT_GPU_CONCURRENCY["modal"],
                                   "batch_result_max_bytes": 512 << 20})

#: Deploy-shell variables the Modal image bakes in (web containers do not
#: inherit the deploy shell's env). Never auth tokens: the Secret is their only source.
MODAL_IMAGE_ENV = (
    "KBOX_MCP_GPU_BACKEND", "KBOX_MCP_RPM", "KBOX_MCP_BURST", "KBOX_MCP_GPU_CONCURRENCY",
    "KBOX_MCP_MAX_QUEUE", "KBOX_MCP_GPU_PER_AGENT_CAP", "KBOX_MCP_SUBCLIENT_MAX",
    "KBOX_MCP_PERSON_GPU_CAP",
    "KBOX_MCP_STORAGE_RPM", "KBOX_MCP_STORAGE_BURST",
    "KBOX_MCP_PRIORITY_SCHED", "KBOX_MCP_SCHED_SLOTS", "KBOX_MCP_LLM_MIN_SHARE",
    "KBOX_MCP_LLM_MIN_SLOTS", "KBOX_MCP_HUMAN_HEADROOM", "KBOX_MCP_SCHED_RESERVE_IDLE",
    "KBOX_MCP_SCHED_WINDOW_S", "KBOX_MCP_DEFAULT_CLASS", "KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT",
    "KBOX_MCP_TIMEOUT", "KBOX_MCP_GPU_TASK_TIMEOUT_S",
    "KBOX_MCP_GPU_EVAL_TIMEOUT_S", "KBOX_MCP_PLACEMENT_S", "KBOX_MCP_ASYNC_PLACEMENT_S",
    "KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S", "KBOX_MCP_PERSON_GPU_CALL_MAX_S",
    "KBOX_MCP_LOG_LEVEL", "KBOX_MCP_LOG_JSON",
    "KBOX_MODAL_GPU_STALL_RETRY_S", "KBOX_MODAL_GPU_STALL_RETRIES",
    # the GPU classes' Function timeout, so the router's caps match the
    # deployed classes (Settings.gpu_function_timeout_s)
    "KBOX_MODAL_GPU_TIMEOUT",
    "KBOX_MCP_ALLOW_STREAM_GET", "KBOX_MCP_OPEN_GPU_TYPES",
    "KBOX_TRUSTED_POSTURE_AGENTS", "KBOX_MCP_STUDIO_AGENTS", "KBOX_MCP_STUDIO_GPU_CAP",
    # The page link and the spend cap. KBOX_PAGE_ONLY also decides the router's Secrets at import,
    # so the container must read the deploy's value.
    "KBOX_PAGE_ORIGINS", "KBOX_PAGE_ONLY", "KBOX_PAGE_POOL_ADMIN",
    "KBOX_GPU_USD_PER_DAY", "KBOX_GPU_USD_CEILING", "KBOX_GPU_USD_PER_AGENT_DAY",
    "KBOX_BUNDLE_SHA256",
    # the Modal default of kept batch results (MODAL_DEFAULTS), which a deploy may set
    "KBOX_MCP_BATCH_RESULT_MAX_BYTES",
    # A router that scales to zero makes its first request's lookups while it starts (mcp/modal.py).
    "KBOX_MCP_MIN_CONTAINERS",
    # Read at import by the deploy shell and again in the container: baking it
    # keeps the two images and reservations the same.
    "KBOX_MCP_COMPILEIQ",
    "KBOX_PROFILING_UNAVAILABLE", "KBOX_PACKAGE", "KBOX_MCP_HARNESS",
    "KBOX_HARNESS_RESULT_MAX_BYTES", "KBOX_HARNESS_RESULTS_MAX_BYTES",
    "KBOX_HARNESS_SPILL_READERS", "KBOX_RESULT_SPILL_WAIT_S",
    "KBOX_MCP_SYNC_PENDING_S",
    # phased timing's dev lift and the owner's cap on each phase: the router reads them for its
    # capability and its validation
    "KBOX_PHASED_DEV_CAPS", "KBOX_PHASED_MAX_PHASE_MS",
    # The deployed GPU window: gpu_warm status reports it and gpu_warm reset puts a pool back on it,
    # so the router reads the deploy's value, not modal_sandbox's 5 s default.
    "KBOX_TRUSTED_GPU_IDLE_S",
    "KBOX_HARNESS_EXT_CACHE", "KBOX_HARNESS_EXT_CACHE_MAX_BYTES",
    "KBOX_HARNESS_EXT_CACHE_TOTAL_BYTES",
    "KBOX_HARNESS_EXT_CACHE_ENTRY_MAX_BYTES", "KBOX_HARNESS_EXT_CACHE_SHIP_BYTES",
    "KBOX_HARNESS_EXT_CACHE_TTL_S",
    # An item's output total: the router refuses a run over it at submit with the value the GPU
    # containers enforce (_modal_prebuilt.GPU_ENV_KNOBS), so no container starts for it.
    "KBOX_ONE_OFF_MAX_OUTPUT_BYTES",
    # How many GPUs of one type run at once: the GPU classes' max_containers, and the router's
    # queue's per-type limit (gpu_queue, per_type), so the router reads the deploy's value.
    "KBOX_MODAL_GPU_MAX_CONTAINERS",
    # The time split's off switch: the router's envelopes and Modal results carry no split at 0,
    # as the GPU containers' items do (_modal_prebuilt.GPU_ENV_KNOBS, kernelbox._kernel_time).
    "KBOX_TIME_SPLIT",
    # What Modal bills the router on, which the cost log's router line names (mcp/usage_log.py):
    # unbaked, every line of the live router said not non-preemptible and no region on 2026-12-06,
    # and the report billed the router 3.45 times too little.
    "KBOX_MCP_NONPREEMPTIBLE", "KBOX_MCP_REGION",
)


def _read(field: Field, env) -> tuple[bool, object]:
    """(set by the environment?, value)."""
    for name in field.env:
        raw = env.get(name)
        if raw is None or (field.parse is _text and raw == "") \
                or (field.parse is _name and not raw.strip()):
            continue
        return True, field.parse(raw, name)
    return False, field.default


def _build(env, defaults) -> "Settings":
    values, env_set = {}, set()
    for f in FIELDS:
        was_set, value = (False, f.default) if f.name in DEPLOY_ONLY else _read(f, env)
        if was_set:
            env_set.add(f.name)
        elif f.name in defaults:
            value = defaults[f.name]
        values[f.name] = value
    values["persist_threads"] = max(2, values["persist_threads"])
    values["persist_pending_max"] = max(8, values["persist_pending_max"])
    return Settings(**values, env_set=frozenset(env_set))


def _from_env(cls, env=None, *, defaults=None) -> "Settings":
    """Read every field once; ``defaults`` overrides the table's (the Modal entry point's)."""
    return _build(os.environ if env is None else env, defaults or {})


def _replace(self, **changes) -> "Settings":
    return dataclasses.replace(self, **changes)


def _fields(cls) -> tuple[Field, ...]:
    return FIELDS


def _max_request_body_bytes(self) -> int:
    return int(self.max_request_mib * 1024 * 1024)


def _modal_call_timeout_s(self) -> int:
    """The Modal backend's per-call backstop: never before the queue's own cut
    (cold calls died at ~119 s under a 300 s task), plus the placement wait."""
    return math.ceil(max(self.timeout, self.gpu_task_timeout) + self.placement_s)


def _modal_client_timeout_s(self) -> int:
    """The Modal client's own cut of one call's wait (backends.configure): past the longest
    the router waits on either route, a submit_cubin_batch job's placement_wait_s of up to
    ASYNC_PLACEMENT_MAX_S included, so the router's deadline, with its words, comes first."""
    return math.ceil(max(self.timeout, self.gpu_task_timeout)
                     + max(self.placement_s, self.async_placement_s, ASYNC_PLACEMENT_MAX_S))


def _gpu_function_timeout_s(self) -> int | None:
    """The GPU Function's own timeout on the Modal backend, else None: no
    GPU call, whatever the queue's budget, runs longer on Modal."""
    return self.modal_gpu_timeout_s if self.gpu_backend == "modal" else None


def _check_gpu_function_timeout(self) -> None:
    """Refuse a Modal configuration whose task deadline outlives the GPU
    Function: the Function would stop the call first, at a time no
    knob of the server names. Refusing at deploy beats deriving one value
    from the other: both stay explicit, and a mismatch cannot ship. The
    placement wait is not counted, because Modal's Function timeout counts
    execution only (ops/mcp/MODAL_DEPLOY.md, KBOX_MCP_PLACEMENT_S)."""
    cap = self.gpu_function_timeout_s
    run_s = math.ceil(max(self.timeout, self.gpu_task_timeout))
    if cap is not None and run_s > cap:
        raise ValueError(
            f"the Modal GPU run deadline ({run_s} s, the "
            f"larger of KBOX_MCP_TIMEOUT={self.timeout:g} and "
            f"KBOX_MCP_GPU_TASK_TIMEOUT_S={self.gpu_task_timeout:g}) exceeds "
            f"the GPU Function timeout KBOX_MODAL_GPU_TIMEOUT={cap}: raise "
            "KBOX_MODAL_GPU_TIMEOUT or lower the task timeout")


def trusted_posture_refusal(s) -> "str | None":
    """Why the trusted posture's list and the studio list may not share an agent id, or None. A
    studio's token carries the work of every user of that studio, and the trusted posture runs its
    calls in warm GPU containers that also serve the owner's own agents, so trust stays with
    tokens one person holds. app.serve and the Modal router's deploy refuse to start with one, and
    the refusal names the one list to take it off, which MCP_AUTH.md put a studio's token on until
    2026-12-12."""
    shared = ", ".join(sorted(s.trusted_posture_agents & s.studio_agents))
    if not shared:
        return None
    return (f"{shared} {'are' if ',' in shared else 'is'} on both KBOX_TRUSTED_POSTURE_AGENTS and "
            "KBOX_MCP_STUDIO_AGENTS: a studio's token carries every user's work, and the trusted "
            "posture would run it in warm GPU containers shared with your own agents. Remove "
            f"{shared} from KBOX_TRUSTED_POSTURE_AGENTS.")


def _effective_gpu_concurrency(self):
    if self.gpu_concurrency is not None:
        return self.gpu_concurrency
    return DEFAULT_GPU_CONCURRENCY.get(self.gpu_backend, 1)


#: The server's settings: one frozen value per row of FIELDS, plus
#: ``env_set`` (the names of the fields the environment set, for presets that yield to it).
Settings = dataclasses.make_dataclass(
    "Settings",
    [(f.name, object, dataclasses.field(default=f.default, repr=f.name != "token"))
     for f in FIELDS]
    + [("env_set", frozenset, dataclasses.field(default=frozenset(), repr=False))],
    frozen=True,
    namespace={"from_env": classmethod(_from_env), "replace": _replace,
               "fields": classmethod(_fields),
               "max_request_body_bytes": property(_max_request_body_bytes),
               "modal_call_timeout_s": property(_modal_call_timeout_s),
               "modal_client_timeout_s": property(_modal_client_timeout_s),
               "gpu_function_timeout_s": property(_gpu_function_timeout_s),
               "check_gpu_function_timeout": _check_gpu_function_timeout,
               "effective_gpu_concurrency": property(_effective_gpu_concurrency),
               "__doc__": __doc__.split("\n\n")[0]},
)
Settings.__module__ = __name__


def env_value(name: str, env=None):
    """One field, read from the environment now, for code without a ServerState."""
    return _read(FIELDS_BY_NAME[name], os.environ if env is None else env)[1]


def cuda_device_env(env=None) -> dict[str, str]:
    """CUDA's own device variables, which no server knob sets: the GPUs this server's local
    workers see (gpu_broker.device_scope reserves those)."""
    env = os.environ if env is None else env
    return {k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER") if k in env}


def child_env(**overrides: str) -> dict[str, str]:
    """This process's environment, with ``overrides``, for a child process the server starts."""
    return dict(os.environ, **overrides)


def client_config_dir(env=None) -> str:
    """The client config dir (``rsi_core.mcp.config_dir``), read from ``env`` when one is given."""
    from rsi_core import mcp as rsi_mcp
    raw = ((os.environ if env is None else env).get(rsi_mcp.CONFIG_DIR_ENV) or "").strip()
    return os.path.expanduser(raw or rsi_mcp.DEFAULT_CONFIG_DIR)


#: The commit a Modal image was built from, baked by ``_modal_prebuilt`` (images have no .git).
CODE_COMMIT_ENV = "KBOX_CODE_COMMIT"
_HEX40 = re.compile(r"[0-9a-f]{40}")


def code_commit(env=None) -> "str | None":
    """``KBOX_CODE_COMMIT`` when it is a full 40-hex commit, else None (state.py then asks git)."""
    raw = ((os.environ if env is None else env).get(CODE_COMMIT_ENV) or "").strip()
    return raw if _HEX40.fullmatch(raw) else None


def modal_request_timeout_s(env=None) -> int:
    """The Modal router's per-request timeout (KBOX_MCP_TIMEOUT_S): at least its
    own longest wait plus 30 s for the reply, so Modal never cuts a blocking
    call the router still waits for."""
    base = env_value("modal_timeout_s", env)
    wait = math.ceil(max(env_value("timeout", env), env_value("gpu_task_timeout", env))
                     + env_value("placement_s", env))
    return min(max(base, wait + 30), 24 * 3600)


def modal_image_env(catalog_types=None, env=None) -> dict[str, str]:
    """The variables the Modal MCP image bakes in, from the deploy shell."""
    env = os.environ if env is None else env
    out = {"KBOX_MCP_MODAL_GPU": _read(FIELDS_BY_NAME["modal_gpu"], env)[1]}
    if catalog_types:
        # Standard-tier selection fails closed when unset: the deploy opens the catalog.
        out["KBOX_MCP_OPEN_GPU_TYPES"] = ",".join(catalog_types)
    for name in MODAL_IMAGE_ENV:
        if env.get(name) is not None:
            out[name] = env[name]
    package = _package(env.get("KBOX_PACKAGE") or "", "KBOX_PACKAGE")
    if package:
        out["KBOX_PACKAGE"] = package
    if package == "fast" and not (out.get("KBOX_PROFILING_UNAVAILABLE") or "").strip():
        # Here: scripts/docs.py loads this file by path, with no kernelbox package.
        from kernelbox.release_package import FAST_PROFILING_UNAVAILABLE
        out["KBOX_PROFILING_UNAVAILABLE"] = FAST_PROFILING_UNAVAILABLE
    return out
