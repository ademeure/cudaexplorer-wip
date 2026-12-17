"""KernelBox MCP client: the single CUDA execution boundary (docs/KBOX_BOUNDARY.md).

Every kernelscope path that executes CUDA/SASS/cubins goes through this client to
KernelBox's MCP server. There are no local executors behind it: unconfigured or
unreachable, execution ops fail closed with a structured, actionable error.

The transport is ``rsi_core.mcp`` (env vars + HTTPS; it never imports ``kernelbox``). This
module adds the probe, catalog and capability caches, the GPU priority hint, blob staging
and the batch verbs, and wraps no transport verb: a caller that needs one (``call``,
``resolve_boundary``, the in-flight journal's ``journal_label`` and ``cancel_unfinished``, ...)
calls it on ``rsi_core.mcp``. This module reads those names there when it runs, so a test patches
the transport there, and fakes the wire itself through ``rsi_core.mcp.dispatch``. Only
``KboxMcpError`` is re-exported, for callers to catch.

The code lives in four modules, and this one re-exports every name they define, so
``kbox_client.<name>`` and ``from .kbox_client import <name>`` work as before:

- kbox_answers.py: the probe, the GPU catalog, the capabilities and the tool list, cached per
  endpoint in this process and across processes on disk, and the refresh and prewarm behind them;
- kbox_policy.py: what a GPU call goes with (the priority hint, the placement wait, the session,
  keep-warm, whole-step and queue-credit options), a page worker's relayed tools, a private
  operation's mode and form and their refusals, the GPU catalog's reads and a refusal's words;
- kbox_blobs.py: blobs staged on KernelBox's volume and paged home, and the input transform's
  echo check;
- kbox_batch.py: :func:`call_throttled`, the wait for a place in the GPU line, :func:`run_cubin_batch`
  and its submit-and-poll path, the hand-over of a run, :func:`run_cubin`, :func:`run_harness` and
  :func:`profile_cubin`.

kbox_caps.py is not one of them: it holds the capability answer's rules and the fork-reset
containers the caches above live in, which mcp_exec.py uses too.

Three names that a ``global`` statement rebinds stay here with the functions that rebind them,
since moving them would change their text: ``_person_client_reader``
(:func:`_person_client_source`), ``_KEEP_WARM_S`` (:func:`set_keep_warm_s`) and ``_GPU_TALLY``
(:func:`gpu_tally_begin` and :func:`gpu_tally_take`). So do ``_log``, ``_FALSEY``, and what this
module registers when it is imported: the budget clock, the audience's words, the relay's send
check, the fork hook of the disk cache's lock descriptors and the staged memo's forget.

Tests patch names here. So each of the four modules reads a name a test patches, a name this
module keeps, and a name of a module that imports it, through its own ``_kc()``, which looks this
module up when the code runs, and a patch here reaches the code there. A new test that patches a
name here needs the same for each use of that name in those modules, or it should patch the
module that reads the name. The imports below that this module's own code does not use are
re-exported too, because callers and tests reach them through it.

Environment, beyond the transport's:
  KBOX_MCP_CACHE_DIR    the directory the deployment's answers (GPU catalog, capabilities,
                        tools) are cached in across processes (default
                        $XDG_CACHE_HOME/kernelbox-mcp); KBOX_MCP_CATALOG_CACHE=0 turns it
                        off, KBOX_MCP_CAPS_CACHE=0 only its capability/tool half
  KBOX_MCP_PRIORITY     "background" marks this process's GPU calls as background work
  KBOX_MCP_WHOLE_STEP   "0" stops one-dispatch captures (ktime, sass-trace) from declaring
                        that dispatch their whole step (``whole_step_scope``)"""
from __future__ import annotations

from . import operation_budget as budget_clock
from . import items as _items

import contextlib  # noqa: F401 - re-exported, as is every import here this module does not read
import contextvars  # noqa: F401
import fcntl  # noqa: F401
import functools  # noqa: F401
import hashlib  # noqa: F401
import json  # noqa: F401
import logging
import os
import random  # noqa: F401
import re  # noqa: F401
import stat  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401 - the four modules read it here (_kc().time), so a test's clock reaches them
from typing import Any, List, Optional, Tuple  # noqa: F401

from rsi_core import forksafe, io as _rio, mcp as _mcp, serve_mode as _serve_mode, wire as _wire  # noqa: F401
from rsi_core.mcp import KboxMcpError  # noqa: F401  (callers catch it here)
from . import kbox_caps  # noqa: F401
from .kbox_shapes import (LOCALITY_KEY, MODE_FACT_TTL_S, MODE_SEND_MARGIN_S, STORELESS_KEY,  # noqa: F401
    DISPATCH_DEADLINE_FALLBACK_S, TOO_MANY_RUNS,  # noqa: F401
    _AGENT_CAP_RE, _ASYNC_DEADLINE_KEY, _ASYNC_PLACEMENT_KEY, _DEADLINE_KEY, _ENVELOPE_TIMING_KEYS, _ENV_PAREN_RE,
    _LostSubmission, _NO_SUBMIT_RE, _NoSubmitTool, _OPERATOR_PAREN_RE, _OPERATOR_WORDS_RE,
    _PLACEMENT_KEY, _PLAIN_HINTS, _SIGNAL_HISTORY, _SIGNAL_KEYS, _SUBMISSION_KEY,
    _TASK_TIMEOUT_KEY, _caps_of, _is_dropped, _is_lost, _is_timeout, _placed_after_s, _positive,
    _server_version, _valid_catalog, mode_refusal, status_caps_error,
    storeless_refusal as _says_storeless)
from .kbox_shapes import LINE_RAN, LINE_WAITED, line_full_count, place_refusal  # noqa: F401
from .kbox_answers import (  # noqa: F401 - re-exported: kbox_client is the seam callers and tests use
    MALFORMED_CAPS_HINT, MALFORMED_CAPS_STAGE, _CACHE_DIR_ENV, _CAPS_CACHE_ENV, _CAPS_REFRESH_BACKOFF_MAX_S,
    _CAPS_REFRESH_BACKOFF_S, _CAPS_TTL_S, _CATALOG_CACHE_ENV, _CATALOG_CACHE_NAME, _CATALOG_CACHE_TTL_S,
    _CATALOG_SCHEMA, _CATALOG_SCHEMAS, _CATALOG_SKEW_S, _DISK_LOCK_STEP_S, _DISK_LOCK_WAIT_S, _FORGOTTEN,
    _LEASE_OFF_MEMO_S, _LockFd, _OPEN_LOCKS, _PROBE_CACHE_TTL_S, _STORELESS_CAPS_TTL_S, _TOOLS_RETRY_S,
    _TOOLS_TTL_S, _agent_label, _cache_gen, _caps_age_s, _caps_cache, _caps_peek, _caps_refresh,
    _caps_refresh_due, _caps_ttl_s, _catalog_cache_path, _catalog_cache_read, _catalog_cache_write,
    _catalog_key, _disk_age, _disk_cache_publish, _disk_cache_write, _disk_entry_read, _disk_forget_caps,
    _disk_forget_publish, _disk_lock, _disk_part, _disk_seed, _disk_version, _drop_inherited_locks,
    _entry_fresh, _fetch_caps, _flag, _fresh, _fresh_caps, _invalidate_locked, _last_server_version,
    _lease_off, _lease_off_lock, _listing_error, _listing_timed_out, _malformed_caps_error, _open_lock,
    _pinned_boundary, _prewarm_started, _probe_bound, _probe_cache, _probe_lock, _read_json, _refresh_caps_bg,
    _refresh_done, _refuse_malformed_caps, _seedable_caps, _selected_url, _set_listing_error, _start_daemon,
    _tools_cache, _tools_tls, _write_catalog, cache_dir, cached_probe, capabilities, forget_caps, has_tool,
    held_caps, prewarm_boundary, prewarm_boundary_behind, probe, reset_probe_cache, tool_names,
)
from .kbox_policy import (  # noqa: F401 - re-exported: kbox_client is the seam callers and tests use
    BACKGROUND, GPU_LEASE_PREFETCH_OPS, GPU_OFF_HERE, GPU_OFF_HINT, KEEP_WARM_MAX_S, NO_CLIENT,
    NO_CLIENT_HINT, PERSON_TIER_HINT, PLACEMENT_NOT_TAKEN, PLACEMENT_REFUSED, PLACEMENT_WAIT_CAP,
    PLACEMENT_WAIT_MAX_S, PRIORITY_ENV, RELAYED_TOOLS, RELAYED_TOOL_ARGS, RUN_QUEUE_CREDIT_MAX_S,
    SILENT_FORMS, STORELESS_CODE, UNANSWERED, UNANSWERED_HINT, _BATCH_ARGS, _BEHIND_LANE, _EphemeralRefusal,
    _MODE_ASK_MEMO_S, _MODE_ASK_TIMEOUT_S, _MODE_STATUS_TIMEOUT_S, _NO_PLACEMENT_WAIT, _NoClientRefusal,
    _OP_MODE, _PLACEMENT_LONGER_RE, _PLACEMENT_REFUSED_RE, _PRIVATE_REFUSAL, _PlacementRefused, _QUEUE_CREDIT,
    _QUEUE_FIELD_RES, _RUN_SENDS, _RUN_SEND_HEARD, _RunSendHook, _SESSION_OPT, _StorelessRefusal, _WHOLE_STEP,
    _ask_mode, _ask_mode_behind, _asking_behind, _check_at_relay_send, _drop_unsendable_advice,
    _ephemeral_off, _form_of, _heard_mode_locked, _hearing_run_send, _inline_off, _mode_ask_failed,
    _mode_fact_ttl_s, _normalize_priority, _note_mode_locked, _note_storeless_refusal, _on_this_host,
    _placement_plan, _placement_wait_default, _placement_wait_pinned, _placement_wait_state,
    _placement_wait_taken, _plain_hint, _priority_default, _priority_pinned, _refusal_hint,
    _refuse_private_locked, _require_storeless_server, _scrub_unsendable, _send_form, _send_margin_s,
    _server_mode, _status_mode, _storeless_answer_aged, _storeless_fact_holds, _storeless_noted, _with_client,
    _with_priority, _with_whole_step, boundary_state, catalog_arch, default_priority, form_refusal,
    gpu_catalog, gpu_lease_prefetch_behind, gpu_type_refusal, gpu_type_to_arch, gpu_warm, inline_only,
    keep_warm_s_error, operation_form, operator_words, pin_placement_wait, pin_priority, placement_wait,
    priority_hint, private_mode, private_mode_scope, private_refusal, private_send_stopped, queue_fields,
    relayed_arg_refusal, reset_queue_credit, reset_session_opt, session_opt, set_default_placement_wait,
    set_default_priority, set_queue_credit, set_session_opt, storeless_refusal, storeless_server,
    unconfigured_words, user_refusal, whole_step_scope,
)
from .kbox_blobs import (  # noqa: F401 - re-exported: kbox_client is the seam callers and tests use
    PAGE_LANES, _BlobRecord, _FETCH_CHUNK, _RECORD_MAX_BYTES, _STAGED_MEMO_TTL_S, _STAGE_CHUNK_RAW,
    _asks_for_a_transform, _behind_pending, _blob_recorder, _call_blob, _check_echo, _deferred_uploads,
    _inline_read_off, _note_cubin, _page_blob, _record_blob, _recording_staged_blobs, _stage_blob_upload,
    _stage_inflight, _staged, _staged_lock, _transform_check, _transform_echo, _transform_out,
    deferred_staging, delete_blob, drop_returns_behind, fetch_blob, fetch_blob_to, fetch_blobs, forget_staged,
    share_blob, stage_blob, stage_blob_behind,
)
from .kbox_batch import (  # noqa: F401 - re-exported: kbox_client is the seam callers and tests use
    LINE_RETRY_S, LINE_SEND_MIN_S, LINE_STOPPED, LINE_WAIT_MAX_S, PROFILE_DETACH_S, Submitted, _BATCH_HEARD,
    _BATCH_POLL_GROWTH, _BATCH_POLL_WAIT_MAX_S, _BATCH_POLL_WAIT_S, _BATCH_QUIET_WAIT_MAX_S,
    _BATCH_RESULT_WAIT_MAX_S, _DIGEST_PARTS_MAX, _DISPATCH_HOOKS, _HANDED, _HOW_ARGS, _JobFailed,
    _LEAVE_RUNNING, _LINE_WAITS, _LINE_WAITS_LOCK, _LineWaitOver, _OP_LINE, _OP_LINE_KEPT, _PLACED,
    _PROCESS_SHAPED, _RATE_LIMIT_RE, _SUBMIT_ONLY, _THROTTLE_ATTEMPTS, _THROTTLE_BUDGET_S, _THROTTLE_MARGIN_S,
    _UNPLACED, _WAIT_REFUSED_RE, _after_dispatch, _batch_attempt, _batch_cancel_quiet, _batch_follow,
    _batch_results, _batch_timeout_error, _blobs_by_content, _build_batch_args, _cubin_identity, _digest_diff,
    _end_times, _finish_batch_env, _gpu_wait_s, _granted, _hand_off, _handed_left,
    _handle_own_session_rollback, _handle_poll_error, _has_submit_tool, _never_pending, _op_line,
    _past_the_line, _polled, _run_cubin_batch_polled, _run_polled_with_placement, _signal_batch, _signal_line,
    _signal_line_step, _stages_tag, _stamp_where, _take_handed, _update_queue_credit, _verify_handed_config,
    _wait_ran_out, _waited_for_a_place, _waiting_for_a_place, call_throttled, dispatch_deadline_s,
    follow_submitted, process_shaped, profile_cubin, resuming, run_cubin, run_cubin_batch, run_harness,
    signal_dispatch, stop_line_wait, submit_only, submitting, tally_gpu, waiting_for_a_place, work_digest,
)


_log = logging.getLogger(__name__)

_mcp.set_budget_clock(budget_clock)
# a hosted studio's own words for a missing or unreachable GPU server (audience.py)
from . import audience as _audience  # noqa: E402
_audience.install(_mcp)


_FALSEY = set(_mcp.FALSEY_FLAG_VALUES) | {""}


_mcp.relay_send_check(RELAYED_TOOLS, _check_at_relay_send)


# The serve supplies its live process identity; the transport stays usable without importing it.
_person_client_reader = None


def _person_client_source(reader) -> None:
    """Register the reader of the client id assigned to this person's process, or None outside it."""
    global _person_client_reader
    _person_client_reader = reader


os.register_at_fork(after_in_child=_drop_inherited_locks)


# ``keep_warm_s`` for every batch this process sends: a CLI's ``--keep-warm-s`` (keep_warm.py), set
# once at start by cli.main. Process-wide rather than a ContextVar, because a capture may dispatch from
# a thread of its own; the serve never sets it (its window is the gpu_keep_warm_s setting).
_KEEP_WARM_S: Optional[int] = None


def set_keep_warm_s(value: Optional[int]) -> None:
    """The window each later run_cubin_batch of this process asks for (None: send none, so the
    pool keeps its own). Refuses what KernelBox would: an integer of seconds from 0 to 600."""
    global _KEEP_WARM_S
    why = keep_warm_s_error(value)
    if why is not None:
        raise ValueError(why)
    _KEEP_WARM_S = value


# The GPU slot's use by the KernelBox calls of the one op a lane worker runs, for the owner's activity log
# (serve/activity_log.py): op_worker begins it as the op starts and takes it as the op ends. None, as in the serve
# process, counts nothing here; a pending run's follow job counts its own (run_follow._collect_and_finish).
_GPU_TALLY: Optional[dict] = None


def gpu_tally_begin() -> None:
    global _GPU_TALLY
    _GPU_TALLY = {}


def gpu_tally_take() -> dict:
    global _GPU_TALLY
    tally, _GPU_TALLY = _GPU_TALLY or {}, None
    return tally


_items.on_forget_scope(lambda _data_dir: forget_staged())
