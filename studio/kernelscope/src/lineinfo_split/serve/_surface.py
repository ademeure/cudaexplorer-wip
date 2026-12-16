"""The serve package's surface: the names serve/__init__.py re-exports, imported in the order the
server has always imported them.  Importing this module loads the whole web server, because
op_table brings in every op module, so only serve/__init__.py imports it (load_server and the
first read of a package name).  A test that monkeypatches a global patches the module that
reads it, not this one."""
from __future__ import annotations

from .validate import _dim  # noqa: F401
from .patches import (_PATCHES_SCHEMA, _load_patches,  # noqa: F401
                      _record_prebuilt_patch, _save_patches)
from .recompile import _op_recompile, _op_recompile_upgrade  # noqa: F401
from .textedit import _op_sass_textedit, textedit_caps  # noqa: F401
from .inline_sass_ops import _op_inline_sass  # noqa: F401
from .latency_ops import _op_latency_recompute  # noqa: F401
from .numscope_ops import _op_numscope_diff  # noqa: F401
from .project2 import (_op_project_build, _op_project_build_upgrade,  # noqa: F401
                       _op_project_entries)
from . import pipe_ops  # noqa: F401  (kszygote times pipe_ops.start_prewarm_pipes)
from .request_context import DispatchRequest  # noqa: F401
from .op_table import (  # noqa: F401
    KTIME_TIMEOUT_MAX_DEFAULT_S, KTIME_TIMEOUT_MAX_ENV, OPEN_KEYS_ENV,
    _DISPATCH_REPLY_MARGIN_S, _EXEC_HOST_S, _KTIME_REPLY_GRACE_S, _OPERATIONS, _OPS,
    _PLAN_EVALUATES, _REMOTE_ONLY_OPS, _SERVE_PROCESS_OPS, _TIMEOUT_BULK, _TIMEOUT_EXEC,
    _TIMEOUT_HERMETIC, _exec_tier_s, _hermetic_tier_s, _ktime_tier_s, _op_is_hermetic,
    _resolve_version_prefixes, _unstoppable, ktime_deadline_record, ktime_timeout_max_s)
from .principal import (  # noqa: F401
    ACTOR_HEADER, ACTOR_SIG_HEADER, ACTOR_TS_HEADER, LOCAL_ACTOR_PRIORITY_ENV,
    gpu_priority_for_request, resolve_actor)
from .op_worker import (  # noqa: F401
    _LAST_OP_END, _OPS_IN_FLIGHT, _OPS_LOCK, _PREWARM_DUMP, _PREWARM_FULL, _PREWARM_LIGHT,
    _arm_stack_dump, _control_loop, _inline_sass_idle_gate, _launches_nothing, _op_boom,
    _op_progress_probe, _op_sleep, _op_worker_probe, _partial_timings_path,
    _prefetches_gpu_lease, _prewarm_profile, _take_partial_timings,
    _wait_for_quiet, _worker_loop, _worker_main, _worker_prewarm,
    op_nvdisasm_priority)
from .lanes import (  # noqa: F401
    _CLEANUP_STAGE, _LANE_MISC, _LANE_SASSDUMP, _LaneRun, _SpawnRefused, _join,
    _lane_artifact, _lane_key_for, _lane_keys_for, _lane_keys_for_request,
    _lane_wait_stage, _start_or_run, _take_lane)
from .cancel import _CANCEL_REPLY_BOUND_S  # noqa: F401
from .worker_pool import (  # noqa: F401
    _CGROUP_BUDGET_FLOOR, _EDIT_WARM_WAIT_S, _LANE_IDLE_REAP_S, _SHUTDOWN_DETACHED_S,
    _cgroup_pressure_bytes, _lane_idle_reap_s, _max_workers, _spawn_lane_worker, _spawn_sassdump_worker,
    _sweep_ptx_groups, _worker_mem_budget_bytes, _worker_rss_bytes)
from .op_runner import (_cap_dispatch_words, _dispatch_id_of,  # noqa: F401
                        _ktime_deadline_words, _queue_credit_of)
from .status import SERVE_ARCH_NOTE, _UI_CAPS, _CapProbe, isa_viewer_url  # noqa: F401
from .subjects import _subjects_rounds  # noqa: F401
from .dispatch import (_fast_pending_all, _fast_run_convert,  # noqa: F401
                       _lock_wait_for, _retract_fast_mark, _with_refusal_code)
from .server import (_TOMBSTONE_PER_ACTOR, _TOMBSTONE_TTL_S,  # noqa: F401
                     LiveServer, _coerce_keep_warm, _load_settings)
from .verdict import (VERDICT_BRIEF, VERDICT_HEADER, cubin_verdict,  # noqa: F401
                      verdict_brief, version_cubin_payload, version_plan_payload,
                      version_source_payload)
from .handler import _GZIP_FILE_MAX, PREFETCH_HEADER, LiveHandler  # noqa: F401
