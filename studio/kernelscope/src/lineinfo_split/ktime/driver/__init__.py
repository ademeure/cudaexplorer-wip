"""ktime driver: one call from a cubin to instrumented shard cubins.

Pipeline (docs/KTIME_PLAN.md): plan points, plan registers per trial, assign shards, emit each
shard, append the buffer parameter with cuda-edit, then run the kernelbox workflow (dump, edit,
apply, oracle gate) and the identity check. GPU execution lives in runner.py.
"""
from .cubin_io import (param_append, set_regcount, elf_section, static_smem_bytes, cluster_dims,
                       check_param_bytes_slot, EIATTR_SYSCALL_OFFSETS, syscall_offsets, write_file)
from .validate import (
    validate_register_mode, validate_store_width, validate_store_cache, validate_wait_shape,
    validate_exit_yield, validate_loops, validate_ur_capture, direct_ur_for, validate_homes,
    validate_timebase, validate_readback_bytes, validate_log_overflow, validate_log_k,
    validate_ring_bytes, validate_ring_storage, validate_ring_scope, validate_latency,
    validate_max_registers)
from .workflow import workflow_batch, build_jobs, sched_apply_args, baseline_gain
from .cfgfacts import named_ports, reuse_successors, idle_wait_allowance, kernel_desc_bank
from .shardplan import spill_note
from .sizelaw import warp_slot_count, dual_table_words, build_size_text, direct_fit_text, direct_fit_advice
from .exitkit import entry_timer_choice
from .records import ShardArtifact, planner_source_identity, settle_default, KtimeBuild
from .planner import plan_instrumentation, prewarm
from .request import fallback_counted, ring_fallback
from .builder import build_instrumented
from .gates import identity_gate, jump_table_gate, read_origins, stated_reuse
from . import (builder, cfgfacts, cubin_io, exitkit, forks, gates, loopmodes, planner, records,
               reglimits, regsearch, request, shardplan, sizelaw, smemring, trial, validate,
               workflow)

# ktime/memo.py's records name each class by __module__ (the build memo's plain data, the attempt
# memo's pickles) and admit only the classes this package owns: keep every driver class under the
# name records were written with.
for _mod in (builder, cfgfacts, cubin_io, exitkit, forks, gates, loopmodes, planner, records,
             reglimits, regsearch, request, shardplan, sizelaw, smemring, trial, validate,
             workflow):
    for _cls in [v for v in vars(_mod).values()
                 if isinstance(v, type) and v.__module__ == _mod.__name__]:
        _cls.__module__ = __name__
        globals().setdefault(_cls.__name__, _cls)
del _mod, _cls
