"""Arena allocation, VMM resize/replace, and worker ARENA_SETUP / BIND_LAYOUT for KernelSession."""

import struct
import sys
import time

from ._display import _DIM, _log
from ._session_bench import _timed
from ._session_state import reset_arenas as _reset_session_arenas
from ._worker_proto import (
    _WORKER_CAP_ARENA_APPEND,
    _WORKER_CAP_ARENA_REPLACE,
    _WORKER_FLAG_ARENA_APPEND,
    _WORKER_FLAG_ARENA_REPLACE,
    _WORKER_REQ_ARENA_SETUP,
    _WORKER_REQ_BIND_LAYOUT,
    _pack_worker_cfg,
    worker_caps,
)
from ._worker_spawn import (
    _allocate_parent_arena_pair,
    _allocate_parent_arenas,
    _allocate_parent_side_slots,
    _export_arena_fds,
    _pack_worker_setup_layout,
)


def _dev_attr(name, default):
    """``name`` as kernelbox.dev binds it now, else ``default``. The session methods here and in
    _session_run were defined in dev.py, and tests patch there the names they call (worker_caps,
    _pack_worker_cfg, _pack_globals_block, _allocate_parent_arena_pair, _export_arena_fds), so each
    read of one of those goes through dev to reach such a patch."""
    dev_mod = sys.modules.get("kernelbox.dev")
    return getattr(dev_mod, name, default) if dev_mod is not None else default


class _ArenaMixin:
    """Parent VMM arena management and persistent SETUP RPCs."""

    # -- the parent's VMM arenas ----------------------------------------------------------------

    def set_arena_min_sizes(self, min_sizes):
        """Set minimum arena sizes ``(in, out, s0_in, s0_out, s1_in, s1_out)`` for batch HWM."""
        vals = tuple(int(v) for v in min_sizes)
        if len(vals) != 6 or any(v < 0 for v in vals):
            raise ValueError(f"arena min sizes must be 6 non-negative ints, got {min_sizes!r}")
        self._arena_min_sizes = vals

    def _flush_replaced_pending_free(self):
        pending = list(getattr(self, "_replaced_pending_free", ()))
        if not pending:
            return
        self._replaced_pending_free = []
        self._release_memory(arenas=pending)

    def _apply_side_slot_updates(self, side_sizes, *, replace: bool):
        """Allocate requested side slots in place and stage any replaced slabs until worker ack."""
        try:
            side_chunks, side_domains = _allocate_parent_side_slots(side_sizes)
        except Exception as e:
            raise RuntimeError(
                f"GPU side arena allocation failed "
                f"(sides={side_sizes}): "
                f"{type(e).__name__}: {e}\n"
                f"  Check GPU memory with: nvidia-smi") from e
        padded = list(self._vmm_chunks)
        while len(padded) < 6:
            padded.append(None)
        domains = list(getattr(self, "_arena_domains", (None,) * 6))
        while len(domains) < 6:
            domains.append(None)
        updated_slots = []
        pending_free = list(getattr(self, "_replaced_pending_free", ()))
        for k in range(4):
            if side_chunks[k] is not None:
                if replace and padded[2 + k] is not None:
                    pending_free.append(padded[2 + k])
                padded[2 + k] = side_chunks[k]
                domains[2 + k] = side_domains[k]
                updated_slots.append(2 + k)
        if replace:
            self._replaced_pending_free = pending_free
        self._vmm_chunks = padded
        self._arena_domains = tuple(domains)
        self._side_arena_sizes = tuple(
            padded[2 + k][1] if padded[2 + k] is not None else 0 for k in range(4))
        self._vmm_chunk_size = max(
            self._input_arena_size, self._output_arena_size, *self._side_arena_sizes)
        if self._worker_arenas_ready:
            prior_replace = tuple(getattr(self, "_pending_replace_slots", ()))
            prior_append = tuple(getattr(self, "_pending_append_slots", ()))
            if replace or prior_replace:
                self._pending_replace_slots = tuple(sorted({*prior_replace, *prior_append, *updated_slots}))
                self._pending_append_slots = ()
            else:
                self._pending_append_slots = tuple(sorted({*prior_append, *updated_slots}))
        return self._vmm_chunks

    def _ensure_vmm_arenas(self, input_arena_size, output_arena_size, side_arena_sizes=(0, 0, 0, 0)):
        self._refuse_if_poisoned()
        side_arena_sizes = tuple(int(s) for s in side_arena_sizes)
        cur_sides = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        if (len(self._vmm_chunks) >= 2
                and self._input_arena_size >= input_arena_size
                and self._output_arena_size >= output_arena_size
                and all(cur >= req for cur, req in zip(cur_sides, side_arena_sizes))):
            return self._vmm_chunks

        if self._fits_with_appended_sides(input_arena_size, output_arena_size, side_arena_sizes):
            add_sides = tuple(
                req if cur == 0 and req > 0 else 0
                for cur, req in zip(cur_sides, side_arena_sizes))
            return self._apply_side_slot_updates(add_sides, replace=False)

        if (getattr(self, "_worker_arenas_ready", False)
                and self._fits_with_replaced_sides(input_arena_size, output_arena_size, side_arena_sizes)
                and self._worker_takes_replace()):
            update_sides = tuple(
                req if cur < req else 0
                for cur, req in zip(cur_sides, side_arena_sizes))
            return self._apply_side_slot_updates(update_sides, replace=True)

        self._free_vmm_chunks()
        self._refuse_if_poisoned()     # the free above may have leaked them
        try:
            # it binds this thread's context and rounds sizes up to the VMM granularity
            if any(side_arena_sizes):
                self._vmm_chunks, self._arena_domains = _allocate_parent_arenas(
                    input_arena_size, output_arena_size, side_arena_sizes=side_arena_sizes)
            else:
                self._vmm_chunks = _dev_attr("_allocate_parent_arena_pair", _allocate_parent_arena_pair)(
                    input_arena_size, output_arena_size)
                self._arena_domains = (None,) * 6
        except Exception as e:
            raise RuntimeError(
                f"GPU arena allocation failed "
                f"(input={input_arena_size} bytes, "
                f"output={output_arena_size} bytes, "
                f"sides={side_arena_sizes}): "
                f"{type(e).__name__}: {e}\n"
                f"  Check GPU memory with: nvidia-smi") from e
        self._input_arena_size = self._vmm_chunks[0][1]
        self._output_arena_size = self._vmm_chunks[1][1]
        self._side_arena_sizes = tuple(
            self._vmm_chunks[2 + k][1] if len(self._vmm_chunks) > 2 + k and self._vmm_chunks[2 + k] is not None else 0
            for k in range(4))
        self._vmm_chunk_size = max(self._input_arena_size, self._output_arena_size, *self._side_arena_sizes)
        self._worker_arenas_ready = False
        self._pending_append_slots = ()
        self._pending_replace_slots = ()
        return self._vmm_chunks

    def _free_vmm_chunks(self):
        arenas = [c for c in (self._vmm_chunks or ()) if c is not None]
        arenas.extend(getattr(self, "_replaced_pending_free", ()))
        self._replaced_pending_free = []
        if arenas:
            self._release_memory(arenas=arenas)
        _reset_session_arenas(self, crossed_workers=True)
        self._replaced_pending_free = []
        self._clear_output_cache()

    # -- persistent SETUP -----------------------------------------------------------------------

    def _send_bind_layout(self, ni, no, n, scratch_mib, input_arena_size, output_arena_size, offsets,
                          *, side_arena_sizes=None):
        """Send BIND_LAYOUT for ``offsets`` (input offsets and sizes, output offsets and sizes); store
        them, the worker VAs and the scratch VA."""
        if side_arena_sizes is None:
            side_arena_sizes = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        layout_data = _pack_worker_setup_layout(
            input_arena_size, output_arena_size, *offsets, side_arena_sizes=side_arena_sizes)
        # a bind can move or free the copy-backs' output mappings
        self._settle_copybacks()
        cfg = _dev_attr("_pack_worker_cfg", _pack_worker_cfg)(
            _WORKER_REQ_BIND_LAYOUT, n=n,
            num_inputs=ni, num_outputs=no,
            scratch_mib=scratch_mib,
            chunk_size=max(input_arena_size, output_arena_size, *side_arena_sizes))
        total = ni + no
        names_blob = self._pack_placed_names()
        # settle the queue before exporting fds, so a refusal there leaves none open
        self._refuse_if_poisoned()
        if getattr(self, "_recv_queue", None):
            self._check_worker_results(
                self.flush(), "Worker request failed while draining the queue")
        fd_blob, fds = self._pack_placed_fds()
        status, _, va_data = self._worker_send_recv(
            cfg, extra_data=[layout_data, names_blob, fd_blob], fds=fds,
            recv_extra=total * 8 + 8)
        if status != 0:
            self._handle_worker_status_error(status, "Worker BIND_LAYOUT failed")
        all_vas = struct.unpack(f'<{total + 1}Q', va_data)
        self._worker_vas = all_vas[:total]
        self._scratch_va = all_vas[total]
        self._bound_placed_names = names_blob
        # the acknowledged detach makes deferred names safe to free
        self._flush_placed_pending_free()
        # a flush that leaked retired the session: the layout is not ready
        self._refuse_if_poisoned()
        self._persistent_num_inputs = ni
        self._persistent_num_outputs = no
        self._input_offsets, self._input_sizes, self._output_offsets, self._output_sizes = map(tuple, offsets)

    def _setup_persistent(self, input_tensors, out_specs, n, scratch_mib, profile, plan):
        """SETUP: allocate the arenas of ``plan`` (_compute_arena_layout_plan) and export their VMM
        fds; the worker imports and keeps them mapped."""
        total_t0 = time.monotonic()
        with _timed(profile, "vmm_import_s"):  # the profile's first field: the driver bindings' import
            from . import vmm  # noqa: F401
        (_, _, input_offsets, input_sizes, output_offsets, output_sizes,
         num_inputs, num_outputs, _, _) = plan
        side_arena_sizes = getattr(plan, "side_arena_sizes", (0, 0, 0, 0))
        with _timed(profile, "compute_layout_s"):
            chunks = self._ensure_vmm_arenas(plan[0], plan[1], side_arena_sizes=side_arena_sizes)
        # bounds are the allocated, rounded sizes, as the parent's fit checks use
        input_arena_size, output_arena_size = chunks[0][1], chunks[1][1]
        actual_sides = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        if profile is not None:
            profile.update(input_arena_size=input_arena_size, output_arena_size=output_arena_size,
                           num_inputs=num_inputs, num_outputs=num_outputs)
            if any(actual_sides):
                profile["side_arena_sizes"] = actual_sides
        with _timed(profile, "input_sync_s"):
            self._sync_input_producers(input_tensors)
        with _timed(profile, "input_copy_s"):
            copied_bytes = self._copy_inputs_into_arena(input_tensors, input_offsets)
        if profile is not None:
            profile["input_bytes"] = copied_bytes

        offsets = (input_offsets, input_sizes, output_offsets, output_sizes)
        append_slots = tuple(getattr(self, "_pending_append_slots", ()))
        replace_slots = tuple(getattr(self, "_pending_replace_slots", ()))
        if append_slots and self._worker_arenas_ready and not self._worker_takes_append():
            # a worker built before ARENA_APPEND gets every arena again in one full ARENA_SETUP,
            # which it takes while still mapping its in/out arenas (it releases them first)
            _log("the worker does not take ARENA_APPEND (built before it): its arenas are "
                 "set up again in full", _DIM)
            self._worker_arenas_ready = False
            if profile is not None:
                profile["arena_append"] = "full_setup: the worker predates it"
        if replace_slots and self._worker_arenas_ready and not self._worker_takes_replace():
            _log("the worker does not take ARENA_REPLACE (built before it): its arenas are "
                 "set up again in full", _DIM)
            self._worker_arenas_ready = False
            if profile is not None:
                profile["arena_replace"] = "full_setup: the worker predates it"
        if not self._worker_arenas_ready:
            layout_data = _pack_worker_setup_layout(
                input_arena_size, output_arena_size, *offsets, side_arena_sizes=actual_sides)
            self._setup_worker_arenas(chunks, layout_data, input_arena_size, output_arena_size,
                                      input_tensors, input_offsets, profile,
                                      side_arena_sizes=actual_sides)
            self._pending_append_slots = ()
            self._pending_replace_slots = ()
            self._flush_replaced_pending_free()
            self._refuse_if_poisoned()
        elif replace_slots:
            self._replace_worker_side_arenas(chunks, replace_slots, profile)
        elif append_slots:
            self._append_worker_side_arenas(chunks, append_slots, profile)
        elif profile is not None:
            profile["export_fds_s"] = 0.0
            profile["worker_arena_setup_s"] = 0.0

        # after the worker requests: a worker replaced in _worker_takes_append, which kept these arenas,
        # dropped the persistent state with the placements that placed_buffer_report() reads
        self._slab_placed_meta = dict(getattr(plan, "slab_placed_meta", {}))
        with _timed(profile, "worker_setup_s"):
            bind_kw = {"side_arena_sizes": actual_sides} if any(actual_sides) else {}
            self._send_bind_layout(num_inputs, num_outputs, n, scratch_mib, input_arena_size,
                                   output_arena_size, offsets, **bind_kw)
        # the bind may have moved the outputs, and an in-place append or an older worker's full
        # setup ran no RELEASE to drop the views cached at the old offsets: drop them, as a rebind does
        self._clear_output_cache()
        self._persistent_setup = True
        self._persistent_scratch_mib = scratch_mib
        self._persistent_num_inputs = num_inputs
        self._persistent_num_outputs = num_outputs
        self._persistent_input_ptrs = tuple(t.data_ptr() for t in input_tensors)
        if profile is not None:
            profile["total_s"] = round(time.monotonic() - total_t0, 4)

    def _setup_worker_arenas(self, chunks, layout_data, input_arena_size, output_arena_size,
                             input_tensors, input_offsets, profile, *, side_arena_sizes=(0, 0, 0, 0)):
        """Give a worker that maps no arenas this session's, by VMM fd (ARENA_SETUP)."""
        chunk_size = max(input_arena_size, output_arena_size, *side_arena_sizes)
        with _timed(profile, "export_fds_s"):
            fds = _dev_attr("_export_arena_fds", _export_arena_fds)(chunks)
        cfg = _dev_attr("_pack_worker_cfg", _pack_worker_cfg)(
            _WORKER_REQ_ARENA_SETUP, n=self.gpu_count, chunk_size=chunk_size)
        t0 = time.monotonic()
        status, _ = self._worker_send_recv(cfg, extra_data=[layout_data], fds=fds)
        if profile is not None:
            profile["worker_arena_setup_s"] = round(time.monotonic() - t0, 4)
        if status != 0:
            self._handle_worker_status_error(status, "Worker ARENA_SETUP failed")
        self._worker_arenas_ready = True

    def _worker_takes_append(self):
        """Whether this session's worker named WORKER_CAP_ARENA_APPEND in its hello. Connecting can
        replace a worker that died. One that maps no arenas keeps this session's, which then get one
        full ARENA_SETUP; a pooled one that brings its own frees the arenas this setup is about to
        send, so that setup refuses by name (_connect_keeping_arenas)."""
        self._connect_keeping_arenas()
        return bool(_dev_attr("worker_caps", worker_caps)(self._sock) & _WORKER_CAP_ARENA_APPEND)

    def _worker_takes_replace(self):
        """Whether this session's worker named WORKER_CAP_ARENA_REPLACE in its hello."""
        self._connect_keeping_arenas()
        return bool(_dev_attr("worker_caps", worker_caps)(self._sock) & _WORKER_CAP_ARENA_REPLACE)

    def _send_partial_side_arenas(self, chunks, slots, profile, *, replace: bool):
        """Attach or replace selected side arena slots while keeping primary arenas mapped."""
        slot_set = set(slots)
        side_sizes = tuple(chunks[2 + k][1] if (2 + k) in slot_set and chunks[2 + k] is not None else 0
                           for k in range(4))
        attr = "_pending_replace_slots" if replace else "_pending_append_slots"
        if not any(side_sizes):
            setattr(self, attr, ())
            return
        layout_data = _pack_worker_setup_layout(0, 0, side_arena_sizes=side_sizes)
        with _timed(profile, "export_fds_s"):
            fds = _dev_attr("_export_arena_fds", _export_arena_fds)(
                [chunks[s] for s in sorted(slot_set) if chunks[s] is not None])
        flag = _WORKER_FLAG_ARENA_REPLACE if replace else _WORKER_FLAG_ARENA_APPEND
        prof_key = "arena_replace" if replace else "arena_append"
        label = "ARENA_REPLACE" if replace else "ARENA_SETUP"
        cfg = _dev_attr("_pack_worker_cfg", _pack_worker_cfg)(
            _WORKER_REQ_ARENA_SETUP, n=self.gpu_count, chunk_size=max(side_sizes), flags=flag)
        t0 = time.monotonic()
        status, _ = self._worker_send_recv(cfg, extra_data=[layout_data], fds=fds)
        if profile is not None:
            profile["worker_arena_setup_s"] = round(time.monotonic() - t0, 4)
            profile[prof_key] = True
        setattr(self, attr, ())
        if status != 0:
            self._worker_arenas_ready = False
            # what the worker still maps after a refused side update is its word alone: these arenas
            # and any pending replaced slabs go back to the driver at close, never into the pool
            self._arenas_crossed_workers = True
            try:
                self._handle_worker_status_error(status, f"Worker incremental {label} failed")
            finally:
                # and the worker goes now, before anything touches these arenas again: a refusal can
                # leave a launch running there (a replace refuses when a stream is not idle), and a
                # retry on this worker would copy its inputs into arenas that launch still writes
                self._stop_worker(force=True)
        if replace:
            self._flush_replaced_pending_free()
            self._refuse_if_poisoned()

    def _append_worker_side_arenas(self, chunks, append_slots, profile):
        """Attach newly allocated side arena slots to a worker that already maps in/out."""
        self._send_partial_side_arenas(chunks, append_slots, profile, replace=False)

    def _replace_worker_side_arenas(self, chunks, replace_slots, profile):
        """Replace and append side arena slots in place without remapping primary arenas."""
        self._send_partial_side_arenas(chunks, replace_slots, profile, replace=True)
