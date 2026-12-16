"""Where a KernelSession's buffers live: the arena layout, placed buffers and the
persistent input staging."""
from __future__ import annotations

import struct
import time

import torch

from . import locality
from ._session_bench import _timed
from ._session_state import ARENA_STATE_ATTRS, _ArenaState, _StateSlot, bind_state
from ._worker_proto import (
    _ARENA_ALIGN, _MAX_BUFS, _WORKER_ARENA_NAME_LEN, _WORKER_BUF_PLACED_BIT,
    _WORKER_MAX_PLACED, _WORKER_MAX_PLACED_FDS, _arena_slot, _decode_arena_offset,
    _dtype_elem_size, _encode_arena_offset, _pack_names,
)
from ._worker_spawn import (
    _arena_mib_env, _close_fds_safe, _free_arenas, _leak, _note_origin, _origin_ctx,
    _zero_new_placed,
)


class _ArenaLayoutPlan(tuple):
    """10-tuple layout plan carrying optional 6-arena side metadata."""

    def __new__(cls, items, *, side_arena_sizes=(0, 0, 0, 0),
                side_required=(0, 0, 0, 0), slab_placed_meta=None):
        obj = super().__new__(cls, items)
        obj.side_arena_sizes = tuple(int(s) for s in side_arena_sizes)
        obj.side_required = tuple(int(s) for s in side_required)
        obj.slab_placed_meta = dict(slab_placed_meta or {})
        return obj


class _LayoutMixin:
    """Arena layout, placed buffers and persistent input staging."""

    # not "_arena": tests' fake sessions keep their model worker's arena under that name
    _arena_state = _StateSlot("_arena_state", _ArenaState)

    def _get_vmm_device(self):
        """Bind the calling thread on every query: a cached device cannot bind a fresh thread."""
        from . import vmm
        device = vmm.ensure_context()
        if self._vmm_device is None:
            self._vmm_device = device
            self._vmm_granularity = vmm.get_granularity(device)
        return self._vmm_device

    def _undead_worker(self):
        """The worker that outlived its SIGKILL, while it is alive, else None."""
        proc = getattr(self, "_undead_proc", None)
        return proc if proc is not None and proc.poll() is None else None

    def _refuse_if_poisoned(self):
        """A session whose arenas a teardown leaked is never used again: its
        queued work may still run and its context may have faulted."""
        why = getattr(self, "_poisoned", None)
        if why:
            raise RuntimeError(
                f"this KernelSession is retired: an arena teardown could not "
                f"confirm the GPU was done with its memory ({why}); use a "
                f"new session, and restart the process if CUDA errors follow")

    def set_buffer_places(self, input_places=None, output_places=None):
        """Request per-buffer DRAM-side placement on a locality domain (``kernelbox.locality``).

        Places are dicts {index: place} or lists aligned with the buffers;
        ``place`` is side0, side1, any or stripe ('both' = stripe). Each placed
        buffer is its own allocation (a stripe alternates 16 MiB chunks between
        the sides), so place large buffers. Takes effect at the next layout bind,
        which fails loudly when placement cannot work: a silent no-op placement
        would look honoured."""
        def _norm(v, count_key):
            out = {}
            for k, p in (v.items() if isinstance(v, dict) else enumerate(v or ())):
                if p is None:
                    continue
                p = str(p).strip().lower()
                p = "stripe" if p == "both" else p
                if p not in locality.POLICIES:
                    raise ValueError(
                        f"{count_key}[{k}]: unknown placement {p!r}; pick "
                        f"from {sorted(locality.POLICIES)} (or 'both' "
                        f"= stripe)")
                k = int(k)
                if not (0 <= k < _MAX_BUFS):
                    raise ValueError(
                        f"{count_key} index {k} out of range 0..{_MAX_BUFS - 1}")
                out[k] = p
            return out

        places = {"inputs": _norm(input_places, "input_places"),
                  "outputs": _norm(output_places, "output_places")}
        self._buffer_places = places if places["inputs"] or places["outputs"] else None

    def _ensure_placed_buffer(self, kind, idx, size, place):
        """Get or allocate one placed buffer on a locality domain. A stale record is queued for
        freeing, never freed inline: the worker may stay mapped until the next bind reply."""
        if size <= 0:
            raise ValueError(
                f"buffer placement {place!r} requested for zero-byte "
                f"{kind}put {idx} — a placed buffer must have bytes")
        key = (kind, idx)
        rec = self._placed_bufs.get(key)
        if rec is not None:
            _arena, rsize, _rptr, rplace = rec
            if rsize >= size and rplace == place:
                return rec
            self._placed_pending_free.append((rec[0], rec[2]))
            del self._placed_bufs[key]
        no_locality = locality.available()
        if no_locality is not None:
            raise RuntimeError(
                f"buffer placement {place!r} was requested for {kind}put {idx}, but "
                f"{no_locality} ({no_locality.code}); drop the placement request, because it is "
                "never silently ignored")
        # one copy per GPU, each on its own GPU's domain of that side, made, grown and freed as
        # one buffer; the worker maps GPU i's copy at its stride, as it does the arenas
        buf = locality.alloc(size, place, f"{kind}{idx}", copies=getattr(self, "gpu_count", 1))
        why = _zero_new_placed(buf)
        if why is not None:
            raise RuntimeError(why)
        _note_origin([buf.ptr])
        rec = (buf, buf.copy_bytes, buf.ptr, place)
        self._placed_bufs[key] = rec
        return rec

    def _pack_placed_names(self):
        """The BIND_LAYOUT name table, always sent: [u32 n][n x 64-byte NUL-padded names]."""
        names = self._placed_name_order or ()
        if len(names) > _WORKER_MAX_PLACED:
            raise ValueError(f"{len(names)} placed buffers > {_WORKER_MAX_PLACED}")
        return struct.pack('<I', len(names)) + _pack_names(names, "placed buffer")

    def _pack_placed_fds(self):
        """The BIND_LAYOUT fd table (protocol v18), always sent, and the fds it announces:
        [u32 n][n x (u32 name index, u16 chunks per copy, u16 copies, u64 chunk bytes)], then
        every chunk's fd in order, GPU-major. Entry i is the placed buffer the name table's slot i
        names, so every name has one."""
        by_name = {rec[0].name: rec[0] for rec in self._placed_bufs.values()}
        entries, bufs = [], []
        for i, name in enumerate(self._placed_name_order or ()):
            buf = by_name[name]
            entries.append(struct.pack('<IHHQ', i, len(buf.chunks) // buf.copies, buf.copies,
                                       buf.chunk_bytes))
            bufs.append(buf)
        fds = []
        try:
            for buf in bufs:
                fds += buf.export_fds()
        except BaseException:
            _close_fds_safe(fds)
            raise
        if len(fds) > _WORKER_MAX_PLACED_FDS:   # several stripes together
            _close_fds_safe(fds)
            raise ValueError(f"{len(fds)} placed-buffer chunks > {_WORKER_MAX_PLACED_FDS}: "
                             "stripe fewer or smaller buffers")
        return struct.pack('<I', len(entries)) + b"".join(entries), fds

    def _flush_placed_pending_free(self):
        """Drain before releasing buffers the worker no longer maps; a failed drain or a
        live worker leaks them and retires the session."""
        if not self._placed_pending_free:
            return
        pending = list(self._placed_pending_free)
        self._placed_pending_free.clear()
        self._release_memory(placed=pending)

    def _release_memory(self, arenas=(), placed=()):
        """Free arenas or placed allocations. A worker that outlived its SIGKILL may still map them,
        so they leak; a free whose drain fails leaks them too and retires the session."""
        undead = self._undead_worker()
        if undead is not None:
            _leak(arenas=arenas, placed=placed, proc=undead, why=self._poisoned,
                  ctx=_origin_ctx([p for _h, _s, p in arenas] + [p for _a, p in placed]))
            return
        why = _free_arenas(arenas, placed)
        if why is not None:
            # leaked, not freed: this session's queued work may still run
            self._poisoned = why

    def _free_placed_bufs(self):
        """Free every placed buffer; only once the worker is released, stopped,
        or bound without them, since it may still map them."""
        for arena, _sz, ptr, _pl in self._placed_bufs.values():
            self._placed_pending_free.append((arena, ptr))
        self._placed_bufs.clear()
        self._placed_name_order = ()
        self._flush_placed_pending_free()

    def placed_buffer_report(self):
        """Name, requested place and the driver's read-back side of every placed buffer, with
        its copy count on several GPUs (one copy per GPU, every copy on that side)."""
        copies = getattr(self, "gpu_count", 1)
        domains = getattr(self, "_arena_domains", ())
        slab_meta = getattr(self, "_slab_placed_meta", {}) or {}
        by_key = {}
        for key, meta in slab_meta.items():
            slot = int(meta["slot"])
            verified_side = (domains[slot] if slot < len(domains) and domains[slot] is not None
                             else meta["side"])
            by_key[key] = {
                "kind": key[0],
                "index": key[1],
                "name": f"kbox-arena-s{int(verified_side)}-{key[0]}",
                "bytes": int(meta["bytes"]),
                "place": meta["place"],
                "side": int(verified_side),
                "backend": "locality",
                **({"copies": copies} if copies > 1 else {}),
            }
        for key, (arena, size, _ptr, place) in self._placed_bufs.items():
            by_key[key] = {
                "kind": key[0],
                "index": key[1],
                "name": arena.name,
                "bytes": int(size),
                "place": place,
                "side": arena.side(),
                "backend": "locality",
                **({"copies": arena.copies} if arena.copies > 1 else {}),
            }
        return [by_key[key] for key in sorted(by_key)]

    def _compute_arena_layout_plan(self, input_tensors, out_specs):
        """(input arena size, output arena size, input offsets, input sizes, output offsets,
        output sizes, input count, output count, input bytes, output bytes). Buffers placed on
        side0/side1/any pack linearly into per-side input/output slab arenas; striped buffers keep
        per-buffer LocalBuffers outside the arenas with WORKER_BUF_PLACED_BIT."""
        from . import vmm

        num_inputs = len(input_tensors)
        num_outputs = len(out_specs)
        self._get_vmm_device()
        input_sizes = [t.nelement() * t.element_size() for t in input_tensors]
        output_sizes = [on * _dtype_elem_size(dt) for dt, on in out_specs]
        places = self._buffer_places or {"inputs": {}, "outputs": {}}
        # placement past the buffer count refuses: never run silently unplaced
        for key, count, label in (("inputs", num_inputs, "input_places"),
                                  ("outputs", num_outputs, "output_places")):
            bad = sorted(i for i in places[key] if i >= count)
            if bad:
                raise ValueError(
                    f"{label} names buffer index(es) {bad} but this "
                    f"run has only {count} {key} — placement is never "
                    f"silently ignored")
        placed_names = []
        cursors = [0] * 6
        side_planned = [0, 0]
        slab_placed_meta = {}
        live = set()
        locality_checked = False

        def _require_locality(place, kind, idx, size):
            nonlocal locality_checked
            if int(size) <= 0:
                raise ValueError(
                    f"buffer placement {place!r} requested for zero-byte "
                    f"{kind}put {idx} — a placed buffer must have bytes")
            if not locality_checked:
                no_locality = locality.available()
                if no_locality is not None:
                    raise RuntimeError(
                        f"buffer placement {place!r} was requested for {kind}put {idx}, but "
                        f"{no_locality} ({no_locality.code}); drop the placement request, because it is "
                        "never silently ignored")
                locality_checked = True

        def _plan(kind, sizes, kind_places):
            offsets = []
            for i, size in enumerate(sizes):
                size_i = int(size)
                place = kind_places.get(i)
                if place is None:
                    slot = _arena_slot(kind, None)
                    cursors[slot] = vmm.round_up(cursors[slot], _ARENA_ALIGN)
                    offsets.append(cursors[slot])
                    cursors[slot] += size_i
                elif place == "stripe":
                    offsets.append(_WORKER_BUF_PLACED_BIT | len(placed_names))
                    placed_names.append(self._ensure_placed_buffer(kind, i, size_i, place)[0].name)
                    live.add((kind, i))
                else:
                    _require_locality(place, kind, i, size_i)
                    chosen = (0 if place == "side0"
                              else 1 if place == "side1"
                              else (0 if side_planned[0] <= side_planned[1] else 1))
                    slot = _arena_slot(kind, chosen)
                    byte_off = vmm.round_up(cursors[slot], _ARENA_ALIGN)
                    cursors[slot] = byte_off + size_i
                    side_planned[chosen] += size_i
                    offsets.append(_encode_arena_offset(byte_off, side=chosen))
                    slab_placed_meta[(kind, i)] = {
                        "place": place,
                        "side": chosen,
                        "slot": slot,
                        "offset": byte_off,
                        "bytes": size_i,
                    }
            return offsets

        input_offsets = _plan("in", input_sizes, places["inputs"])
        output_offsets = _plan("out", output_sizes, places["outputs"])
        self._slab_placed_meta = slab_placed_meta
        self._placed_name_order = tuple(placed_names)
        # unused stripe allocations are freed after the next acknowledged bind
        for key in [key for key in self._placed_bufs if key not in live]:
            arena, _size, ptr, _place = self._placed_bufs.pop(key)
            self._placed_pending_free.append((arena, ptr))

        granularity = self._vmm_granularity
        min_sizes = getattr(self, "_arena_min_sizes", (0,) * 6)
        input_arena_size = vmm.round_up(
            max(cursors[0], min_sizes[0], _arena_mib_env("KBOX_VMM_INPUT_ARENA_MIN_MIB", 256), granularity),
            granularity)
        output_arena_size = vmm.round_up(
            max(cursors[1], min_sizes[1], _arena_mib_env("KBOX_VMM_OUTPUT_ARENA_MIN_MIB", 128), granularity),
            granularity)
        side_required = tuple(cursors[2:6])
        have_hwm_sides = any(min_sizes[2:]) and locality.available() is None
        side_in_min = _arena_mib_env("KBOX_VMM_SIDE_INPUT_ARENA_MIN_MIB", 64)
        side_out_min = _arena_mib_env("KBOX_VMM_SIDE_OUTPUT_ARENA_MIN_MIB", 64)
        env_mins = (side_in_min, side_out_min, side_in_min, side_out_min)
        side_arena_sizes = tuple(
            vmm.round_up(max(side_required[k], min_sizes[2 + k], env_mins[k], granularity), granularity)
            if (side_required[k] > 0 or (have_hwm_sides and min_sizes[2 + k] > 0))
            else 0
            for k in range(4))
        return _ArenaLayoutPlan(
            (input_arena_size, output_arena_size, tuple(input_offsets), tuple(input_sizes),
             tuple(output_offsets), tuple(output_sizes), num_inputs, num_outputs,
             cursors[0], cursors[1]),
            side_arena_sizes=side_arena_sizes,
            side_required=side_required,
            slab_placed_meta=slab_placed_meta,
        )

    @staticmethod
    def _pack_grid_block(grid, block):
        # 1-3 nonnegative integer dims, checked before CUDA sees them
        def _unpack(name, val):
            if isinstance(val, bool):
                raise TypeError(
                    f"{name} must be int or tuple/list of ints, "
                    f"got bool {val!r}")
            if isinstance(val, int):
                return val, 1, 1
            if val is None or val == 0:
                return 0, 0, 0
            if isinstance(val, str):
                raise TypeError(
                    f"{name} cannot be str {val!r} — pass an int "
                    f"(e.g. {name}=128) or a tuple of 1-3 ints "
                    f"(e.g. {name}=(16, 16)).")
            if not isinstance(val, (list, tuple)):
                raise TypeError(
                    f"{name} must be int or tuple/list of 1-3 ints, "
                    f"got {type(val).__name__} {val!r}.")
            if len(val) > 3:
                raise ValueError(
                    f"{name} has {len(val)} dims but CUDA supports "
                    f"at most 3 (x, y, z); got {val!r}.")
            for i, e in enumerate(val):
                if isinstance(e, bool) or not isinstance(e, int):
                    raise TypeError(
                        f"{name}[{i}] must be int, got "
                        f"{type(e).__name__} {e!r} in {val!r}.")
            return (*val, 1, 1)[:3] if val else (0, 0, 0)

        bx, by, bz = _unpack("block", block)
        gx, gy, gz = _unpack("grid", grid)
        return gx, gy, gz, bx, by, bz

    def _copy_inputs_into_arena(self, input_tensors, input_offsets):
        """Copy every input into its arena slot (or placed buffer) and wait -> bytes copied."""
        from . import vmm
        copied_bytes = 0
        for i, t in enumerate(input_tensors):
            if input_offsets[i] & _WORKER_BUF_PLACED_BIT:
                dst = self._placed_bufs[("in", i)][2]
            else:
                slot, byte_off = _decode_arena_offset(input_offsets[i], is_output=False)
                dst = self._vmm_chunks[slot][2] + byte_off
            vmm.memcpy_dtod(dst, t.data_ptr(),
                            t.nelement() * t.element_size())
            copied_bytes += t.nelement() * t.element_size()
        if copied_bytes:
            # or the worker can launch on the previous input bytes
            vmm.wait_null_stream()
        return copied_bytes

    def fill_arena_slack(self) -> int:
        """Write ARENA_SLACK_BYTE over every arena byte no buffer covers and wait
        -> bytes written. benchmark.refresh_inputs runs it before every launch,
        outside the timed window, so a kernel cannot keep an answer there.
        RuntimeError when nothing is bound or a buffer is placed outside."""
        from cuda.bindings import driver as cu
        from . import vmm
        chunks = list(self._vmm_chunks or [])
        if len(chunks) < 2 or not chunks[0] or not chunks[1]:
            raise RuntimeError("no arena is bound: its slack cannot be "
                               "reached")
        if any(int(o) & _WORKER_BUF_PLACED_BIT
               for o in (*self._input_offsets, *self._output_offsets)):
            raise RuntimeError("a placed buffer lives outside the "
                               "arenas: its slack cannot be reached")
        per_slot: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(chunks))}
        for offs, sizes, is_output in (
                (self._input_offsets, self._input_sizes, False),
                (self._output_offsets, self._output_sizes, True)):
            for o, n in zip(offs, sizes):
                slot, byte_off = _decode_arena_offset(int(o), is_output=is_output)
                per_slot.setdefault(slot, []).append((byte_off, int(n)))
        total = 0
        for slot, chunk in enumerate(chunks):
            if chunk is None:
                continue
            _h, size, base = chunk
            cur = 0
            # the arena's end is one more buffer of no bytes, so the tail gap is filled too
            for o, n in sorted(per_slot.get(slot, ())) + [(int(size), 0)]:
                if o > cur:
                    vmm._check(cu.cuMemsetD8(int(base) + cur, self.ARENA_SLACK_BYTE, o - cur),
                               "cuMemsetD8")
                    total += o - cur
                cur = max(cur, o + n)
        # the next launch must not start before the fill lands
        vmm.wait_null_stream()
        self._replicate_pending = getattr(self, "gpu_count", 1) > 1
        return total

    def _fits_with_appended_sides(self, input_arena_size, output_arena_size, side_arena_sizes) -> bool:
        """Whether the mapped arenas hold these (rounded) sizes once the side slots that are not
        mapped yet are appended in place: the in/out arenas are big enough, and every side slot is
        either big enough or not mapped at all."""
        cur_sides = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        return (len(self._vmm_chunks or ()) >= 2
                and self._input_arena_size >= input_arena_size
                and self._output_arena_size >= output_arena_size
                and all(cur >= req or cur == 0 for cur, req in zip(cur_sides, side_arena_sizes)))

    def _fits_with_replaced_sides(self, input_arena_size, output_arena_size, side_arena_sizes) -> bool:
        """Whether in/out fit in place and at least one already-mapped side slot must grow."""
        cur_sides = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        return (len(self._vmm_chunks or ()) >= 2
                and self._input_arena_size >= input_arena_size
                and self._output_arena_size >= output_arena_size
                and any(0 < cur < req for cur, req in zip(cur_sides, side_arena_sizes)))

    def _zero_arenas_whole(self) -> int:
        """Zero every mapped arena slot whole, and every retained placed buffer, and wait -> bytes
        zeroed. A grouped item that follows another on this session runs it before its inputs go
        in, whatever the two layouts: the earlier item's kernel could write any byte of any mapped
        slot, past its own buffers and in slots none of its buffers used, and the later item would
        read those bytes as its slack."""
        to_zero = []
        for slot, chunk in enumerate(getattr(self, "_vmm_chunks", None) or ()):
            if chunk is not None and int(chunk[1]) > 0:
                _h, cap, base = chunk
                to_zero.append((int(base), int(cap), f"slot {slot}"))
        for _key, rec in (getattr(self, "_placed_bufs", None) or {}).items():
            buf, _rsize, rptr, _rplace = rec
            if int(buf.size) > 0:
                to_zero.append((int(rptr), int(buf.size), f"placed {buf.name}"))
        if not to_zero:
            return 0
        from cuda.bindings import driver as cu
        from . import vmm
        vmm.ensure_context()   # this thread may have nothing current, as _zero_new_placed says
        for ptr, nbytes, label in to_zero:
            vmm._check(cu.cuMemsetD8(ptr, 0, nbytes), f"cuMemsetD8({label})")
        vmm.wait_null_stream()
        return sum(nbytes for _ptr, nbytes, _label in to_zero)

    def refresh_inputs(self, input_tensors):
        """Copy the inputs into their bound slots again, without a worker request:
        a replayed tape re-sends requests only, so a kernel that overwrites an
        input would otherwise start later runs from other bytes."""
        if not self._persistent_setup:
            raise RuntimeError("Cannot refresh inputs without prior SETUP")
        input_tensors = list(input_tensors)
        offsets = getattr(self, "_input_offsets", None) or ()
        if len(input_tensors) != len(offsets):
            raise RuntimeError(
                f"refresh_inputs: {len(input_tensors)} inputs, the bound "
                f"layout has {len(offsets)}")
        for i, offset in enumerate(offsets):
            if offset & _WORKER_BUF_PLACED_BIT:
                record = self._placed_bufs.get(("in", i))
                start = 4 + (offset & 0xffffffff) * _WORKER_ARENA_NAME_LEN
                names = getattr(self, "_bound_placed_names", b"")
                bound = names[start:start + _WORKER_ARENA_NAME_LEN]
                if record is None or bound != _pack_names([record[0].name], "placed buffer"):
                    raise RuntimeError("refresh_inputs: placed input changed after the last bind; "
                                       "bind the layout again before refreshing inputs")
        self._sync_input_producers(input_tensors)
        self._replicate_pending = getattr(self, "gpu_count", 1) > 1
        return self._copy_inputs_into_arena(input_tensors, offsets)

    @staticmethod
    def _sync_input_producers(input_tensors):
        """Fence PyTorch's queued writes before the raw driver DtoD copies, or a
        copy can read the previous case's value."""
        devices = {getattr(t, "device", None) for t in input_tensors}
        for device in devices:
            if getattr(device, "type", None) == "cuda":
                torch.cuda.current_stream(device).synchronize()

    def _ensure_persistent_layout(self, input_tensors, out_specs, n,
                                  scratch_mib=None, profile=None):
        self._replicate_pending = getattr(self, "gpu_count", 1) > 1
        total_t0 = time.monotonic()
        with _timed(profile, "vmm_import_s"):  # the profile's first field: the driver bindings' import
            from . import vmm  # noqa: F401
        if scratch_mib is None:
            scratch_mib = self._kernel_scratch_mib
        if profile is not None:
            profile.update(persistent_setup_before=bool(self._persistent_setup), scratch_mib=scratch_mib,
                           input_count=len(input_tensors), output_count=len(out_specs))
        worker_before = self._worker_proc
        plan = self._compute_arena_layout_plan(input_tensors, out_specs)
        (required_input_arena_size, required_output_arena_size,
         input_offsets, input_sizes, output_offsets, output_sizes,
         num_inputs, num_outputs,
         input_required, output_required) = plan
        side_arena_sizes = getattr(plan, "side_arena_sizes", (0, 0, 0, 0))
        side_required = getattr(plan, "side_required", (0, 0, 0, 0))
        required = dict(required_input_arena_size=required_input_arena_size,
                        required_output_arena_size=required_output_arena_size)
        if any(side_arena_sizes):
            required["required_side_arena_sizes"] = side_arena_sizes
        with _timed(profile, "ensure_worker_s"):
            self._ensure_worker(**required)
        if profile is not None:
            profile.update(required)
            if (self._last_worker_spawn_s is not None
                    and self._worker_proc is not worker_before):
                # how long the adopted worker took to start: for a worker from a pool's reserve
                # that start ran before this call, off its path, and ensure_worker_s is the wait
                profile["worker_spawn_s"] = self._last_worker_spawn_s
        if (self._persistent_setup
                and scratch_mib > self._persistent_scratch_mib):
            with _timed(profile, "release_for_scratch_s"):
                self._release_persistent()
            # an unacknowledged RELEASE stopped the worker
            self._ensure_worker(**required)

        cur_sides = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        fits = (self._persistent_setup
                # a side slot allocated for a setup that raised before its append or replace: the
                # bind below would name a slot or size the worker does not map yet
                and not self._pending_append_slots
                and not getattr(self, "_pending_replace_slots", ())
                and input_required <= self._input_arena_size
                and output_required <= self._output_arena_size
                and all(req <= cur for req, cur in zip(side_required, cur_sides)))
        if not fits:
            resize = self._persistent_setup
            # the same test, on the same rounded sizes, that _ensure_vmm_arenas makes below: a
            # RELEASE skipped here while that frees and reallocates would free arenas the worker maps
            can_append = (resize and self._worker_arenas_ready and self._fits_with_appended_sides(
                required_input_arena_size, required_output_arena_size, side_arena_sizes))
            can_replace = (
                resize and self._worker_arenas_ready
                and not can_append
                and self._fits_with_replaced_sides(
                    required_input_arena_size, required_output_arena_size, side_arena_sizes)
                and self._worker_takes_replace())
            t0 = time.monotonic()
            if resize and not (can_append or can_replace):
                self._release_persistent()
                # an unacknowledged RELEASE stopped the worker
                self._ensure_worker(**required)
            release_s = time.monotonic() - t0
            setup_profile = {} if profile is not None else None
            self._setup_persistent(input_tensors, out_specs, n,
                                   scratch_mib=scratch_mib,
                                   profile=setup_profile, plan=plan)
            if profile is not None:
                profile["path"] = "resize_setup" if resize else "setup"
                if resize:
                    profile["release_s"] = round(release_s, 4)
                profile["setup"] = setup_profile
                profile["total_s"] = round(time.monotonic() - total_t0, 4)
            return

        # address reuse and in-place writes: pointer equality cannot skip the refresh
        layout_changed = (
            num_inputs != self._persistent_num_inputs
            or num_outputs != self._persistent_num_outputs
            or input_offsets != self._input_offsets
            or input_sizes != self._input_sizes
            or output_offsets != self._output_offsets
            or output_sizes != self._output_sizes
            # equal placed-slot indices may name different allocations
            or self._pack_placed_names() != self._bound_placed_names)
        with _timed(profile, "input_sync_s"):
            self._sync_input_producers(input_tensors)
        t0 = time.monotonic()
        copied_bytes = self._copy_inputs_into_arena(input_tensors, input_offsets)
        self._persistent_input_ptrs = tuple(t.data_ptr() for t in input_tensors)
        self._slab_placed_meta = dict(getattr(plan, "slab_placed_meta", {}))
        if layout_changed:
            bind_t0 = time.monotonic()
            bind_kw = {"side_arena_sizes": cur_sides} if any(cur_sides) else {}
            self._send_bind_layout(num_inputs, num_outputs, n, scratch_mib, self._input_arena_size,
                                   self._output_arena_size,
                                   (input_offsets, input_sizes, output_offsets, output_sizes),
                                   **bind_kw)
            self._clear_output_cache()
        if profile is not None:
            profile.update(path="reuse_rebind_refresh" if layout_changed else "reuse_refresh",
                           input_refresh_s=round(time.monotonic() - t0, 4), input_bytes=copied_bytes,
                           layout_changed=bool(layout_changed))
            if layout_changed:
                profile["worker_rebind_s"] = round(time.monotonic() - bind_t0, 4)
            profile["total_s"] = round(time.monotonic() - total_t0, 4)


bind_state(_LayoutMixin, "_arena_state", ARENA_STATE_ATTRS)
