"""run_cubin@1's ``page_side`` and ``side_hash`` output seeds, measured on this run's buffers
(kernelbox.pageside, docs/PAGE_SIDE.md)::

    {"fill": "page_side", "buffer": {"output": j} | {"input": j}}
        uint8, one byte per 2 MiB page of the target, 0xFF past it
    {"fill": "side_hash"}
        uint32 n=1: side = page_side[page] ^ (__popc(addr & hash) & 1)

Measured after allocation and before any launch, the bytes become the seed, so every reset
restores them; the result carries a ``page_side`` block, and a refusal fails the item before its
first launch with ``refused``. Anything malformed refuses."""
from __future__ import annotations

import hashlib
from typing import Any, Optional

FILLS = ("page_side", "side_hash")
_PAGE_SIDE_KEYS = frozenset({"fill", "buffer"})
_SIDE_HASH_KEYS = frozenset({"fill"})
# Each calibration buffer: one 16 MiB buffer on each locality domain.
_CAL_BYTES = 16 * 1024 * 1024


def is_fill(seed) -> bool:
    return isinstance(seed, dict) and seed.get("fill") in FILLS


def _spec_dtype(spec: str) -> str:
    for tok in str(spec).split(";"):
        tok = tok.strip()
        if tok.lower().startswith("dtype="):
            return tok.split("=", 1)[1].strip().lower()
        if tok and "=" not in tok:
            return tok.lower()
    return ""


def validate_seed(i: int, seed: dict, n_outputs: int) -> dict:
    """Shape check at normalisation -> a private copy of the seed, which receives the bytes."""
    fill = seed["fill"]
    allowed = _PAGE_SIDE_KEYS if fill == "page_side" else _SIDE_HASH_KEYS
    unknown = sorted(set(seed) - allowed)
    if unknown:
        raise ValueError(
            f"outputs[{i}].seed: {fill} takes only {sorted(allowed)}, not "
            f"{unknown} — an option it cannot honour is refused, never "
            "ignored")
    if fill == "page_side":
        ref = seed.get("buffer")
        if (not isinstance(ref, dict) or len(ref) != 1
                or next(iter(ref)) not in ("output", "input")):
            raise ValueError(
                f"outputs[{i}].seed.buffer must be {{\"output\": j}} or "
                f"{{\"input\": j}}, got {ref!r}")
        kind, j = next(iter(ref.items()))
        if isinstance(j, bool) or not isinstance(j, int) or j < 0:
            raise ValueError(f"outputs[{i}].seed.buffer.{kind} must be a "
                             f"non-negative int, got {j!r}")
        if kind == "output" and (j >= n_outputs or j == i):
            raise ValueError(
                f"outputs[{i}].seed.buffer names output {j}: "
                + ("the table cannot describe itself" if j == i else
                   f"this payload has {n_outputs} outputs"))
    return dict(seed)


def plan(outputs_norm: list, input_specs: list) -> list:
    """``[(i, fill, (kind, j) | None)]`` per table output; refuses a bad or table target."""
    items = []
    tables = set()
    for i, o in enumerate(outputs_norm):
        seed = o.get("seed")
        if is_fill(seed):
            tables.add(i)
            ref = seed.get("buffer")
            items.append((i, seed["fill"],
                          next(iter(ref.items())) if ref else None))
    for i, fill, tgt in items:
        if tgt is None:
            continue
        kind, j = tgt
        if kind == "input" and j >= len(input_specs):
            raise ValueError(f"outputs[{i}].seed.buffer names input {j}: "
                             f"this payload has {len(input_specs)} inputs")
        if kind == "output" and j in tables:
            raise ValueError(f"outputs[{i}].seed.buffer names output {j}, "
                             "which is itself a page_side/side_hash table")
    return items


def refuse_clearing_steps(items: list, plan: dict, payload: dict, *,
                          what: str = "page_side/side_hash table") -> None:
    """A clearing step after the seeds would make a table read all side 0, and which step clears
    is decided at run time: with a table every step must say ``clear_outputs: false``."""
    if not items:
        return
    rows = [("plan.steps", i, st) for i, st in enumerate(
        (plan or {}).get("steps") or [])]
    rows += [("warm_steps", i, st) for i, st in enumerate(
        payload.get("warm_steps") or [])]
    for where, i, st in rows:
        if not isinstance(st, dict):
            continue
        if st.get("clear_outputs") is not False or st.get("poison_clear"):
            raise ValueError(
                f"{where}[{i}] does not say \"clear_outputs\": false: a "
                "step that clears its outputs (step 0, or the first step that "
                "launches, does by default) would zero the measured "
                f"{what} after it was written; set "
                f"\"clear_outputs\": false on {where}[{i}]")


def _nbytes(torch, dt, count) -> int:
    return int(count) * torch.empty(0, dtype=dt).element_size()


def check_layout(torch, items: list, outputs_norm: list, os_, ni) -> list:
    """Dtypes, the side_hash count and page_side length against the resolved buffers."""
    from . import pageside
    out = []
    for i, fill, tgt in items:
        dt, count = os_[i]
        want = "uint8" if fill == "page_side" else "uint32"
        got = _spec_dtype(outputs_norm[i]["spec"])
        if got not in ((want, "u8") if want == "uint8" else (want,)):
            raise ValueError(
                f"outputs[{i}]: a {fill} table is {want}, not {got!r} "
                f"(spec {outputs_norm[i]['spec']!r})")
        if fill == "side_hash":
            if int(count) != 1:
                raise ValueError(f"outputs[{i}]: side_hash is ONE uint32, "
                                 f"not n={count}")
            out.append((i, fill, None, None))
            continue
        kind, j = tgt
        if kind == "output":
            tdt, tcount = os_[j]
            nbytes = _nbytes(torch, tdt, tcount)
        else:
            t = ni[j]
            nbytes = int(t.numel()) * int(t.element_size())
        if nbytes < 1:
            raise ValueError(f"outputs[{i}]: the {kind} {j} it describes "
                             "is empty")
        need = pageside.table_len(nbytes)
        if int(count) != need:
            raise ValueError(
                f"outputs[{i}]: page_side of {kind} {j} ({nbytes} bytes) is "
                f"uint8;n={need} — the most 2 MiB pages {nbytes} bytes can "
                f"touch at any alignment; n={count} was stated")
        out.append((i, fill, tgt, nbytes))
    return out


def _calibration(sm_arch):
    """Side buffers on a GPU with two locality domains -> ``(cal, free, note)``; ``(None, noop,
    note)`` when labels stay relative: a one-domain GPU (``one_side``) or a driver without the CUDA
    13.4 locality API (``no_locality_api``). Each buffer is made in this process on one domain
    (:func:`kernelbox.locality.alloc`), which reads every chunk's domain back from the driver."""
    from rsi_core.arches import locality_capable
    noop = lambda: None                                     # noqa: E731
    if not locality_capable(sm_arch):
        return None, noop, "one locality domain on this arch (one_side)"
    from . import locality
    why = locality.available()
    if why is not None:
        return None, noop, f"{why} ({why.code})"
    got = []

    def free():
        for buf in got:
            try:
                buf.release()
            except Exception:                               # noqa: BLE001
                pass
    try:
        for want in (0, 1):
            buf = locality.alloc(_CAL_BYTES, f"side{want}", f"pscal{want}")
            got.append(buf)
            if buf.side() != want:
                from .pageside import PageSideRefused
                raise PageSideRefused(
                    f"calibration: the driver says the side{want} buffer "
                    f"sits on side {buf.side()!r}")
    except locality.LocalityUnavailable as exc:
        free()
        return None, noop, f"{exc} ({exc.code})"
    except BaseException:
        free()
        raise
    return ({"side0": (got[0].ptr, got[0].size), "side1": (got[1].ptr, got[1].size)},
            free, "calibrated against side0/side1 buffers on the two locality domains")


def buffer_ptr(session, kind: str, j: int) -> int:
    """The parent's device address of buffer ``j``; the worker maps the same 2 MiB phase."""
    from ._worker_proto import _WORKER_BUF_PLACED_BIT, _decode_arena_offset
    if kind == "output":
        off = session._output_offsets[j]
        if off & _WORKER_BUF_PLACED_BIT:
            return int(session._placed_bufs[("out", j)][2])
        slot, byte_off = _decode_arena_offset(off, is_output=True)
        return int(session._vmm_chunks[slot][2] + byte_off)
    off = session._input_offsets[j]
    if off & _WORKER_BUF_PLACED_BIT:
        return int(session._placed_bufs[("in", j)][2])
    slot, byte_off = _decode_arena_offset(off, is_output=False)
    return int(session._vmm_chunks[slot][2] + byte_off)


def resolve(torch, session, payload: dict, checked: list, outputs_norm: list,
            *, gpu: dict, probe=None, ptr_of=None) -> Optional[dict]:
    """Measure and write the tables into their seeds -> the
    ``page_side`` block, before any launch."""
    if not checked:
        return None
    from . import pageside
    ptr_of = ptr_of or (lambda kind, j: buffer_ptr(session, kind, j))
    page_items = [c for c in checked if c[1] == "page_side"]
    targets, seen = [], {}
    for i, _fill, (kind, j), nbytes in page_items:
        key = (kind, j)
        if key not in seen:
            seen[key] = len(targets)
            targets.append((ptr_of(kind, j), nbytes))
    sm_arch = gpu.get("sm_arch")
    cal, free_cal, cal_note = (None, (lambda: None), "no page_side table")
    if page_items:
        cal, free_cal, cal_note = _calibration(sm_arch)
    try:
        total_mem = None
        try:
            total_mem = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:                                   # noqa: BLE001
            pass
        meas = pageside.measure(
            torch, targets=targets, want_hash=True, uuid=gpu.get("uuid"),
            device_name=gpu.get("device_name"), sm_arch=sm_arch,
            total_mem=total_mem, calibration=cal, probe=probe)
    finally:
        free_cal()
    block = dict(meas["provenance"])
    block["calibration_note"] = cal_note
    buffers, hash_outputs = [], []
    hbytes = pageside.hash_bytes(meas["mask"])
    for i, fill, tgt, nbytes in checked:
        seed = outputs_norm[i]["seed"]
        if fill == "side_hash":
            seed["_resolved"] = hbytes
            hash_outputs.append(i)
            continue
        kind, j = tgt
        ti = seen[(kind, j)]
        base = targets[ti][0]
        table = pageside.pad_table(meas["tables"][ti],
                                   pageside.table_len(nbytes))
        seed["_resolved"] = table
        buffers.append({
            "output": i, "target": {kind: j}, "target_bytes": nbytes,
            "pages": pageside.pages_spanned(base, nbytes),
            "table_len": len(table),
            "base_in_page": base & (pageside.PAGE_BYTES - 1),
            "side0_pages": meas["tables"][ti].count(0),
            "side1_pages": meas["tables"][ti].count(1),
            "sha256": hashlib.sha256(table).hexdigest(),
        })
    block["buffers"] = buffers
    block["hash_outputs"] = hash_outputs
    return block


def resolved_bytes(seed: dict, *, nbytes: int, label: str):
    """The measured bytes, or a refusal when they were not measured first."""
    raw = seed.get("_resolved")
    if not isinstance(raw, bytes):
        raise ValueError(
            f"{label}: {seed.get('fill')} was not measured before seeding — "
            "this evaluator path cannot honour it")
    if len(raw) != nbytes:
        raise ValueError(f"{label}: {seed.get('fill')} measured {len(raw)} "
                         f"bytes for a {nbytes}-byte buffer")
    return raw, {"source": seed["fill"],
                 "sha256": hashlib.sha256(raw).hexdigest()}


def attach(result: dict, block: Optional[dict]) -> dict:
    """Attach the block after the run: the tables' chip must be the chip the run reports."""
    if block is None:
        return result
    run_uuid = (result.get("gpu") or {}).get("uuid")
    if run_uuid != block.get("uuid"):
        from .pageside import PageSideRefused
        raise PageSideRefused(
            f"the page_side tables were measured on chip {block.get('uuid')}"
            f" but the run reports chip {run_uuid}: the tables describe "
            "another board's memory")
    result["page_side"] = block
    return result


def refusal_block(exc: BaseException) -> dict:
    return {"kind": "page_side@1", "refused": f"{exc}"}


class refusals:
    """Carries a refusal's ``page_side.refused`` block onto the error envelope."""

    def __enter__(self):
        return self

    def __exit__(self, et, exc, tb):
        if exc is not None and not hasattr(exc, "_kbox_page_side"):
            try:
                exc._kbox_page_side = refusal_block(exc)
            except Exception:                               # noqa: BLE001
                pass
        return False


def carry(exc: BaseException, block: Optional[dict]) -> None:
    """A later failure (a fault, a hang) still says what the kernel was handed."""
    if block is not None and not hasattr(exc, "_kbox_page_side"):
        try:
            exc._kbox_page_side = dict(block, failed_after_measure=True)
        except Exception:                                   # noqa: BLE001
            pass


def resolve_named(torch, session, bufs: list, os_) -> tuple:
    """The ncu_profile@1 / cubin_run form over make_plan buffers ->
    ``(block, {index: padded bytes})``."""
    from .one_off_run import gpu_provenance
    from . import pageside
    names = [b["name"] for b in bufs]
    outputs_norm, checked = [], []
    for i, b in enumerate(bufs):
        f = b["fill"]
        if isinstance(f, dict) and "page_side" in f:
            j = names.index(f["page_side"])
            outputs_norm.append({"seed": {"fill": "page_side",
                                          "buffer": {"output": j}}})
            checked.append((i, "page_side", ("output", j),
                            4 * bufs[j]["dwords"]))
        elif isinstance(f, dict) and f.get("side_hash"):
            outputs_norm.append({"seed": {"fill": "side_hash"}})
            checked.append((i, "side_hash", None, None))
        else:
            outputs_norm.append({})
    block = resolve(torch, session, {}, checked, outputs_norm,
                    gpu=gpu_provenance(torch))
    tables = {}
    for i, _fill, _tgt, _n in checked:
        raw = outputs_norm[i]["seed"]["_resolved"]
        want = 4 * bufs[i]["dwords"]
        if len(raw) > want:
            raise pageside.PageSideRefused(
                f"buffer {names[i]!r}: {len(raw)} table bytes exceed its "
                f"{want} bytes")
        tables[i] = raw + b"\xff" * (want - len(raw))
    for row in block.get("buffers", []):
        i = row.pop("output")
        row["buffer"] = names[i]
        kind, j = next(iter(row.pop("target").items()))
        row["target"] = names[j]
        # The buffer holds whole dwords: digest what it holds.
        row["buffer_bytes"] = len(tables[i])
        row["sha256"] = hashlib.sha256(tables[i]).hexdigest()
    block["hash_outputs"] = [names[i] for i in block.get("hash_outputs", [])]
    return block, tables
