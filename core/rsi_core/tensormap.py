"""A CUtensorMap kernel parameter bound to a named buffer (docs/LAUNCH_PLAN.md 1.7): the plan states
the geometry and the KernelBox worker encodes the descriptor at launch. One module owns the
vocabulary, canonical form, checks and wire form, so every dispatcher agrees. Lists are innermost
first; global_strides in bytes (rank - 1); a missing offset means 0."""
from __future__ import annotations

from typing import Callable, Optional

#: Worker-supported element types -> (CUtensorMapDataType, bytes).
#: test_plan_tensor_map.py pins against _tma._TORCH_DTYPE_TO_TMA.
DTYPES = {"uint8": (0, 1), "float16": (6, 2), "bfloat16": (9, 2),
          "float32": (7, 4), "float64": (8, 8)}
ALIASES = {"u8": "uint8", "f16": "float16", "half": "float16",
           "bf16": "bfloat16", "f32": "float32", "float": "float32",
           "f64": "float64", "double": "float64"}
_FLOATS = ("float16", "bfloat16", "float32", "float64")

_SAME_SIZE = ("a TMA copy moves bytes unchanged, so a same-size type from "
              f"{sorted(DTYPES)} loads the identical tile")
#: spellings refused by name, each with the reason. kernelbox
#: _tma._TORCH_DTYPE_TO_TMA now encodes int32 as INT32 and int8 as UINT8, but
#: workers deployed before that fix encode them wrong, and no server capability
#: marks a fixed worker yet (the way run_cubin_tma_offset marks the offset
#: key), so both stay refused until one does.
_REFUSED = {
    **{k: ("older KernelBox workers encode torch.int32 as CUtensorMapDataType "
           "4 (UINT64, an 8-byte element), and no server capability marks a "
           "fixed worker yet, so the map could be wrong; state it as float32: "
           + _SAME_SIZE)
       for k in ("int32", "uint32", "int", "i32", "u32")},
    **{k: ("older KernelBox workers encode torch.int8 as CUtensorMapDataType "
           "12 (TFLOAT32_FTZ, a 4-byte element), and no server capability "
           "marks a fixed worker yet, so the map could be wrong; state it as "
           "uint8: " + _SAME_SIZE)
       for k in ("int8", "i8")},
    **{k: ("the worker's tensor-map encoder has no such type; " + _SAME_SIZE)
       for k in ("int16", "uint16", "i16", "u16", "int64", "uint64", "i64",
                 "u64", "long", "bool")},
    **{k: ("the worker's tensor-map encoder has no sub-byte or TF32 type. "
           "16U4_ALIGN8B keeps fp4 packed in shared memory, so its tile is "
           "byte-identical to a uint8 map whose inner dimension is counted "
           "in BYTES (256 fp4 = 128 bytes); the ALIGN16B and 16U6 types "
           "expand in shared memory and have no uint8 equivalent")
       for k in ("16u4_align8b", "16u4_align16b", "16u6_align16b",
                 "tfloat32", "tfloat32_ftz", "float32_ftz")},
}
SWIZZLE = {"none": 0, "32b": 1, "64b": 2, "128b": 3}
_SWIZZLE_SPAN = {"32b": 32, "64b": 64, "128b": 128}
L2_PROMOTION = {"none": 0, "64b": 1, "128b": 2, "256b": 3}
OOB_FILL = {"none": 0, "nan_request_zero_fma": 1}
#: Interleaving changes the reach formula; refuse maps we cannot bound.
INTERLEAVE = {"none": 0}

#: a binding's closed key set (the plan form)
KEYS = ("tensor_map", "dtype", "global_dim", "global_strides", "box_dim",
        "element_strides", "interleave", "swizzle", "l2_promotion",
        "oob_fill", "offset")
#: the canonical form's key set
CANON_KEYS = ("buffer",) + KEYS[1:]
#: a canonical map resolved before ``offset`` existed (it means offset 0)
_LEGACY_CANON_KEYS = frozenset(CANON_KEYS) - {"offset"}
#: Non-interleaved globalAddress alignment (cuda.h). Worker allocations
#: meet it; base_offset + map offset must preserve it.
ADDRESS_ALIGN = 16
#: the KernelBox capability a map at a nonzero offset needs: an older worker
#: ignores the key and would encode at the buffer's base
OFFSET_CAPABILITY = "run_cubin_tma_offset"

MAX_RANK = 5
MAX_BOX = 256
MAX_ELEMENT_STRIDE = 8
MAX_GLOBAL_DIM = 1 << 32
MAX_GLOBAL_STRIDE = 1 << 40
#: the kernelParams launch path a tensor map forces caps the parameter count
#: (WORKER_MAX_KERNEL_PARAMS, kernelbox tools/kbox_protocol.h)
MAX_KERNEL_PARAMS = 64


class TensorMapError(ValueError):
    """A binding that cannot be encoded as stated (the message says why)."""


def is_tensor_map_type(base: str) -> bool:
    """Is this canonical base type spelling a CUtensorMap?"""
    b = " ".join(str(base).split())
    for pfx in ("struct ", "const "):
        if b.startswith(pfx):
            b = b[len(pfx):]
    return b in ("CUtensorMap", "CUtensorMap_st")


def element_bytes(dtype: str) -> int:
    return DTYPES[dtype][1]


def dtype_name(v, what: str) -> str:
    """A dtype spelling -> its canonical name, or TensorMapError."""
    if not isinstance(v, str) or not v:
        raise TensorMapError(f"{what}.dtype must be a type name, one of "
                             f"{sorted(DTYPES)}")
    k = v.strip().lower()
    if k.startswith("cu_tensor_map_data_type_"):
        k = k[len("cu_tensor_map_data_type_"):]
    k = ALIASES.get(k, k)
    if k in DTYPES:
        return k
    why = _REFUSED.get(k)
    if why is not None:
        raise TensorMapError(f"{what}.dtype {v!r}: {why}")
    raise TensorMapError(f"{what}.dtype {v!r} is not a tensor-map type the "
                         f"worker encodes — pick from {sorted(DTYPES)}")


def _enum(v, table: dict, what: str, key: str) -> str:
    if isinstance(v, str) and v.strip().lower() in table:
        return v.strip().lower()
    extra = ""
    if key == "interleave":
        extra = (" (an interleaved map is not supported: its reach into "
                 "global memory cannot be bounded against the buffer)")
    raise TensorMapError(f"{what}.{key} {v!r}: pick from {sorted(table)}"
                         + extra)


def _int_list(v, what: str, key: str, eval_int: Optional[Callable]) -> list:
    if not isinstance(v, (list, tuple)) or not v:
        raise TensorMapError(f"{what}.{key} must be a non-empty list of "
                             "ints (innermost dimension first)")
    out = []
    for i, x in enumerate(v):
        if isinstance(x, str) and eval_int is not None:
            try:
                x = eval_int(x)
            except ValueError as e:
                raise TensorMapError(f"{what}.{key}[{i}]: {e}") from e
        if isinstance(x, bool) or not isinstance(x, int):
            try:                                   # numpy integers
                import numbers
                if isinstance(x, numbers.Integral) and not isinstance(x, bool):
                    x = int(x)
            except Exception:
                pass
        if isinstance(x, bool) or not isinstance(x, int):
            raise TensorMapError(f"{what}.{key}[{i}] must be an int"
                                 + (" or a dims expression" if eval_int
                                    else "") + f", got {x!r}")
        out.append(int(x))
    return out


def normalize(binding: dict, what: str,
              eval_int: Optional[Callable] = None) -> dict:
    """A plan binding (or a canonical dict) -> the canonical form; types and vocabulary only."""
    if not isinstance(binding, dict):
        raise TensorMapError(f"{what} must be a table "
                             "{ tensor_map = <buffer>, dtype, global_dim, "
                             "box_dim, ... }")
    src = dict(binding)
    if "buffer" in src and "tensor_map" not in src:
        src["tensor_map"] = src.pop("buffer")          # the canonical form
    unknown = sorted(set(src) - set(KEYS))
    if unknown:
        raise TensorMapError(f"{what}: unknown tensor-map key(s) "
                             + ", ".join(repr(k) for k in unknown)
                             + f" — a tensor map takes {list(KEYS)}")
    buf = src.get("tensor_map")
    if not isinstance(buf, str) or not buf:
        raise TensorMapError(f"{what}.tensor_map must name the buffer the "
                             "map reads: a [buffers] entry or a pointer "
                             "parameter")
    for k in ("dtype", "global_dim", "box_dim"):
        if k not in src:
            raise TensorMapError(f"{what}: needs {k!r} (a tensor map takes "
                                 "tensor_map, dtype, global_dim, box_dim; "
                                 "global_strides, element_strides, "
                                 "interleave, swizzle, l2_promotion and "
                                 "oob_fill are optional)")
    dt = dtype_name(src["dtype"], what)
    gd = _int_list(src["global_dim"], what, "global_dim", eval_int)
    rank = len(gd)
    if not 1 <= rank <= MAX_RANK:
        raise TensorMapError(f"{what}: rank {rank} — a tensor map has 1.."
                             f"{MAX_RANK} dimensions")
    es = element_bytes(dt)
    if src.get("global_strides") is not None:
        gs = ([] if rank == 1 and src["global_strides"] in ([], ())
              else _int_list(src["global_strides"], what, "global_strides",
                             eval_int))
    else:
        # packed: each stride is the previous dimension's full extent
        gs, acc = [], es
        for d in gd[:-1]:
            acc *= d
            gs.append(acc)
    box = _int_list(src["box_dim"], what, "box_dim", eval_int)
    est = (_int_list(src["element_strides"], what, "element_strides",
                     eval_int)
           if src.get("element_strides") is not None else [1] * rank)
    off = 0
    if "offset" in src:
        # A stated offset of None refuses; treating it as zero misaddresses.
        try:
            off = _int_list([src["offset"]], what, "offset", eval_int)[0]
        except TensorMapError as e:
            raise TensorMapError(str(e).replace(f"{what}.offset[0]",
                                                f"{what}.offset")) from e
    if off < 0:
        raise TensorMapError(f"{what}.offset = {off}: the byte offset of the "
                             "tensor inside its buffer must be >= 0")
    return {"buffer": buf, "dtype": dt, "global_dim": gd,
            "global_strides": gs, "box_dim": box, "element_strides": est,
            "interleave": _enum(src.get("interleave", "none"), INTERLEAVE,
                                what, "interleave"),
            "swizzle": _enum(src.get("swizzle", "none"), SWIZZLE, what,
                             "swizzle"),
            "l2_promotion": _enum(src.get("l2_promotion", "none"),
                                  L2_PROMOTION, what, "l2_promotion"),
            "oob_fill": _enum(src.get("oob_fill", "none"), OOB_FILL, what,
                              "oob_fill"),
            "offset": off}


def extent_bytes(tm: dict) -> int:
    """How far past its own start the map can reach, in bytes; TMA masks accesses outside the
    global dims."""
    es = element_bytes(tm["dtype"])
    gd, gs = tm["global_dim"], tm["global_strides"]
    return es * gd[0] + sum((d - 1) * s for d, s in zip(gd[1:], gs))


def check(tm: dict, buffer_bytes: Optional[int], what: str,
          base_offset: int = 0) -> None:
    """The cuTensorMapEncodeTiled rules, plus the one the driver cannot check: the map must stay
    inside its buffer (buffer_bytes None skips that). Raises TensorMapError."""
    if not isinstance(tm, dict) or set(tm) not in (set(CANON_KEYS),
                                                   set(_LEGACY_CANON_KEYS)):
        raise TensorMapError(f"{what}: not a canonical tensor map "
                             f"(keys {sorted(CANON_KEYS)})")
    tm = normalize(tm, what)                    # types, vocabulary
    gd, gs, box, est = (tm["global_dim"], tm["global_strides"],
                        tm["box_dim"], tm["element_strides"])
    rank = len(gd)
    es = element_bytes(tm["dtype"])
    if len(gs) != rank - 1:
        raise TensorMapError(f"{what}.global_strides has {len(gs)} entries; "
                             f"a rank-{rank} map takes {rank - 1} (bytes, "
                             "dimension 1 onward)")
    for key, v in (("box_dim", box), ("element_strides", est)):
        if len(v) != rank:
            raise TensorMapError(f"{what}.{key} has {len(v)} entries; the "
                                 f"map has rank {rank}")
    for i, d in enumerate(gd):
        if not 1 <= d <= MAX_GLOBAL_DIM:
            raise TensorMapError(f"{what}.global_dim[{i}] = {d}: must be "
                                 f"1..2^32")
    for i, s in enumerate(gs):
        if not 1 <= s < MAX_GLOBAL_STRIDE or s % 16:
            raise TensorMapError(f"{what}.global_strides[{i}] = {s}: must be "
                                 "a multiple of 16 bytes below 2^40")
    for i, b in enumerate(box):
        # a box larger than the tensor is legal: the part outside the
        # global dims is the OOB fill (a grouped GEMM's short last tile)
        if not 1 <= b <= MAX_BOX:
            raise TensorMapError(f"{what}.box_dim[{i}] = {b}: must be "
                                 f"1..{MAX_BOX}")
    for i, e in enumerate(est):
        if not 1 <= e <= MAX_ELEMENT_STRIDE:
            raise TensorMapError(f"{what}.element_strides[{i}] = {e}: must "
                                 f"be 1..{MAX_ELEMENT_STRIDE}")
    inner = box[0] * es
    if inner % 16:
        raise TensorMapError(f"{what}: the box's inner row is {box[0]} x "
                             f"{es} = {inner} bytes; a non-interleaved map "
                             "needs a multiple of 16")
    span = _SWIZZLE_SPAN.get(tm["swizzle"])
    if span is not None and inner > span:
        raise TensorMapError(f"{what}: the box's inner row is {inner} bytes, "
                             f"wider than the {tm['swizzle']} swizzle span "
                             f"({span} bytes)")
    if tm["oob_fill"] != "none" and tm["dtype"] not in _FLOATS:
        raise TensorMapError(f"{what}.oob_fill {tm['oob_fill']!r} needs a "
                             f"floating-point dtype ({list(_FLOATS)})")
    off = tm["offset"]
    start = int(base_offset) + off
    if start % ADDRESS_ALIGN:
        where = (f"offset {off}" if not base_offset else
                 f"the buffer's own offset {base_offset} in its pack group "
                 f"+ the map's offset {off} = {start}")
        raise TensorMapError(f"{what}: {where} is not a multiple of "
                             f"{ADDRESS_ALIGN} — cuTensorMapEncodeTiled "
                             f"needs a {ADDRESS_ALIGN}-byte aligned global "
                             "address")
    if buffer_bytes is not None:
        reach = extent_bytes(tm)
        if off + reach > buffer_bytes:
            at = f"{off} + {reach} = {off + reach}" if off else f"{reach}"
            raise TensorMapError(
                f"{what}: the map reaches {at} bytes past the start of "
                f"buffer {tm['buffer']!r}, which holds {buffer_bytes} — TMA "
                "would read (or write) past the buffer. Reach = offset + "
                "element bytes x global_dim[0] + sum((global_dim[i] - 1) x "
                "global_strides[i - 1])")


def wire(tm: dict, kind: str, index: int, base_offset: int = 0) -> dict:
    """The canonical form -> kernelbox's {"tma_desc": ...} parameter. The offset key is omitted at
    0, so a map at a buffer's base keeps the wire form every worker reads."""
    d = {"kind": kind, "index": int(index), "dtype": tm["dtype"],
         "shape": list(tm["global_dim"]), "box_shape": list(tm["box_dim"]),
         "elem_strides": list(tm["element_strides"]),
         "interleave": INTERLEAVE[tm["interleave"]],
         "swizzle": SWIZZLE[tm["swizzle"]],
         "l2_promo": L2_PROMOTION[tm["l2_promotion"]],
         "oob_fill": OOB_FILL[tm["oob_fill"]]}
    if len(tm["global_dim"]) > 1:
        # rank 1 has no stride; the worker then supplies the one entry the
        # driver binding wants and the driver ignores it
        d["strides"] = list(tm["global_strides"])
    off = int(base_offset) + int(tm.get("offset") or 0)
    if off:
        d["offset"] = off
    return {"tma_desc": d}


def wire_offset(param) -> int:
    """A wire parameter's tensor-map offset (0 for anything else): nonzero means the run needs
    :data:`OFFSET_CAPABILITY`."""
    if isinstance(param, dict) and isinstance(param.get("tma_desc"), dict):
        return int(param["tma_desc"].get("offset") or 0)
    return 0


def describe(tm: dict) -> str:
    """One line for a preview or a note."""
    return (f"{tm['dtype']} {tm['global_dim']} box {tm['box_dim']} over "
            f"{tm['buffer']!r}"
            + (f" at byte {tm['offset']}" if tm.get("offset") else "")
            + (f", swizzle {tm['swizzle']}" if tm["swizzle"] != "none"
               else ""))
