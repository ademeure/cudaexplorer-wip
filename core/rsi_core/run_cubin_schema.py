"""Canonical schema constants and pure structural validators for ``run_cubin@1``.

Standard library only (Python >= 3.11).
"""
from __future__ import annotations

import base64
import json
import re
from typing import AbstractSet, Any, Callable, Mapping, Optional

__all__ = [
    "SCHEMA_KIND",
    "EXEC_ITEM_KEYS",
    "BATCH_ONLY_ITEM_KEYS",
    "ITEM_CORE_KEYS",
    "MCP_ITEM_KEYS",
    "WORKER_PAYLOAD_KEYS",
    "OUTPUT_ROLES",
    "RETURN_KEYS",
    "PLAN_MAX_STEPS",
    "PLAN_MAX_PARAMS",
    "PLAN_MAX_KERNEL_PARAMS",
    "MAX_RUN_OUTPUTS",
    "MAX_INPUTS",
    "MAX_CUBIN_BYTES",
    "MAX_PLAN_BYTES",
    "MAX_PLAN_CONSTANTS",
    "MAX_DEFINES",
    "MAX_DEFINE_VALUE_LEN",
    "MAX_BATCH_CUBINS",
    "MAX_RUN_BATCH_ITEMS",
    "CUDA_SYMBOL_RE",
    "DEFINE_NAME_RE",
    "SHA256_HEX_RE",
    "check_item_keys",
    "validate_plan_structure",
    "validate_exec_side",
    "validate_cubin_ref",
    "validate_defines",
    "check_exec_side_l2",
    "validate_item_core",
    "ARTIFACT_KIND",
    "ARTIFACT_SHARD_BYTES",
    "ARTIFACT_MANIFEST_MAX_BYTES",
    "artifact_manifest",
    "parse_artifact_manifest",
]

SCHEMA_KIND = "run_cubin@1"

EXEC_ITEM_KEYS = frozenset({
    "exec_side",
    "exec_supplemental",
    "exec_sm_count",
    "exec_coschedule",
})

BATCH_ONLY_ITEM_KEYS = frozenset({
    "share_identical_cubins",
    "own_session",
})

ITEM_CORE_KEYS = frozenset({
    "plan",
    "outputs",
    "cubins",
    "kernel_source",
    "func_names",
    "inputs",
    "n",
    "seed",
    "defines",
    "kernel_scratch_mib",
    "eval_timeout_s",
    "benchmark",
    "per_step_dispatch",
    "cooperative",
    "numscope",
    "sanitizer",
    "share_identical_cubins",
    "own_session",
    "repeat",
    "background_stop",
    "salvage",
    "return_compiled",
    "l2_start",
    "warm_steps",
    "coredump",
    "math",
    "per_gpu_readback",
    "launch_attrs",
    *EXEC_ITEM_KEYS,
})

# "posture" is tolerated for old KernelScope clients, and it never reaches the payload.
MCP_ITEM_KEYS = ITEM_CORE_KEYS | frozenset({"posture"})
# The last two are the MCP boundary's alone: it writes them for an operator's raised limits, and it
# refuses them in a caller's item, because they are not in MCP_ITEM_KEYS.
WORKER_PAYLOAD_KEYS = ITEM_CORE_KEYS | frozenset({
    "kind", "cubins_b64", "kernel_cache_refs", "eval_timeout_max_s", "max_output_bytes"})

OUTPUT_ROLES = ("input", "output", "probe")
RETURN_KEYS = frozenset({
    "mode",
    "max_bytes",
    "hash",
    "layout",
    "header_bytes",
    "record_bytes",
    "head_bytes",
    "inline_up_to",
    "offset",
})
RETURN_MODES = ("inline", "full", "none", "volume", "head")

PLAN_MAX_STEPS = 256
PLAN_MAX_PARAMS = 256
PLAN_MAX_KERNEL_PARAMS = 64
MAX_RUN_OUTPUTS = 32
MAX_INPUTS = 32
MAX_CUBIN_BYTES = 10 * 1024 * 1024
MAX_PLAN_BYTES = 256 * 1024        # the plan serialized as JSON
MAX_PLAN_CONSTANTS = 64
MAX_DEFINES = 64
MAX_DEFINE_VALUE_LEN = 256
# The most cubins one item may carry. It is not a count of a batch's items, which is
# MAX_RUN_BATCH_ITEMS.
MAX_BATCH_CUBINS = 32
MAX_RUN_BATCH_ITEMS = 64

CUDA_SYMBOL_RE = re.compile(r"^[A-Za-z_$.][A-Za-z0-9_$.]{0,4095}$")
DEFINE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _got(value: Any) -> str:
    if isinstance(value, (str, list, dict)) and not value:
        return {str: "an empty string", list: "an empty list",
                dict: "an empty object"}[type(value)]
    return type(value).__name__


def _echo(value: Any, limit: int = 80) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... ({len(text)} characters)"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_item_keys(item: Any, *,
                    allowed: AbstractSet[str] = ITEM_CORE_KEYS,
                    label: str = "item",
                    error_message: Optional[Callable[[str, list[str]], str]] = None) -> None:
    """Ensure ``item`` is a dict whose keys are all in ``allowed``."""
    if not isinstance(item, dict):
        raise ValueError(
            f"{label} must be a dict (one run_cubin item: plan, outputs and "
            f"cubins or kernel_source), got {_got(item)}")
    unknown = sorted(k for k in item if k not in allowed)
    if unknown:
        if error_message is not None:
            raise ValueError(error_message(label, unknown))
        raise ValueError(
            f"{label}: unknown keys {unknown}; allowed keys are {sorted(allowed)}")


def validate_plan_structure(plan: Any, *,
                            label: str = "plan",
                            max_bytes: Optional[int] = MAX_PLAN_BYTES,
                            max_steps: int = PLAN_MAX_STEPS,
                            max_params: int = PLAN_MAX_PARAMS,
                            max_constants: Optional[int] = MAX_PLAN_CONSTANTS) -> None:
    """Validate structural size and count bounds on a launch ``plan`` dict.

    A ``max_bytes`` or ``max_constants`` of None skips that check. The worker passes None for
    both, because it never enforced a plan byte cap, and it refuses too many constants later
    with its own sentence. None for ``max_bytes`` also skips the plan's JSON serialization."""
    if not isinstance(plan, dict):
        raise ValueError(
            f"{label} must be a dict, got {type(plan).__name__}. "
            "Expected shape: {'steps': [{'kernel': 0, 'params': "
            "[{'ptr': 'input', 'idx': 0}, {'scalar': 'uint32', "
            "'value': 1024}]}]}")
    if max_bytes is not None:
        try:
            plan_bytes = len(json.dumps(plan, default=str).encode("utf-8"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"{label} is not JSON-serializable: {exc}") from exc
        if plan_bytes > max_bytes:
            raise ValueError(
                f"{label} too large: {plan_bytes} bytes as JSON "
                f"(max {max_bytes} bytes = {max_bytes // 1024} KiB); pass bulk data as "
                "inputs or output seeds, not inside the plan")
    constants = plan.get("constants")
    if max_constants is not None and isinstance(constants, dict) \
            and len(constants) > max_constants:
        raise ValueError(
            f"{label}.constants too many: {len(constants)} > max "
            f"{max_constants} named constants")
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return
    if len(steps) == 0:
        raise ValueError(f"{label} must have a non-empty 'steps' list")
    if len(steps) > max_steps:
        raise ValueError(
            f"{label}.steps too long: {len(steps)} > max {max_steps} steps per plan")
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        params = step.get("params")
        if isinstance(params, list) and len(params) > max_params:
            raise ValueError(
                f"{label}.steps[{i}].params too long: "
                f"{len(params)} > max {max_params} params per step")


def validate_exec_side(item: Mapping[str, Any], *, label: str = "item") -> dict[str, Any]:
    """``exec_side`` (0, 1 or "any"), ``exec_supplemental``, ``exec_sm_count`` and
    ``exec_coschedule`` -> their payload keys, or {}. The counts follow cuDevSmResourceSplit's
    rules (cuda.h 13.5): smCount even and at least 2, coscheduledSmCount even and at most 32,
    smCount a multiple of it. Whether the GPU has two locality domains, the driver the
    supplemental SMs and "any" need, and whether the domain has the SMs asked for is answered
    where the worker starts (kernelbox.locality.domain_sm_count)."""
    side, supplemental = item.get("exec_side"), item.get("exec_supplemental")
    counts = {k: item.get(k) for k in ("exec_sm_count", "exec_coschedule")
              if item.get(k) is not None}
    if side is None:
        if supplemental is not None and supplemental is not False:
            raise ValueError(f"{label}.exec_supplemental needs exec_side (0, 1 or \"any\")")
        if counts:
            raise ValueError(f"{label}.{next(iter(counts))} needs exec_side (0, 1 or \"any\")")
        return {}
    if isinstance(side, bool) or side not in (0, 1, "any"):
        raise ValueError(
            f"{label}.exec_side must be 0 or 1, the locality domain (one die of a "
            f"B200 or B300) whose SMs run the item, or \"any\" for every domain's "
            f"guaranteed SMs, got {_echo(side)}")
    if supplemental is not None and not isinstance(supplemental, bool):
        raise ValueError(
            f"{label}.exec_supplemental must be true or false, got {_echo(supplemental)}")
    if side == "any" and supplemental:
        raise ValueError(
            f"{label}: exec_side \"any\" takes every domain's guaranteed SMs, and "
            "exec_supplemental adds one domain's extras: drop exec_supplemental, or "
            "name the domain (exec_any_supplemental)")
    for key, value in counts.items():
        if not _is_int(value) or value < 2 or value % 2 or (key == "exec_coschedule" and value > 32):
            raise ValueError(
                f"{label}.{key} must be an even count of SMs, at least 2"
                f"{' and at most 32' if key == 'exec_coschedule' else ''}, as "
                f"cuDevSmResourceSplit takes it, got {_echo(value)} ({key})")
    n, co = counts.get("exec_sm_count"), counts.get("exec_coschedule")
    if n and co and n % co:
        raise ValueError(
            f"{label}.exec_sm_count {n} is not a multiple of exec_coschedule {co}, "
            "which cuDevSmResourceSplit needs (exec_coschedule)")
    out: dict[str, Any] = {"exec_side": side}
    if supplemental:
        out["exec_supplemental"] = True
    out.update(counts)
    return out


def check_exec_side_l2(exec_keys: Mapping[str, Any], launch_attrs: Any, *,
                       label: str = "item") -> None:
    """Refuse ``exec_side`` together with an L2 window or set-aside in ``launch_attrs``.

    ``exec_keys`` is what validate_exec_side returned, or a payload holding its keys. A key whose
    value is None asks for nothing, so ``{"l2_window": None}`` passes. That is the same answer
    the MCP validator gets from the normalized launch attributes (kernelbox._launch_attrs.normalize
    drops a None field), so raw and normalized launch attributes give one answer."""
    if "exec_side" not in exec_keys or not isinstance(launch_attrs, dict):
        return
    if launch_attrs.get("l2_window") is not None \
            or launch_attrs.get("l2_persist_bytes") is not None:
        raise ValueError(f"{label}: exec_side with an L2 window or set-aside (launch_attrs) is "
                         "refused for now: the persisting L2 on one domain's green context is "
                         "unproven on silicon (exec_side_l2)")


def validate_cubin_ref(ref: Any, *, where: str = "cubin") -> None:
    """Validate a staged or inline-compressed cubin reference dictionary."""
    if not isinstance(ref, dict):
        raise ValueError(f"{where} must be a dict, got {_got(ref)}")
    keys = set(ref)
    if keys == {"sha256"}:
        raise ValueError(
            f"{where}: a cubin named by its sha256 alone is not accepted; send the cubin as "
            "base64, {'data_z64', 'sha256'} or a staged {'file', 'sha256'} reference")
    if keys == {"data_z64", "sha256"}:
        sha = ref.get("sha256")
        if not isinstance(sha, str) or not SHA256_HEX_RE.fullmatch(sha.lower()):
            raise ValueError(
                f"{where}.sha256 must be 64 hex characters (the sha256 of "
                f"the raw cubin bytes), got {_echo(sha)}")
        z = ref.get("data_z64")
        if not isinstance(z, str) or not z:
            raise ValueError(f"{where}.data_z64 must be a non-empty base64 string")
        if len(z) > MAX_CUBIN_BYTES * 2:
            raise ValueError(
                f"{where}.data_z64 is {len(z)} chars (max "
                f"{MAX_CUBIN_BYTES * 2} — compression must not be a way "
                "around the cubin byte cap)")
        try:
            base64.b64decode(z, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}.data_z64 is not valid base64") from exc
        return
    if keys != {"file", "sha256"}:
        raise ValueError(
            f"{where}: a cubin reference must have exactly the keys "
            "{'file', 'sha256'} (or {'data_z64', 'sha256'} for an inline "
            "compressed cubin), got " + repr(sorted(ref)))
    sha = ref.get("sha256")
    if not isinstance(sha, str) or not SHA256_HEX_RE.fullmatch(sha.lower()):
        raise ValueError(
            f"{where}.sha256 must be 64 hex characters (the sha256 of the "
            f"cubin bytes), got {_echo(sha)}")
    want_path = f"staging/blob-{sha.lower()}.bin"
    # or a shared copy of that blob, which KernelBox's share_blob names
    shared = re.fullmatch(r"staging/share-[0-9a-f]{32}/(blob-[0-9a-f]{64}\.bin)",
                          ref.get("file") or "") if isinstance(ref.get("file"), str) else None
    if ref.get("file") != want_path and not (shared and f"staging/{shared.group(1)}" == want_path):
        raise ValueError(
            f"{where}.file must be {want_path!r} (derived from sha256) or a shared "
            f"copy of it as share_blob gave it, got {ref.get('file')!r}")


# An artifact (KernelScope's put_artifact, KernelBox's {"artifact": <sha256>} output seed): a weight
# staged once as shards, each a staged blob of at most ARTIFACT_SHARD_BYTES (KernelBox's per-blob cap),
# and a manifest, itself a staged blob, that lists them in order. The manifest's sha256 is the
# artifact's handle, so the handle pins every shard's bytes.
ARTIFACT_KIND = "kbox-artifact@1"
ARTIFACT_SHARD_BYTES = 256 * 1024 * 1024
ARTIFACT_MANIFEST_MAX_BYTES = 64 * 1024
_ARTIFACT_MAX_SHARDS = 256
_ARTIFACT_KEYS = frozenset({"kind", "bytes", "shards", "elem"})


def artifact_manifest(shards: list, *, elem: Optional[str] = None) -> bytes:
    """The manifest of the shards ``[(sha256, nbytes), ...]``, in order, and the element type their
    bytes hold (``elem``, optional), as canonical JSON: the same shards give the same bytes, so the
    same handle."""
    doc: dict[str, Any] = {"kind": ARTIFACT_KIND, "bytes": sum(n for _sha, n in shards),
                           "shards": [{"sha256": sha, "bytes": n} for sha, n in shards]}
    if elem is not None:
        doc["elem"] = elem
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("ascii")
    parse_artifact_manifest(raw)
    return raw


def parse_artifact_manifest(raw: bytes, *, where: str = "artifact") -> dict[str, Any]:
    """The manifest in ``raw`` -> ``{"bytes", "shards": [{"sha256", "bytes"}], "elem"}`` (elem None
    when it names none), or ValueError saying what is wrong. Every shard but the last is exactly
    ARTIFACT_SHARD_BYTES, so one weight has one manifest, and no shard is listed twice, so a bind
    reads no more bytes than are staged."""
    if len(raw) > ARTIFACT_MANIFEST_MAX_BYTES:
        raise ValueError(f"{where}: its manifest is {len(raw)} bytes, more than an artifact's "
                         f"{ARTIFACT_MANIFEST_MAX_BYTES}: it is not an artifact's manifest")
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):        # a UnicodeDecodeError is a ValueError
        doc = None
    if not isinstance(doc, dict) or doc.get("kind") != ARTIFACT_KIND or set(doc) - _ARTIFACT_KEYS:
        raise ValueError(f"{where}: the staged blob it names is not an artifact's manifest "
                         f"({ARTIFACT_KIND}); name the handle put_artifact gave")
    shards, total, elem = doc.get("shards"), doc.get("bytes"), doc.get("elem")
    if not isinstance(shards, list) or not 1 <= len(shards) <= _ARTIFACT_MAX_SHARDS:
        raise ValueError(f"{where}: the manifest's shards must be a list of 1 to "
                         f"{_ARTIFACT_MAX_SHARDS}")
    out = []
    for i, s in enumerate(shards):
        last = i == len(shards) - 1
        if not (isinstance(s, dict) and set(s) == {"sha256", "bytes"}
                and isinstance(s["sha256"], str) and SHA256_HEX_RE.fullmatch(s["sha256"])
                and _is_int(s["bytes"]) and 1 <= s["bytes"] <= ARTIFACT_SHARD_BYTES
                and (last or s["bytes"] == ARTIFACT_SHARD_BYTES)):
            raise ValueError(f"{where}: the manifest's shards[{i}] must be {{sha256: 64 lowercase "
                             f"hex, bytes: {ARTIFACT_SHARD_BYTES} (1 to that for the last)}}")
        if any(s["sha256"] == t["sha256"] for t in out):
            raise ValueError(f"{where}: the manifest's shards[{i}] repeats an earlier shard: an "
                             "artifact lists each shard once")
        out.append({"sha256": s["sha256"], "bytes": s["bytes"]})
    if not _is_int(total) or total != sum(s["bytes"] for s in out):
        raise ValueError(f"{where}: the manifest's bytes must be its shards' sum")
    if elem is not None and not (isinstance(elem, str) and 1 <= len(elem) <= 16):
        raise ValueError(f"{where}: the manifest's elem must be an element type's short name")
    return {"bytes": total, "shards": out, "elem": elem}


def _validate_one_define_map(raw: Any, item_label: str) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            f"{item_label} must be an object of NAME -> value or null, got {_got(raw)}")
    if len(raw) > MAX_DEFINES:
        raise ValueError(
            f"{item_label} has too many entries: {len(raw)} (max {MAX_DEFINES} defines per kernel)")
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not DEFINE_NAME_RE.fullmatch(key):
            raise ValueError(
                f"{item_label} key {key!r} is not a valid C macro name "
                "(letters, digits and _, not starting with a digit, at most 64 characters)")
        if isinstance(val, str):
            if len(val) > MAX_DEFINE_VALUE_LEN:
                raise ValueError(
                    f"{item_label}.{key} string too long: {len(val)} "
                    f"characters (max {MAX_DEFINE_VALUE_LEN})")
            out[key] = val
        elif isinstance(val, (bool, int, float)):
            out[key] = val
        else:
            raise ValueError(
                f"{item_label}.{key} must be str, int, float, or bool, got {_got(val)}")
    return out


def validate_defines(value: Any, *, kernel_count: int, label: str = "defines") -> Any:
    """Validate and normalize ``defines`` (dict or per-kernel list of dicts/null)."""
    if value is None:
        return None
    if isinstance(value, dict):
        return _validate_one_define_map(value, label)
    if isinstance(value, list):
        if len(value) != kernel_count:
            raise ValueError(
                f"{label} list length mismatch: expected {kernel_count} "
                "(one per kernel_source entry; identical entries count separately), "
                f"got {len(value)}")
        return [_validate_one_define_map(item, f"{label}[{i}]") for i, item in enumerate(value)]
    raise ValueError(
        f"{label} must be an object, list[object|null], or null, got "
        f'{_got(value)}; e.g. {{"N": 128}} acts as #define N 128')


def _validate_outputs_core(outputs: Any, *, label: str) -> None:
    if not isinstance(outputs, list) or not outputs:
        raise ValueError(f"{label}.outputs must be a non-empty list, got {_got(outputs)}")
    if len(outputs) > MAX_RUN_OUTPUTS:
        raise ValueError(
            f"{label}.outputs too long: {len(outputs)} > {MAX_RUN_OUTPUTS} outputs per item")
    for i, entry in enumerate(outputs):
        if isinstance(entry, str):
            if not entry:
                raise ValueError(f"{label}.outputs[{i}] must be a non-empty spec string")
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("spec"), str) or not entry["spec"]:
            raise ValueError(
                f"{label}.outputs[{i}] must be a spec string or a dict with non-empty 'spec'")
        role = entry.get("role")
        if role is not None and (not isinstance(role, str) or role not in OUTPUT_ROLES):
            raise ValueError(
                f"{label}.outputs[{i}].role must be one of {OUTPUT_ROLES}, got {role!r}")
        ret = entry.get("return")
        if ret is not None:
            if not isinstance(ret, dict):
                raise ValueError(f"{label}.outputs[{i}].return must be a dict")
            unknown = sorted(str(k) for k in ret if k not in RETURN_KEYS)
            if unknown:
                raise ValueError(
                    f"{label}.outputs[{i}].return has unknown keys {unknown}; "
                    f"allowed: {sorted(RETURN_KEYS)}")
            if "hash" in ret and not isinstance(ret["hash"], bool):
                raise ValueError(f"{label}.outputs[{i}].return.hash must be a bool")
            mode = ret.get("mode", "inline")
            if mode not in RETURN_MODES:
                raise ValueError(
                    f"{label}.outputs[{i}].return.mode must be one of {RETURN_MODES}, got {mode!r}")


def _validate_cubins_core(cubins: Any, item: Mapping[str, Any], *, label: str) -> None:
    if not isinstance(cubins, list) or not cubins:
        raise ValueError(f"{label}.cubins must be a non-empty list, got {_got(cubins)}")
    if len(cubins) > MAX_BATCH_CUBINS:
        raise ValueError(
            f"{label}.cubins too long: {len(cubins)} > {MAX_BATCH_CUBINS} cubins per item")
    func_names = item.get("func_names")
    if not isinstance(func_names, list) or len(func_names) != len(cubins):
        raise ValueError(f"{label}.func_names must be a list matching cubins length ({len(cubins)})")
    max_encoded = MAX_CUBIN_BYTES * 2
    for i, entry in enumerate(cubins):
        if isinstance(entry, dict):
            validate_cubin_ref(entry, where=f"{label}.cubins[{i}]")
            continue
        if not isinstance(entry, str):
            raise ValueError(
                f"{label}.cubins[{i}] must be str (base64) or a cubin reference dict")
        if len(entry) > max_encoded:
            raise ValueError(f"{label}.cubins[{i}]: encoded base64 exceeds {max_encoded} chars")
        try:
            data = base64.b64decode(entry, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}.cubins[{i}]: invalid base64: {exc}") from exc
        if len(data) > MAX_CUBIN_BYTES:
            raise ValueError(f"{label}.cubins[{i}]: exceeds {MAX_CUBIN_BYTES} bytes")
        if len(data) < 4 or data[:4] != b"\x7fELF":
            raise ValueError(f"{label}.cubins[{i}]: decoded bytes do not start with ELF magic")
    for i, fn in enumerate(func_names):
        if not isinstance(fn, str) or not CUDA_SYMBOL_RE.fullmatch(fn):
            raise ValueError(f"{label}.func_names[{i}]: invalid CUDA symbol {fn!r}")


def validate_item_core(item: Any, *,
                       label: str = "item",
                       allowed_keys: AbstractSet[str] = ITEM_CORE_KEYS) -> None:
    """Validate pure structural invariants of a ``run_cubin@1`` item without server policy.

    Every rule here is also a rule of the KernelBox MCP validator
    (kernelbox.mcp.validate.validate_run_cubin_item), so an item that validator accepts passes
    here too. The refusal sentences here are shorter than the MCP's, so a caller that wants the
    MCP's sentences runs the MCP validator first, as kernelbox.ref_kernels.remote_item does."""
    check_item_keys(item, allowed=allowed_keys, label=label)
    validate_plan_structure(item.get("plan"), label=f"{label}.plan")
    steps = (item.get("plan") or {}).get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{label}.plan must have a non-empty 'steps' list")
    _validate_outputs_core(item.get("outputs"), label=label)

    cubins = item.get("cubins")
    kernel_source = item.get("kernel_source")
    if (cubins is None) == (kernel_source is None):
        raise ValueError(
            f"{label}: exactly one of 'cubins' / 'kernel_source' is required, "
            f"got {'neither' if cubins is None else 'both'}")

    if cubins is not None:
        _validate_cubins_core(cubins, item, label=label)
        dfn = item.get("defines")
        if dfn is not None and (not isinstance(dfn, (dict, list)) or bool(dfn)):
            raise ValueError(
                f"{label}.defines are only valid with kernel_source; a prebuilt cubin cannot be recompiled")
    else:
        ok_src = (isinstance(kernel_source, str) and bool(kernel_source)) or (
            isinstance(kernel_source, list) and bool(kernel_source)
            and all(isinstance(s, str) and bool(s) for s in kernel_source))
        if not ok_src:
            raise ValueError(
                f"{label}.kernel_source must be a non-empty str or list[str], got {_got(kernel_source)}")
        fns = item.get("func_names")
        if fns is not None:
            names = [fns] if isinstance(fns, str) else fns
            if not isinstance(names, list) or not names:
                raise ValueError(f"{label}.func_names must be a non-empty str or list[str]")
            for i, fn in enumerate(names):
                if not isinstance(fn, str) or not CUDA_SYMBOL_RE.fullmatch(fn):
                    raise ValueError(f"{label}.func_names[{i}]: invalid CUDA symbol {fn!r}")
        if item.get("defines") is not None:
            kcount = len(kernel_source) if isinstance(kernel_source, list) else 1
            validate_defines(item["defines"], kernel_count=kcount, label=f"{label}.defines")

    inputs = item.get("inputs")
    if inputs is not None:
        if not isinstance(inputs, list):
            raise ValueError(f"{label}.inputs must be a list, got {_got(inputs)}")
        if len(inputs) > MAX_INPUTS:
            raise ValueError(f"{label}.inputs too long: {len(inputs)} > {MAX_INPUTS}")

    n = item.get("n", 1)
    if not _is_int(n) or n < 1:
        raise ValueError(f"{label}.n must be a positive int, got {_echo(n)}")
    seed = item.get("seed", 0)
    if not _is_int(seed):
        raise ValueError(f"{label}.seed must be an int, got {_echo(seed)}")
    for bkey in ("cooperative", "share_identical_cubins", "own_session"):
        if item.get(bkey) is not None and not isinstance(item[bkey], bool):
            raise ValueError(f"{label}.{bkey} must be a bool, got {_got(item[bkey])}")
    stop = item.get("background_stop")
    if stop is not None:
        if not isinstance(stop, dict) or not _is_int(stop.get("output")) or stop["output"] < 0:
            raise ValueError(
                f"{label}.background_stop must be {{'output': <non-negative int>}}, got {_echo(stop)}")

    check_exec_side_l2(validate_exec_side(item, label=label), item.get("launch_attrs"),
                       label=label)
