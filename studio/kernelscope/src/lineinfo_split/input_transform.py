"""Input fake-quantization: quantize-then-dequantize a run's input bytes (BF16 -> NVFP4 -> BF16)
so a compare can ask whether the kernel still agrees with the reference on the inputs a
quantized pipeline would hand it. The spec is kernelbox's ``kernelbox/input-transform@1``.

KernelScope's sassrun path ships every buffer as an output carrying host-computed seed bytes
(docs/KBOX_BOUNDARY.md §6), so the host applies the transform, using the worker's own quantize
code; a payload that does carry ``inputs`` asks the worker instead. Either way the worker's
echo is checked, and what to expect is read off the payload, never a caller's keyword. A NaN
input word keeps its original bits (NaN narrowing is not portable across torch, numpy, CUDA).

The echo rule always fails closed: an old worker passes unknown keys through and returns
``ok: true`` on untransformed data, and a missing echo is the only signal. Mixed transforms
never compare (:func:`require_same`). This is one of the files allowed to import the quantizer
(tests/test_no_bypass.py): ``kerneltools.quantize`` is pure CPU numerics, imported lazily.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, List, Optional, Sequence, Tuple

from .kbox_client import KboxMcpError

#: kerneltools.quantize.TRANSFORM_SCHEMA, mirrored so a refusal never needs kerneltools
#: (tests/test_input_transform.py pins the two together)
SCHEMA = "kernelbox/input-transform@1"

STAGE = "input-transform"

#: float elems the transform applies to; integer buffers stay byte-identical (the worker
#: refuses quantizing them)
FLOAT_ELEMS = ("f32", "f64", "f16", "bf16")

#: ``quantize.SUPPORTED_KINDS``, mirrored: what makes a dict a transform
_TRANSFORM_KINDS = ("fake_quant",)

_REDEPLOY_HINT = (
    "the deployed KernelBox worker predates input transforms (wave-2 item 4, "
    "worker half 60e09cef4): it accepts the request, IGNORES it, and returns "
    "ok:true on UNTRANSFORMED data — which is why the echo, not a capability "
    "flag, is the signal.  Redeploy the Modal worker (MODAL_PROFILE="
    "<workspace> python -m kernelbox.deploy from studio/kernelbox), then "
    "re-run.  Nothing may treat this result as transformed.")

_SPEC_HINT = (
    "the transform spec is kernelbox/input-transform@1: "
    '{"kind": "fake_quant", "format": "nvfp4"|"mxfp4"|"mxfp8"|"fp8_e4m3"|'
    '"fp8_e5m2"|"bf16"|"f16", "block": <power of two>, "axis": -1} — block/'
    "axis only for the block-scaled formats")


class TransformRefusal(KboxMcpError):
    """A fail-closed input-transform refusal; as a KboxMcpError it becomes a structured
    ``REFUSED_RUN`` for every side of the batch and is never downgraded."""

    def __init__(self, message: str, *, hint: str = _SPEC_HINT,
                 detail: Optional[dict] = None):
        super().__init__(STAGE, message, hint=hint, detail=detail)


def canonical_json(canon: Optional[dict]) -> str:
    """Byte-stable spelling (mirrors ``quantize.canonical_json``)."""
    return json.dumps(canon, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def fingerprint(canon: Optional[dict]) -> str:
    """Digest folded into a compare's identity, so different transforms refuse."""
    return hashlib.sha256(canonical_json(canon).encode("utf-8")).hexdigest()


def describe(canon: Any) -> str:
    """``fake_quant:nvfp4/block16`` or ``none`` (mirrors ``quantize.describe_transform``).
    Takes Any and never raises: refusal messages describe the malformed value."""
    if not canon:
        return "none"
    if not isinstance(canon, dict):
        return "MALFORMED(%s %.60r)" % (type(canon).__name__, canon)
    text = "%s:%s" % (canon.get("kind"), canon.get("format"))
    if canon.get("block"):
        text += "/block%s" % canon["block"]
    return text


def equal(a: Optional[dict], b: Optional[dict]) -> bool:
    """Echo/identity comparison of two canonical transforms."""
    return canonical_json(a) == canonical_json(b)


def _quantize():
    """``kerneltools.quantize``, the worker's own implementation: a host copy would be the drift
    the echo contract detects. The plain import is tried before serve's repo-layout aid."""
    try:
        from kerneltools import quantize
        return quantize
    except ImportError:
        pass
    try:                                   # pragma: no cover - env dependent
        from .kbox_shapes import ensure_kerneltools_path
        ensure_kerneltools_path()
        from kerneltools import quantize
    except ImportError as exc:             # pragma: no cover - env dependent
        raise TransformRefusal(
            "input transforms need kerneltools.quantize (the worker's own "
            "quantizer, shared so host and worker agree byte-for-byte) and it "
            "is not importable: %s: %s" % (type(exc).__name__, exc),
            hint="put studio/kerneltools/python on PYTHONPATH (or install "
                 "kerneltools editable) in the process running this op") from exc
    return quantize


def normalize(spec: Any, *, label: str = "input_transform") -> Optional[dict]:
    """Validate a spec -> canonical form or None (``quantize.normalize_transform``, fail-closed
    and idempotent); a bad spec is a :class:`TransformRefusal`."""
    if spec is None:
        return None
    try:
        return _quantize().normalize_transform(spec, label=label)
    except TransformRefusal:
        raise
    except (ValueError, TypeError) as exc:
        raise TransformRefusal("%s" % exc) from exc


def applies_to_elem(elem: str) -> bool:
    return elem in FLOAT_ELEMS


def apply_to_bytes(raw: bytes, *, elem: str, count: int,
                   canon: Optional[dict],
                   label: str = "buffer") -> Tuple[bytes, bool]:
    """Transform one buffer's seed bytes -> ``(bytes, applied)``; integer elems come back
    unchanged with ``applied`` False. A buffer it should apply to but cannot is a refusal."""
    if canon is None:
        return raw, False
    if not applies_to_elem(elem):
        return raw, False

    import numpy as np

    from kerneltools.seed_patterns import bf16_bits_from_f32

    store = {"f32": np.float32, "f64": np.float64, "f16": np.float16,
             "bf16": np.uint16}[elem]
    itemsize = np.dtype(store).itemsize
    if len(raw) != count * itemsize:
        raise TransformRefusal(
            "%s: %d seed bytes for %d %s elements (%d expected) — refusing to "
            "transform a buffer whose bytes and spec disagree"
            % (label, len(raw), count, elem, count * itemsize))
    arr = np.frombuffer(raw, dtype=store).copy()
    # a bf16 is the top half of an f32, so its bits shifted up 16 are that f32
    values = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32) if elem == "bf16" else arr

    quantize = _quantize()
    try:
        out = quantize.apply_transform(values, canon)
    except TransformRefusal:
        raise
    except (ValueError, TypeError) as exc:
        raise TransformRefusal(
            "%s (%s;n=%d): %s" % (label, elem, count, exc),
            hint="a block-scaled format tiles the LAST axis exactly — pick a "
                 "block that divides the buffer's element count, or a "
                 "per-element format (bf16/f16/fp8_e4m3/fp8_e5m2)") from exc
    if elem == "bf16":
        bits = bf16_bits_from_f32(np.asarray(out, np.float32))
        # NaN keeps its original bits (quantize's rule, which the worker gets free from torch);
        # the host's f32->bf16 helper canonicalises NaNs, so restore them.
        nan_in = (np.bitwise_and(arr, np.uint16(0x7FFF)) > np.uint16(0x7F80))
        out = np.where(nan_in, arr, bits)
    return np.ascontiguousarray(out, dtype=store).tobytes(), True


def stamp_items(items: Sequence[dict], canon: Optional[dict]
                ) -> Tuple[List[dict], List[List[Optional[dict]]]]:
    """Ride ``canon`` inside every payload input -> ``(items, expected)`` copies, ``expected[i]``
    the echo item ``i`` must return. An item without ``inputs`` expects an all-null echo."""
    out_items: List[dict] = []
    expected: List[List[Optional[dict]]] = []
    forbidden = None
    if canon is not None and not any(
            isinstance(it, dict) and isinstance(it.get("inputs"), list)
            and it.get("inputs") for it in items):
        # A worker transform on a payload with no `inputs` would ship unchanged and pass as
        # "not asked": the silent no-op this module refuses.
        raise TransformRefusal(
            "asked the worker for input transform %s but no item carries any "
            "payload `inputs` to apply it to — on this codebase every "
            "sassrun/compare buffer is an OUTPUT with host-computed seed "
            "bytes, which are transformed HOST-side (mcp_exec.build_run_item)"
            % describe(canon),
            hint="use mcp_exec.run_cubin_batch_mcp(..., input_transform=...) "
                 "for the sassrun/compare path; this seam only carries a "
                 "transform for payloads that have an `inputs` channel")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            out_items.append(item)
            expected.append([])
            continue
        ins = item.get("inputs")
        if canon is None or not isinstance(ins, list) or not ins:
            out_items.append(item)
            expected.append([])
            continue
        if forbidden is None:
            forbidden = set(_quantize().FORBIDDEN_DISTRIBUTIONS)
        stamped = []
        for j, entry in enumerate(ins):
            if not isinstance(entry, dict):
                raise TransformRefusal(
                    "item %d input[%d] is not an object; cannot carry a "
                    "transform" % (index, j))
            dist = str(entry.get("distribution", "randn")).lower()
            if dist in forbidden:
                raise TransformRefusal(
                    "item %d input[%d]: the worker refuses %s on distribution "
                    "%r — 'raw'/'file' are EXACT caller bytes (transforming "
                    "them would destroy the bit-exactness they exist for) and "
                    "'special' deliberately seeds inf/NaN.  Transform the "
                    "bytes host-side before shipping them instead."
                    % (index, j, describe(canon), dist),
                    hint="lineinfo_split.input_transform.apply_to_bytes is "
                         "the host-side application of this same spec")
            stamped.append(dict(entry, transform=dict(canon)))
        out_items.append(dict(item, inputs=stamped))
        expected.append([dict(canon)] * len(stamped))
    return out_items, expected


def read_echo(result: Any) -> Tuple[Any, Any]:
    """``(inputs_transform, input_transform_schema)`` from the top level (run_cubin_result@1),
    else ``metadata`` (one_off_eval, older workers)."""
    if not isinstance(result, dict):
        return None, None
    echo = result.get("inputs_transform")
    schema = result.get("input_transform_schema")
    if echo is None:
        meta = result.get("metadata")
        if isinstance(meta, dict) and meta.get("inputs_transform") is not None:
            echo = meta.get("inputs_transform")
            if schema is None:
                schema = meta.get("input_transform_schema")
    return echo, schema


def expected_echo_for_items(items: Sequence[Any]
                            ) -> List[List[Optional[dict]]]:
    """What each item asks the worker for, read off the payload (so no keyword can bypass the
    check), canonicalised; an uncanonicalisable spec refuses before dispatch."""
    out: List[List[Optional[dict]]] = []
    for index, item in enumerate(items):
        ins = item.get("inputs") if isinstance(item, dict) else None
        if not isinstance(ins, list) or not ins:
            out.append([])
            continue
        row: List[Optional[dict]] = []
        for j, entry in enumerate(ins):
            spec = entry.get("transform") if isinstance(entry, dict) else None
            row.append(normalize(spec, label="item %d input[%d].transform"
                                 % (index, j)) if spec is not None else None)
        out.append(row)
    return out


def verify_echo(result: Any, expected: Optional[Sequence[Optional[dict]]],
                *, where: str = "run_cubin") -> None:
    """The fail-closed echo check; raises :class:`TransformRefusal` or returns.

    ==================================  ======================================
    asked, echo matches                 pass
    asked, echo MISSING                 refuse (old worker image; redeploy)
    asked, echo wrong length/entry      refuse
    asked, foreign ``schema``           refuse
    not asked, no echo                  pass (old worker; nothing was asked)
    not asked, echo present, all null   pass (modern worker, nothing applied)
    not asked, echo carries a transform refuse
    ==================================  ======================================

    The last row means the bytes were quantized twice, or ran as data this process did not seed."""
    want = list(expected or [])
    asked = [e for e in want if e is not None]
    echo, schema = read_echo(result)

    if not asked:
        if echo is None:
            return
        if not isinstance(echo, list):
            raise TransformRefusal(
                "%s: the worker's `inputs_transform` echo is %s, not a list — "
                "refusing a result whose input provenance cannot be read"
                % (where, type(echo).__name__))
        unexpected = [i for i, e in enumerate(echo) if e is not None]
        if unexpected:
            raise TransformRefusal(
                "%s: the worker reports a transform on input(s) %s (%s) that "
                "this run never asked for — the executed input bytes are not "
                "the bytes this process seeded (on the host-applied path they "
                "would have been quantized TWICE)"
                % (where, unexpected, describe(echo[unexpected[0]])),
                detail={"echo": echo})
        return

    if echo is None:
        raise TransformRefusal(
            "%s asked for input transform %s but the result carries NO "
            "`inputs_transform` echo — the worker ignored the request and "
            "returned UNTRANSFORMED data; refusing to report it as "
            "transformed" % (where, describe(asked[0])),
            hint=_REDEPLOY_HINT)
    if not isinstance(echo, list):
        raise TransformRefusal(
            "%s: `inputs_transform` echo is %s, not a list"
            % (where, type(echo).__name__), hint=_REDEPLOY_HINT)
    if len(echo) != len(want):
        raise TransformRefusal(
            "%s: asked for a transform on %d input(s) but the echo covers %d "
            "— refusing a result whose input provenance does not line up with "
            "the request" % (where, len(want), len(echo)),
            hint=_REDEPLOY_HINT, detail={"echo": echo})
    if schema is not None and schema != SCHEMA:
        raise TransformRefusal(
            "%s: worker transform schema %r != %r — a different transform "
            "contract, not a skew this client may interpret"
            % (where, schema, SCHEMA), hint=_REDEPLOY_HINT)
    for i, (wanted, got) in enumerate(zip(want, echo)):
        if not equal(wanted, got):
            raise TransformRefusal(
                "%s input[%d]: asked for %s, worker applied %s — refusing a "
                "result produced on inputs this run did not request"
                % (where, i, describe(wanted), describe(got)),
                hint=_REDEPLOY_HINT,
                detail={"asked": wanted, "applied": got})


def provenance(canon: Optional[dict], *, params: Sequence[int] = (),
               skipped: Sequence[int] = (), where: str = "host") -> dict:
    """The block recorded on a run/compare; ``where`` is "host" or "worker"."""
    return {"schema": SCHEMA, "transform": canon,
            "fingerprint": fingerprint(canon), "describe": describe(canon),
            "where": where, "params": list(params),
            "skipped_params": list(skipped)}


def looks_like_transform(v: Any) -> bool:
    """A bare canonical transform, not merely a record with a ``kind`` (a sassrun manifest row
    has one, and its real block is a layer down)."""
    return isinstance(v, dict) and v.get("kind") in _TRANSFORM_KINDS


def _malformed(block: Any, _depth: int = 0) -> Optional[str]:
    """Why a block declaring this schema is not a transform, or None; it must not read as
    "no transform" and keep a pass."""
    if not isinstance(block, dict) or _depth > 4:
        return None
    if block.get("schema") == SCHEMA and "transform" in block:
        got = block.get("transform")
        if got is None or (isinstance(got, dict) and got.get("format")):
            return None
        return ("recorded input-transform provenance is unreadable: schema "
                "%s with transform %s" % (SCHEMA, describe(got)))
    if looks_like_transform(block) and not block.get("format"):
        return ("recorded input transform names kind %r but no format: %s"
                % (block.get("kind"), describe(block)))
    for key in ("input_transform", "execution", "run", "provenance"):
        bad = _malformed(block.get(key), _depth + 1)
        if bad is not None:
            return bad
    return None


def from_provenance(block: Any, _depth: int = 0) -> Optional[dict]:
    """The canonical transform in a provenance/execution block or under ``input_transform``,
    else None; depth-bounded (in-process records can be cyclic)."""
    if not isinstance(block, dict) or _depth > 4:
        return None
    if block.get("schema") == SCHEMA and "transform" in block:
        got = block.get("transform")
        return got if isinstance(got, dict) else None
    for key in ("input_transform", "execution", "run", "provenance"):
        got = from_provenance(block.get(key), _depth + 1)
        if got is not None:
            return got
    return None


def require_same(a: Any, b: Any, *, what_a: str = "candidate",
                 what_b: str = "reference", context: str = "") -> None:
    """Refuse a compare whose sides saw different input bytes: quantized vs unquantized differs
    for reasons unrelated to the change under test."""
    for label, side in ((what_a, a), (what_b, b)):
        bad = _malformed(side)
        if bad is not None:
            raise TransformRefusal(
                "%s: %s — refusing to compare against provenance this "
                "process cannot read%s"
                % (label, bad, " (%s)" % context if context else ""),
                detail={"side": label})
    ca = a if (a is None or looks_like_transform(a)) else from_provenance(a)
    cb = b if (b is None or looks_like_transform(b)) else from_provenance(b)
    if equal(ca, cb):
        return
    raise TransformRefusal(
        "mixed-transform compare refused%s: %s ran with input transform %s "
        "but %s ran with %s — the two sides did not see the same input "
        "bytes, so any verdict between them measures the transform, not the "
        "change under test"
        % (" (%s)" % context if context else "", what_a, describe(ca),
           what_b, describe(cb)),
        hint="re-run both sides with the same 'input_transform' (or neither)",
        detail={"a": ca, "b": cb,
                "fingerprints": [fingerprint(ca), fingerprint(cb)]})


def mixed(a: Any, b: Any) -> bool:
    """Non-raising :func:`require_same` for renderers; unreadable provenance counts as mixed."""
    if _malformed(a) is not None or _malformed(b) is not None:
        return True
    ca = a if (a is None or looks_like_transform(a)) else from_provenance(a)
    cb = b if (b is None or looks_like_transform(b)) else from_provenance(b)
    return not equal(ca, cb)
