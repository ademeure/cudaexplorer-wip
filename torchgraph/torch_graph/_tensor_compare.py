"""Dtype-safe, non-finite-aware tensor comparison for verification harnesses. compare_tensors and
StreamVerifier are also inlined verbatim into generated artifacts (emit_compare_helper), so they
stay self-contained (torch only) and their source, docstrings included, is part of that output."""
from __future__ import annotations

import inspect
import textwrap

import torch


def compare_tensors(ref, act, atol, rtol, require_dtype=False):
    """Compare a recorded reference tensor against a re-executed one.

    Returns ``(ok, max_diff)``.

    - Shape mismatches fail with ``inf``.
    - ``require_dtype=True`` additionally fails any dtype difference. Pass
      it whenever NO storage compression was applied (storage_dtype None):
      then reference dtypes are the runtime dtypes and a float-dtype
      regression in the artifact (e.g. a ``_to_copy`` flipping bf16->f32)
      must not verify as PASS just because the values round-trip.
    - bool/integer tensors must match in dtype and be value-exact (routing
      indices, masks: tolerance would hide real divergence).
    - complex tensors compare as their real/imag parts.
    - floating tensors may differ in dtype (storage_dtype compression stores
      bf16 against recomputed f32) and compare in float64 with allclose
      semantics ``|r-a| <= atol + rtol*|a|``; NaNs must match by position,
      Infs by position and sign; ``max_diff`` is over finite entries.
    - dtypes that cannot cast (packed ``float4_e2m1fn_x2``) compare
      byte-exact through a ``uint8`` view.
    """
    if ref.shape != act.shape:
        return False, float("inf")
    if require_dtype and ref.dtype != act.dtype:
        return False, float("inf")
    if ref.is_complex() or act.is_complex():
        if ref.dtype != act.dtype:
            return False, float("inf")
        return compare_tensors(torch.view_as_real(ref.resolve_conj().cpu()),
                               torch.view_as_real(act.resolve_conj().cpu()),
                               atol, rtol)
    if not ref.is_floating_point() or not act.is_floating_point():
        # bool/int (or int-vs-float dtype regression): dtype- and value-exact
        if ref.dtype != act.dtype:
            return False, float("inf")
        same = bool(torch.equal(ref.cpu(), act.cpu()))
        return same, (0.0 if same else float("inf"))
    try:
        rf = ref.cpu().to(torch.float64)
        af = act.cpu().to(torch.float64)
    except (NotImplementedError, RuntimeError):
        if ref.dtype != act.dtype:
            return False, float("inf")
        try:
            rb = ref.cpu().contiguous().reshape(-1).view(torch.uint8)
            ab = act.cpu().contiguous().reshape(-1).view(torch.uint8)
            same = bool(torch.equal(rb, ab))
        except (NotImplementedError, RuntimeError):
            return False, float("inf")
        return same, (0.0 if same else float("inf"))
    rn, an = rf.isnan(), af.isnan()
    ri, ai = rf.isinf(), af.isinf()
    if not bool((rn == an).all()) or not bool((ri == ai).all()):
        return False, float("inf")
    if bool(ri.any()) and not bool((rf[ri] == af[ri]).all()):
        return False, float("inf")
    fin = ~(rn | ri)
    rfin, afin = rf[fin], af[fin]
    if rfin.numel() == 0:
        return True, 0.0
    diff = (rfin - afin).abs()
    ok = bool((diff <= atol + rtol * afin.abs()).all())
    return ok, float(diff.max())


class StreamVerifier:
    """Verify recorded intermediates against a generated forward()'s own
    locals, comparing each value at its LAST USE and dropping the reference
    immediately.

    The generated function calls this at checkpoints interleaved through its
    body -- each one immediately before a ``del`` of the names it just handed
    over -- and once more at the end with ``names=None`` to flush whatever is
    still live.  That is what lets the generated code free dead intermediates:
    peak memory becomes the live set rather than every intermediate the graph
    ever produced.

    This is not the same check as snapshotting all of locals() and comparing
    after forward() returns, and the difference is worth stating exactly.
    The reference was cloned at PRODUCTION time
    (``RecordingInterpreter.run_node``), so the end-of-forward comparison was
    already comparing a pre-mutation reference against a possibly
    post-mutation local: for any value mutated in place through an alias it
    reported a mismatch on a FAITHFUL artifact.  Comparing at last use
    removes that false failure and is closer to what was recorded.

    What it gives up: if a recorded value is mutated through an alias AFTER
    its own last read, and that alias is not itself recorded, the mutation is
    no longer seen here.  Under the default recording (every node, views
    included) the alias is recorded and checked on its own, so this is
    reachable only when the recorded set is deliberately incomplete
    (``record_filter``, ``max_intermediates_mb``).  Values that stay live to
    the end are still compared at the end.

    ``missing`` keeps its exact meaning: recorded intermediates that never
    matched a tensor local.  A checkpoint that never fires, a name that never
    appears, a local holding a non-tensor, or an ambiguous name all leave the
    key pending — and a nonzero ``missing`` fails the harness.

    Ambiguity is fail-closed by design.  If two recorded keys map to one
    generated local, there is no way to say which value belongs to which key;
    resolving both against whatever the local currently holds would report a
    match for an intermediate that was never checked.  Such keys are left
    pending instead.

    ``consume`` (default) drops each reference tensor once it has been
    compared, so the recorded set is released as verification proceeds rather
    than staying resident for the whole run.
    """

    def __init__(self, ref, remap=None, atol=1e-5, rtol=1e-4,
                 require_dtype=False, consume=True):
        self.ref = ref
        self.atol = atol
        self.rtol = rtol
        self.require_dtype = require_dtype
        self.consume = consume
        remap = remap or {}
        # recorded (capture-time) name -> generated local name
        self.local_of = {k: remap.get(k, k) for k in ref}
        self.keys_of_local = {}
        for k, v in self.local_of.items():
            self.keys_of_local.setdefault(v, []).append(k)
        self.ambiguous = {v for v, ks in self.keys_of_local.items()
                          if len(ks) > 1}
        self.pending = set(ref)
        self.ok = 0
        self.total = 0
        self.failures = []

    def __call__(self, loc, names=None):
        if names is None:
            keys = sorted(self.pending)
        else:
            keys = [k for n in names for k in self.keys_of_local.get(n, ())
                    if k in self.pending]
        for key in keys:
            local = self.local_of[key]
            if local in self.ambiguous:
                continue          # cannot attribute a value — stays missing
            val = loc.get(local)
            if isinstance(val, (tuple, list)):
                val = next((e for e in val if isinstance(e, torch.Tensor)), None)
            if not isinstance(val, torch.Tensor):
                continue
            self.pending.discard(key)
            self.total += 1
            ref = self.ref[key]
            okc, mdiff = compare_tensors(ref, val, self.atol, self.rtol,
                                         self.require_dtype)
            if okc:
                self.ok += 1
            else:
                self.failures.append((key, tuple(val.shape), mdiff))
            if self.consume:
                del ref
                self.ref.pop(key, None)

    @property
    def missing(self):
        return len(self.pending)


def bitwise_equal(a, b) -> bool:
    """Byte-level equality (shape, dtype, bytes): unlike torch.equal it tells +0.0 from -0.0 and
    matches NaN payloads, identifying the same recorded value."""
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    try:
        # reshape(-1): view(uint8) cannot rescale a 0-dim tensor
        ab = (a.cpu().resolve_conj().resolve_neg().contiguous()
              .reshape(-1).view(torch.uint8))
        bb = (b.cpu().resolve_conj().resolve_neg().contiguous()
              .reshape(-1).view(torch.uint8))
    except (NotImplementedError, RuntimeError):
        return False
    return bool(torch.equal(ab, bb))


def emit_compare_helper(buf, indent: str = "    ") -> None:
    """Write compare_tensors' and StreamVerifier's source into a generated harness, so exported
    programs stay standalone."""
    for obj in (compare_tensors, StreamVerifier):
        buf.write(textwrap.indent(inspect.getsource(obj), indent))
        buf.write("\n")
