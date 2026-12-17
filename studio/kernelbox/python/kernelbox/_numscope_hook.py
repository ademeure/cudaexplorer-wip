"""numscope collection for the raw-cubin evaluator (``one_off_run``, run_cubin@1): each output with
an ``expected`` block is analysed.

Only aggregates leave (``ErrorSpectrum.summary()``, or ``ExactComparison.summary()`` for
integer/bool outputs), plus with ``html`` one full report for the most interesting case as a
transient ``html_payload`` the MCP stores as an artifact. Never raw values, which is why the
knob is not admin-gated. ``bitwise`` adds bit identity per output (counts and indices, ~2 ms per
1e7 elements): the question an A/B of two SASS variants asks."""
from __future__ import annotations

_UINT_BY_WIDTH = {1: "uint8", 2: "uint16", 4: "uint32", 8: "uint64"}


def _is_exact_array(x) -> bool:
    """Integers or booleans: ULP is meaningless and exact comparison is the honest metric."""
    if hasattr(x, "is_floating_point"):          # torch tensor
        try:
            return not (x.is_floating_point() or x.is_complex())
        except Exception:                        # noqa: BLE001
            return False
    dtype = getattr(x, "dtype", None)
    return getattr(dtype, "kind", None) in ("b", "i", "u")


def _bit_view(x):
    """``(unsigned array of the raw bits, element width)``, or ``(None, 0)``. The original width
    is kept, so an index is into the output's elements, not its bytes."""
    import numpy as np
    if hasattr(x, "detach"):                     # torch tensor
        import torch
        t = x.detach().cpu().reshape(-1).contiguous()
        if t.is_complex():
            return None, 0
        width = t.element_size()
        arr = t.view(torch.uint8).numpy()
    else:
        arr = np.ascontiguousarray(np.asarray(x)).reshape(-1)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            return None, 0
        width = arr.dtype.itemsize
        arr = arr.view(np.uint8)
    name = _UINT_BY_WIDTH.get(width)
    if name is None:
        return None, 0
    return arr.view(getattr(np, name)), width


def _shape_of(x):
    """The shape of a tensor or array, or None (a scalar or list)."""
    shape = getattr(x, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(s) for s in shape)
    except (TypeError, ValueError):
        return None


def _drop_leading_ones(shape: tuple) -> tuple:
    """Leading length-1 dims dropped; trailing ones stay: (1, 4096) ->
    (4096,), (4096, 1) unchanged."""
    index = 0
    while index < len(shape) and shape[index] == 1:
        index += 1
    return shape[index:]


def _no_reference() -> dict:
    """A fresh note per uncompared output, so a consumer can annotate one."""
    return {"skipped": "no reference for this output"}


def _element_count(shape: tuple) -> int:
    """Number of elements a shape holds."""
    total = 1
    for size in shape:
        total *= size
    return total


def _reshaped(x, shape: tuple):
    """``x`` on ``shape``, or unchanged when it will not reshape, so
    numscope still refuses the pair."""
    try:
        return x.reshape(shape)
    except Exception:      # noqa: BLE001 — advisory layer
        return x


def _align_pair(candidate, truth):
    """``(candidate, truth)`` on one shape when they hold the same elements in the same order.

    KernelBox outputs are flat, so ``(2048,)`` meets a ``(2, 1024)`` reference; the verdict
    reshapes too (``verify_nan_aware``), but numscope refuses any shape difference, which cost
    every dsv4 case its stats. Only two forms align, at equal element counts: a flat 1-D side
    (no layout claim) takes the other's shape, or the shapes differ by leading ones. Anything
    else, including an oversized buffer the verdict slices, is left for numscope to refuse."""
    cand_shape = _shape_of(candidate)
    truth_shape = _shape_of(truth)
    if cand_shape is None or truth_shape is None or cand_shape == truth_shape:
        return candidate, truth
    if _element_count(cand_shape) != _element_count(truth_shape):
        return candidate, truth
    if len(cand_shape) == 1:
        # The flat buffer takes the reference's shape, as the verdict aligns.
        return _reshaped(candidate, truth_shape), truth
    if (len(truth_shape) == 1
            or _drop_leading_ones(cand_shape)
            == _drop_leading_ones(truth_shape)):
        return candidate, _reshaped(truth, cand_shape)
    return candidate, truth


def _numel(x) -> int:
    """Element count of a torch tensor / numpy array / sequence."""
    if hasattr(x, "numel"):
        return int(x.numel())
    size = getattr(x, "size", None)
    if isinstance(size, int):
        return size
    try:
        return len(x)
    except TypeError:
        return 1


def _bit_identity(candidate, truth, *, first_k: int) -> dict:
    """Bit identity of two outputs. Never raises: a failure is reported in place."""
    try:
        cand_bits, cand_width = _bit_view(candidate)
        truth_bits, truth_width = _bit_view(truth)
        if cand_bits is None or truth_bits is None:
            return {"skipped": "no fixed-width bit view for this output"}
        if cand_width != truth_width:
            return {"skipped": f"element widths differ ({cand_width} vs "
                               f"{truth_width} bytes); bit identity is "
                               "undefined across dtypes"}
        if cand_bits.size != truth_bits.size:
            return {"skipped": f"element counts differ ({cand_bits.size} vs "
                               f"{truth_bits.size})"}
        if cand_bits.size == 0:
            return {"skipped": "no elements to compare"}
        if _is_exact_array(candidate) != _is_exact_array(truth):
            return {"skipped": "one side holds integers and the other floats; equal bits "
                               "would not mean equal values"}
        from numscope import compare_exact
        cmp = compare_exact(cand_bits, truth_bits)
        return {
            "n": cmp.n,
            "n_mismatch": cmp.n_mismatch,
            "mismatch_frac": cmp.mismatch_fraction(),
            "identical": cmp.n_mismatch == 0,
            "bit_dtype": _UINT_BY_WIDTH[cand_width],
            # Flat element indices of the first differing bit patterns.
            "first_mismatch": [row["index"] for row in cmp.worst(first_k)],
        }
    except Exception as exc:      # noqa: BLE001 — advisory layer
        return {"error": f"{type(exc).__name__}: {exc}"}


class NumscopeCollector:
    """Per-evaluation numscope state: :meth:`analyze` each completed case, then :meth:`attach`.
    Falsy, with no-op methods, when options are unset."""

    # The html report's per-output budget, 4 Mi elements so a 2**22 output fits. Past it the report
    # covers the leading elements and says so (html_slice). The full AccuracyReport is dear: at 4
    # Mi float32, 2.5 GB RSS and ~9x the summary's time.
    HTML_MAX_NUMEL = 4 * 2 ** 20
    # The ULP taxonomy holds ~8 host arrays of 8 bytes per element (~1 GB here). An advisory
    # analysis must not OOM the run it reports on, so bigger outputs record a skip;
    # ``bitwise`` is cheap at any size.
    ANALYZE_MAX_NUMEL = 16_000_000
    BITWISE_FIRST_K = 8

    @staticmethod
    def normalize(raw) -> dict | None:
        """Bounded re-normalization: the MCP layer validates already; this is the last defense
        for direct backend callers. A malformed ``truth`` is refused before launch elsewhere."""
        if not raw:
            return None
        if raw is True:
            return {"max_cases": 8, "html": False, "bitwise": False}
        if not isinstance(raw, dict):
            return None
        try:
            max_cases = int(raw.get("max_cases", 8))
        except (TypeError, ValueError):
            max_cases = 8
        out = {"max_cases": max(1, min(max_cases, 32)),
               "html": bool(raw.get("html")),
               "bitwise": bool(raw.get("bitwise"))}
        if isinstance(raw.get("truth"), dict):
            out["truth"] = dict(raw["truth"])
        return out

    def __init__(self, options):
        self.options = self.normalize(options)
        self.cases: list[dict] = []
        self.skipped = 0
        self.error: str | None = None
        self._html_case: dict | None = None
        self._html_skip_reason: str | None = None
        self._html_slice: dict | None = None

    def __bool__(self) -> bool:
        return self.options is not None

    @staticmethod
    def _as_list(value):
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    def _cpu_copies(self, tensors):
        """Host copies for the html report: whole up to HTML_MAX_NUMEL, else the
        leading slice, cut on the device."""
        cap = self.HTML_MAX_NUMEL
        out = []
        for t in tensors:
            if _numel(t) <= cap:
                out.append(t.detach().cpu() if hasattr(t, "detach") else t)
            elif hasattr(t, "detach"):
                out.append(t.detach().reshape(-1)[:cap].cpu())
            else:
                import numpy as np
                out.append(np.asarray(t).reshape(-1)[:cap])
        return out

    @classmethod
    def _output_summary(cls, candidate, truth, label: str = "expected") -> dict:
        """One output's aggregates: exact comparison for integer/bool pairs, a
        skip past ANALYZE_MAX_NUMEL."""
        n = _numel(candidate)
        if n > cls.ANALYZE_MAX_NUMEL:
            return {"n": n,
                    "skipped": f"{n} elements exceeds the "
                               f"{cls.ANALYZE_MAX_NUMEL}-element analysis cap"}
        from numscope import compare_arrays, compare_exact
        if _is_exact_array(candidate) and _is_exact_array(truth):
            return compare_exact(candidate, truth).summary()
        if _is_exact_array(candidate) or _is_exact_array(truth):
            # A float path would round integers past 2**53 to agreement.
            return {"n": n, "skipped": "one side holds integers and the other floats; "
                                      "they are not compared"}
        return compare_arrays(candidate, truth, truth_label=label).summary()

    def _budget_left(self) -> bool:
        """True when this case fits under ``max_cases``; else counts it skipped."""
        if len(self.cases) >= self.options["max_cases"]:
            self.skipped += 1
            return False
        return True

    def note_error(self, label, exc, *, truth: str | None = None) -> None:
        """Record a case that could not be built; the failure lands in
        the report, never the verdict."""
        if not self or not self._budget_left():
            return
        self.cases.append({"case": str(label),
                           **({"truth": truth} if truth is not None else {}),
                           "error": f"{type(exc).__name__}: {exc}"})

    def analyze(self, label, outputs, expected, ok, *,
                truth: str = "expected") -> None:
        """Record one completed case; analyzer errors go to the report, never the verdict.
        ``truth`` names what ``expected`` holds: "expected" (verdict ``ok``) or a batch
        item's first run (``ok`` None)."""
        if not self or not self._budget_left():
            return
        outputs = self._as_list(outputs)
        expected = self._as_list(expected)
        if len(outputs) != len(expected):
            self.cases.append({"case": str(label), "truth": truth,
                               "error": f"{len(outputs)} outputs but {len(expected)} "
                                        "references; they pair by position"})
            return
        try:
            # One aligned pair per output, or None for an output without a reference: the verdict
            # skips it too, and raising cost whole dsv4 cases their stats (the ``ping`` plane).
            pairs = [None if truth is None else _align_pair(cand, truth)
                     for cand, truth in zip(outputs, expected)]
            outs = [_no_reference() if pair is None
                    else self._output_summary(*pair, label=truth) for pair in pairs]
            case = {"case": str(label), "truth": truth,
                    **({} if ok is None else {"ok": bool(ok)}),
                    "outputs": outs}
            if self.options["bitwise"]:
                case["bitwise"] = [
                    _no_reference() if pair is None
                    else _bit_identity(pair[0], pair[1],
                                       first_k=self.BITWISE_FIRST_K)
                    for pair in pairs]
            self.cases.append(case)
        except Exception as exc:      # noqa: BLE001 — advisory layer
            self.cases.append(
                {"case": str(label), "truth": truth,
                 "error": f"{type(exc).__name__}: {exc}"})
            return
        if not self.options["html"]:
            return
        pathological = any(int(o.get("pathologies") or 0) > 0
                           for o in outs if isinstance(o, dict))
        if self._html_case and not (
                pathological and not self._html_case["pathological"]):
            return
        # Keyed by the output's own index, so the report names what the case summary names.
        # A pair of integers against floats is no comparison (_output_summary skips it).
        compared = {f"out{i}": pair for i, pair in enumerate(pairs) if pair is not None
                    and _is_exact_array(pair[0]) == _is_exact_array(pair[1])}
        if not compared:
            self._html_skip_reason = (
                f"case {label!r} has no output it can compare with a reference")
            return
        names = list(compared)
        cand_cpu = dict(zip(names, self._cpu_copies([compared[k][0] for k in names])))
        truth_cpu = dict(zip(names, self._cpu_copies([compared[k][1] for k in names])))
        numels = [_numel(pair[0]) for pair in compared.values()]
        big = max(numels)
        self._html_slice = (None if big <= self.HTML_MAX_NUMEL else {
            "case": str(label), "elements": [0, self.HTML_MAX_NUMEL],
            "numel": big, "order": "flat",
            "note": (f"the html report covers the first "
                     f"{self.HTML_MAX_NUMEL} of {big} elements (flat "
                     "order); " + (
                         "the case stats cover the whole output"
                         if big <= self.ANALYZE_MAX_NUMEL else
                         f"the case stats were skipped (past the "
                         f"{self.ANALYZE_MAX_NUMEL}-element analysis cap)"))})
        self._html_case = {"label": str(label), "outputs": cand_cpu,
                           "expected": truth_cpu,
                           "pathological": pathological}

    def attach(self, response: dict, task_label: str, *,
               truth_echo: dict | None = None) -> None:
        """Add response["numscope"] in place (no-op when inactive). ``truth_echo`` echoes a
        numscope.truth: the MCP refuses a block that asked for one without it."""
        if not self:
            return
        block: dict = {"cases": self.cases,
                       "cases_skipped": self.skipped}
        if truth_echo is not None:
            block["truth"] = truth_echo
        if self.error is not None:
            block["error"] = self.error
        response["numscope"] = block
        if not self.options["html"]:
            return
        if self._html_case is None:
            if self._html_skip_reason:
                block["html_error"] = self._html_skip_reason
            return
        try:
            from numscope import compare_outputs, to_html_multi
            report = compare_outputs(
                self._html_case["outputs"],
                self._html_case["expected"],
                op=f"{task_label} · {self._html_case['label']}")
            block["html_payload"] = to_html_multi(report)
            block["html_case"] = self._html_case["label"]
            if self._html_slice is not None:
                block["html_slice"] = self._html_slice
        except Exception as exc:      # noqa: BLE001 — advisory layer
            block["html_error"] = f"{type(exc).__name__}: {exc}"
