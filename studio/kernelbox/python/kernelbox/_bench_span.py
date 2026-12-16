"""benchmark.span: the kernel's own time, read from the stamps each CTA writes.

A CUDA-event time holds the launch's own overhead (1.3 to 2.3 us on a B200) and the event
tick. A span is the time from the earliest CTA's entry to the last CTA's exit, read from the
``%globaltimer`` stamps the kernel writes into one of its outputs, so neither is in it.

The record. Each CTA writes one record of four 64-bit words at index ``4 * cta`` of the named
output (spec ``int64``), where ``cta`` is the linear block index (``blockIdx.x + gridDim.x * (blockIdx.y +
gridDim.y * blockIdx.z)``): word 0 is ``%globaltimer`` at the CTA's entry, word 1 is
``%globaltimer`` at its exit (after its last ``__syncthreads``), word 2 is ``%smid`` and word 3
is unused. One record is one 32-byte sector, so no two CTAs write one sector.

Before every timed sample (and after a warm launch, which puts a host wait between the warm and
the timed launch) the worker zeroes the records, outside the timing; after the sample it reads
them back. A sample whose record of some CTA is still zero, or whose exit precedes its entry, or
whose first entry precedes the previous sample's last exit (the stamps are not ``%globaltimer``,
or a CTA kept an old record), withholds the span with the reason, and the event times stand.

The CTAs counted are ``span.ctas``, else the grid of the plan's one step besides a phase dither
in front of it (KernelScope's): a plan of several other steps must say.
"""
from __future__ import annotations

SPAN_CAPABILITY = "run_cubin_bench_span"

#: the record's 64-bit words: entry, exit, SM and one unused word that pads it to a sector
RECORD_WORDS = 4
RECORD = ("4 x 64-bit words per CTA at 4 * (linear block index): %globaltimer at entry, "
          "%globaltimer at exit, %smid, unused")
#: the most CTAs whose SM the result lists one by one
MAX_LISTED_CTAS = 4096

SPAN_HEADLINE = ("; span.median_us is the kernel's own time, from the earliest CTA's entry to "
                 "the last CTA's exit by %globaltimer, with no launch overhead or event tick")
SPAN_LAUNCHES_WHY = ("the stamps are read after each timed sample, and the launches of one "
                     "sample write over each other's records")


def normalize_span(span, *, label: str) -> dict:
    """``benchmark.span`` checked -> ``{"output": int, "ctas"?: int}``."""
    if not isinstance(span, dict) or not span or set(span) - {"output", "ctas"}:
        raise ValueError(f"{label}.span must be {{\"output\": <output index>, \"ctas\"?: "
                         "<CTA count>}}, the output each CTA writes its stamps into")
    out = {}
    for key, least in (("output", 0), ("ctas", 1)):
        if key not in span:
            continue
        v = span[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < least:
            raise ValueError(f"{label}.span.{key} must be an int >= {least}, got {v!r:.40}")
        out[key] = v
    if "output" not in out:
        raise ValueError(f"{label}.span.output is required: the output each CTA writes its "
                         "stamps into")
    return out


def refuse_span_combos(bench: dict, outputs_norm, *, label: str) -> None:
    """What a span cannot go with, refused before any launch: a phased item (its launches run
    back to back in the worker, with no sample to read between them), chained launches, and an
    output that is not a probe (the check launch would judge stamps that change every launch)."""
    span = bench.get("span")
    if span is None:
        return
    if bench.get("phased") not in (None, False):
        raise ValueError(f"{label}.span reads each CTA's stamps after every timed sample, and a "
                         f"phased item ({label}.phased) times its launches back to back with "
                         "none read between them: drop one of them; nothing was run")
    if bench.get("launches", 1) not in (1, "auto"):
        raise ValueError(f"{label}.span: {SPAN_LAUNCHES_WHY}, so give launches 1 (or \"auto\", "
                         "which then picks 1); nothing was run")
    k = span["output"]
    outs = list(outputs_norm or ())
    if not k < len(outs):
        raise ValueError(f"{label}.span.output {k} names no output (the item has "
                         f"{len(outs)}); nothing was run")
    if not (isinstance(outs[k], dict) and outs[k].get("role") == "probe"):
        raise ValueError(f"{label}.span.output {k} must have role \"probe\": its stamps change "
                         "every launch, so the check launch must not judge them; nothing was run")


def _grid_ctas(step, where="the plan's step") -> int:
    """The CTAs of a resolved step's stated grid. A step without one, or with an empty or zero
    one, is refused: the launcher would derive its grid from n and the block
    instead."""
    grid = step.get("grid")
    dims = [] if grid is None else list(grid) if isinstance(grid, (list, tuple)) else [grid]
    if not dims or any(int(g) <= 0 for g in dims):
        raise ValueError(f"benchmark.span: {where} gives no grid of its own ({grid!r}), so the "
                         "launcher would derive one from n and the block; give it its grid, so "
                         "the CTAs that write stamps are known; nothing was run")
    n = 1
    for g in dims:
        n *= int(g)
    return n


def _stamp_pointers(step, output: int) -> list:
    """The pointers to the span output a resolved step is handed: each output ``_Ptr`` or tensor
    map of that index, or one at its start when the step takes the default arguments (no params),
    which pass every output (a step without one writes no record). A raw
    address in a scalar is the caller's, as it is for every other output."""
    params = step.get("params")
    if not params:
        return [0]
    return [int(getattr(p, "offset", 0) or 0) for p in params
            if getattr(p, "kind", None) == "output" and getattr(p, "index", None) == output]


def span_ctas(span: dict, resolved, names=()) -> int:
    """The CTAs whose records the span reads: the grid of the plan's one step left once the
    leading phase-dither steps (``names``: each step's kernel name) are set aside, which
    ``span.ctas`` must then equal; a plan of several other steps must give ``span.ctas``."""
    from kerneltools.phase_dither import DITHER_KERNEL
    names = list(names)
    lead = next((i for i, nm in enumerate(names) if nm != DITHER_KERNEL), len(names))
    steps = list(resolved)[min(lead, len(resolved)):]
    if len(steps) == 1:
        n = _grid_ctas(steps[0])
        if "ctas" in span and int(span["ctas"]) != n:
            # fewer would leave CTAs' records unread and written past the buffer
            raise ValueError(f"benchmark.span.ctas is {span['ctas']}, and the kernel's grid has "
                             f"{n} CTAs; nothing was run")
        return n
    if "ctas" not in span:
        raise ValueError(f"benchmark.span: the plan has {len(steps)} steps besides a phase dither, "
                         "so say how many CTAs write stamps (benchmark.span.ctas); nothing was run")
    return int(span["ctas"])


def check_span_launch(span: dict, resolved, out_specs, *, names=(), gpu_count: int = 1,
                      also=()) -> None:
    """Before the item's first launch, the span output must hold a record for every CTA, as the
    one 64-bit integer type the worker shares with this process, on one GPU: a smaller buffer
    would take writes past its end on the first launch. ``also`` are the resolved steps of the
    item's other launches on the same buffers (an l2_start run's warm_steps)."""
    import torch
    k = span["output"]
    dtype, n = out_specs[k]
    if dtype != torch.int64:
        # a copy-backed output could be neither zeroed nor read here
        raise ValueError(f"benchmark.span.output {k} holds {dtype} elements, and the stamps are "
                         "64-bit integers: give it the spec \"int64;n=...\"; nothing was run")
    ctas = span_ctas(span, resolved, names)
    # every step handed the span output writes a record per CTA of its own grid, from the
    # buffer's start, whichever CTAs the span then reads
    handed = [st for st in list(resolved) + list(also) if _stamp_pointers(st, k)]
    if any(off for st in handed for off in _stamp_pointers(st, k)):
        # the records are read from the buffer's start, and an offset moves every write past
        # them toward the buffer's end
        raise ValueError(f"benchmark.span: a step passes output {k} at an offset, and each CTA "
                         "writes its record at 4 * (linear block index) from the buffer's start: "
                         "pass it at offset 0; nothing was run")
    most = max([ctas] + [_grid_ctas(st, "a step handed the span output") for st in handed])
    words = RECORD_WORDS * most
    if int(n) < words:
        raise ValueError(f"benchmark.span.output {k} holds {n} words, and "
                         f"{words // RECORD_WORDS} CTAs write {words} ({RECORD_WORDS} each); "
                         "nothing was run")
    if gpu_count != 1:
        raise ValueError(f"benchmark.span reads GPU 0's records, and the item runs on {gpu_count} "
                         "GPUs; time it on one; nothing was run")


class SpanReader:
    """One item's span: ``zero()`` before each sample, ``read(i)`` after it, then ``report()``.
    ``current()`` is the item's output views, asked again on each use, as every other reader of
    the outputs does."""

    def __init__(self, torch, current, *, output: int, ctas: int):
        # check_span_launch judged the output before the first launch
        self.torch, self.current, self.output, self.ctas = torch, current, output, ctas
        self.spans_ns: list = []
        self.entry_spreads_ns: list = []
        self.last_exit = None
        self.smids = None
        self.why = None

    def _records(self):
        view = self.current()[self.output]
        return view.reshape(-1)[:RECORD_WORDS * self.ctas].view(self.torch.int64)

    def zero(self) -> None:
        """Every record back to zero, then a sync: the worker's next launch is another process."""
        self._records().zero_()
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def read(self, sample: int) -> None:
        if self.why is not None:
            return
        rec = self._records().cpu().reshape(self.ctas, RECORD_WORDS)
        start, end = rec[:, 0], rec[:, 1]
        bad = ((start <= 0) | (end < start)).nonzero()
        if bad.numel():
            c = int(bad[0, 0])
            self.why = (f"sample {sample}: CTA {c} left entry {int(start[c])} and exit "
                        f"{int(end[c])}; each CTA must write both stamps of its record "
                        f"({RECORD})")
            return
        first, last = int(start.min()), int(end.max())
        if self.last_exit is not None and first <= self.last_exit:
            self.why = (f"sample {sample}: the first entry ({first}) is not after the previous "
                        f"sample's last exit ({self.last_exit}); the stamps are not %globaltimer, "
                        "or a CTA kept an old record")
            return
        self.last_exit = last
        self.spans_ns.append(last - first)
        self.entry_spreads_ns.append(int(start.max()) - first)
        if self.ctas <= MAX_LISTED_CTAS:
            self.smids = [int(s) for s in rec[:, 2].tolist()]

    def report(self) -> dict:
        """The span's statistics in the benchmark's own shape (``median_us``, ``cv``, ...), or
        ``withheld`` and why."""
        from ._bench_format import _format_bench_result
        from kerneltools.ab_verdict import median_of
        out = {"output": self.output, "ctas": self.ctas, "record": RECORD,
               "clock": "%globaltimer"}
        if self.why is not None:
            return dict(out, withheld=self.why)
        if not self.spans_ns:
            return dict(out, withheld="no timed sample was read")
        out.update(_format_bench_result([ns / 1e6 for ns in self.spans_ns], label="Span: "))
        spreads = sorted(self.entry_spreads_ns)
        out["entry_spread_us"] = {"median": median_of(spreads) / 1000.0,
                                  "max": spreads[-1] / 1000.0}
        # the timer's step as the spans show it, as _session_bench._event_resolution_us reads the
        # events': the least difference between two spans that differ (None when none differ)
        vals = sorted(set(self.spans_ns))
        out["tick_ns"] = min((b - a for a, b in zip(vals, vals[1:])), default=None)
        if self.smids is not None:
            out["last_sample_smid"] = self.smids
        return out
