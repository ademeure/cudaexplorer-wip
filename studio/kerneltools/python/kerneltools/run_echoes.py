"""Check that each ``run_cubin@1`` result answers its request.

The request vocabulary loads only the standard library. KernelScope checks its own runs with
:func:`check_echoes` in ``serve/program_ops.py`` and :func:`bench_key_echo_refusal` in ``mcp_result.py``.
KernelBox re-exports the checks, :class:`RemoteRunError`, redaction and element sizes through
``kernelbox.remote_run``.
"""
from __future__ import annotations

import re
import types


# Read-only, as every table seed_patterns takes from here is: the seed generator's token compares
# them as objects, so a change in place must be impossible.
ELEM_BYTES = types.MappingProxyType({"f32": 4, "f64": 8, "i32": 4, "u32": 4, "i64": 8, "u64": 8,
                                     "f16": 2, "bf16": 2, "i16": 2, "u16": 2, "i8": 1, "u8": 1})

# An output spec's long dtype spellings -> the storage element. It lives here, with no NumPy, so that
# the KernelBox MCP router can read a spec's element at submit time without importing NumPy on its
# event loop; kerneltools.seed_patterns takes these same tables and check_elem.
LONG_ELEM_SPELLINGS = types.MappingProxyType({
    "float32": "f32", "float": "f32", "float64": "f64", "double": "f64",
    "float16": "f16", "half": "f16", "bfloat16": "bf16",
    "int32": "i32", "int": "i32", "uint32": "u32",
    "int64": "i64", "long": "i64", "uint64": "u64",
    "int16": "i16", "uint16": "u16", "int8": "i8", "uint8": "u8",
})

LEGACY_PATTERNS = ("zero", "lis", "constant", "linspace", "seq", "randn",
                   "randbytes", "bits", "rand", "perm", "randint",
                   "offsets")
AWQ_PATTERNS = ("u4_awq", "u4_awq_scales", "u4_awq_zeros")
QUANT_PATTERNS = ("e4m3_randn", "e4m3_randn_scales", "e4m3_uniform",
                  "e2m1_randn", "e2m1_randn_scales", "e2m1_uniform",
                  "q2_randn", "q2_randn_scales", "q2_uniform",
                  "ue8m0", "e5m2",
                  "nvfp4_randn", "nvfp4_randn_scales",
                  "e4m3_f32_randn", "e4m3_f32_randn_scales") + AWQ_PATTERNS
PATTERNS = LEGACY_PATTERNS + QUANT_PATTERNS
TUNING_KEYS = ("fast", "wrap")
TUNING_VALUES = ("fast:mix",)


def check_elem(elem, *, label: str = "seed") -> str:
    """``elem`` in its short spelling, or the refusal. The worker and the MCP
    router's submit check both read elems through here without importing NumPy,
    so they say the exact same words."""
    if isinstance(elem, str):
        if elem in ELEM_BYTES:
            return elem
        if elem in LONG_ELEM_SPELLINGS:
            return LONG_ELEM_SPELLINGS[elem]
    msg = (f"{label}: pattern seed needs 'elem' (one of {sorted(ELEM_BYTES)}, or "
           f"the output-spec spelling of one: {sorted(LONG_ELEM_SPELLINGS)}), "
           f"got {elem!r}")
    key = elem.strip().lower() if isinstance(elem, str) else None
    short = key if key in ELEM_BYTES else LONG_ELEM_SPELLINGS.get(key)
    if short is not None:
        msg += f"; names are lowercase, so write 'elem': '{short}'"
    elif key == "bool":
        msg += ("; a recipe has no bool elem: a bool output stores one byte "
                "per element, so write 'elem': 'u8' with values 0 and 1")
    raise ValueError(msg)


class RemoteRunError(Exception):
    """A refusal or failure with its ``stage`` (``spec``, ``target``,
    ``setup``, the ``mcp-*`` stages, ``boundary``, ``capability``, ``run``,
    ``echo``). Message and hint are stored with URLs redacted."""

    def __init__(self, stage: str, message: str, *, hint: str | None = None):
        super().__init__(redact(message))
        self.stage = stage
        self.hint = redact(hint) if hint else hint

    def to_payload(self) -> dict:
        return {"ok": False, "stage": self.stage, "error": str(self),
                **({"hint": self.hint} if self.hint else {})}


_URL_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s?#@]*@)?([^/\s?#]*)"
                     r"([^\s?#]*)(\?[^\s#]*)?(#\S*)?")


def redact(text) -> str:
    """``text`` with each URL's userinfo, query and fragment replaced; the
    scheme, host, port and path that name a server stay."""
    def one(m):
        scheme, userinfo, host, path, query, frag = m.groups()
        return (scheme + ("<redacted>@" if userinfo else "") + host + path
                + ("?<redacted>" if query else "") + ("#<redacted>" if frag else ""))
    return _URL_RE.sub(one, str(text))


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


# the benchmark statistics read here; a reply missing one is refused, never zero
BENCH_FIELDS = ("iters", "mean_ms", "median_ms", "min_ms", "max_ms",
                "variance_ms2", "mean_ci95_ms")


def _count(v, least=0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= least


def _bad_stats(block, *, span=False):
    """A span reports elapsed times. A whole benchmark can also report signed differences."""
    from kerneltools.power import finite_number

    bad = []
    for key in BENCH_FIELDS:
        raw = block.get(key)
        value = finite_number(raw)
        if value is None:
            bad.append(key)
        elif key == "iters":
            # Spans can write every field as a float, including the sample count.
            if not _count(raw, 1) and not (span and value >= 1 and value.is_integer()):
                bad.append(key)
        elif value < 0 and (span or key in ("variance_ms2", "mean_ci95_ms")):
            bad.append(key)
    return bad


def _names_the_last_launch(echo, bench) -> bool:
    """A last-launch echo names the block's last timed launch: its place in the sample is the
    block's launches_per_sample, and its sample the block's last, iters minus 1. A block that went
    through KernelScope's bench_dither (it carries ``dithered``, ``dither`` or on_the_tick
    "guard", the last when the phase guard failed) counts only the samples its outlier cut kept,
    so there the sample is at least iters minus 1; a withheld block carries no iters."""
    sample, place = echo.get("sample"), echo.get("launch_in_sample")
    launches = bench.get("launches_per_sample", 1)
    if not (_count(sample) and _count(place, 1) and _count(launches, 1)) or place != launches:
        return False
    if "iters" not in bench:
        return bool(bench.get("withheld"))
    n = bench["iters"]
    if not _count(n, 1):
        return False
    cut = "dithered" in bench or "dither" in bench or bench.get("on_the_tick") == "guard"
    return sample + 1 >= n if cut else sample == n - 1


def _judged_the_last_launch(echo, bench) -> bool:
    """...with its verdict, and a verdict that is no pass leaves the block's verify no pass."""
    if "ok" not in echo or (echo["ok"] is not None and type(echo["ok"]) is not bool):
        return False
    if echo["ok"] is not True and (bench.get("verify") or {}).get("ok") is True:
        return False
    return _names_the_last_launch(echo, bench)


# benchmark keys whose effect only their echo shows: (key, the echo's path in the result's
# benchmark, what the echo must say of the block, what a result without it means). KernelBox
# echoes each whenever it honoured the key, withheld timings included, so a missing, empty or
# contradicting echo is the only sign of a server that dropped or changed it.
BENCH_KEY_ECHOES = (
    ("verify_last_launch", ("verify", "last_launch"), _judged_the_last_launch,
     "the last timed launch was not checked"),
    ("readback_last_launch", ("readback_last_launch",), _names_the_last_launch,
     "the outputs may be the first launch's, not the last timed launch's"),
)


def _span_echo_refusal(asked, benchmark) -> str | None:
    """benchmark.span (KernelBox's _bench_span.py): the echo names the output asked for, and
    carries the block's statistics unless it, or the block, says why they were withheld."""
    node = benchmark.get("span") if isinstance(benchmark, dict) else None
    if not isinstance(node, dict) or node.get("output") != asked.get("output"):
        return (f"asked for benchmark.span over output {asked.get('output')!r} and the result's "
                f"benchmark.span is {node!r:.120}: the span may not be the kernel's own stamps")
    if "ctas" in asked and node.get("ctas") != asked["ctas"]:
        return (f"asked for benchmark.span over {asked['ctas']} CTAs and the result's span counts "
                f"{node.get('ctas')!r}")
    # a span that names a withheld, or a block withheld at all, gives its reason (a bare
    # true is none)
    for path, holder, claims in (("benchmark.span", node, "withheld" in node),
                                 ("benchmark", benchmark,
                                  benchmark.get("withheld") not in (None, False))):
        if not claims:
            continue
        if not isinstance(holder["withheld"], str) or not holder["withheld"].strip():
            return (f"the result's {path}.withheld is {holder['withheld']!r:.40}: a withheld "
                    "span says why")
        return None
    if missing := _bad_stats(node, span=True):
        return (f"the result's benchmark.span lacks finite, non-negative {missing}: a span "
                "without them is no time")
    # a span per timed sample; KernelScope's bench_dither may cut samples from the block only
    n, got = benchmark.get("iters"), node.get("iters")
    cut = "dithered" in benchmark or "dither" in benchmark or benchmark.get("on_the_tick") == "guard"
    if _count(n, 1) and (got < n if cut else got != n):
        return (f"the result's benchmark.span read {got} samples and its block timed {n}: the "
                "span does not describe the timed samples")
    return None


def bench_key_echo_refusal(requested, benchmark) -> str | None:
    """Why a result's ``benchmark`` does not answer a benchmark key in ``requested`` (the item's
    benchmark) that only its echo shows (:data:`BENCH_KEY_ECHOES`, and ``span``), or None. The
    echo must name the block's last timed launch, and a last launch that did not pass must not
    sit under a passing verify; a missing, empty or malformed benchmark answers none of them."""
    if not isinstance(requested, dict):
        return None
    if isinstance(requested.get("span"), dict):
        if (bad := _span_echo_refusal(requested["span"], benchmark)) is not None:
            return bad
    if isinstance(requested.get("pre_steps"), list):
        # KernelBox's benchmark.pre_steps: the echo counts the steps that ran before each launch
        node = benchmark.get("pre_steps") if isinstance(benchmark, dict) else None
        if not isinstance(node, dict) or node.get("steps") != len(requested["pre_steps"]):
            return (f"asked for {len(requested['pre_steps'])} benchmark.pre_steps and the result's "
                    f"benchmark.pre_steps is {node!r:.120}: the timed launches may have run "
                    "without them")
        # how often they ran before the timed samples (KernelBox counts its launcher's calls,
        # the check launch's included): once per sample at least, or some samples ran without
        # them, which the warmups' runs cannot hide (a server from before the count omits it)
        n, ran = benchmark.get("iters"), node.get("timed")
        # the check launch runs them too, when the block says it ran
        least = n + 1 if _count(n, 1) and "check_launch_us" in benchmark else n
        if "timed" in node and _count(n, 1) and not (_count(ran, 0) and ran >= least):
            return (f"the result's benchmark.pre_steps ran {ran!r} times before {n} timed "
                    "samples: some samples ran without them")
    for key, path, says, means in BENCH_KEY_ECHOES:
        if requested.get(key) is not True:
            continue
        node = benchmark
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            return (f"asked for benchmark.{key} and the result does not echo "
                    f"benchmark.{'.'.join(path)}: {means}")
        if not says(node, benchmark):
            return (f"asked for benchmark.{key} and the result's benchmark.{'.'.join(path)} "
                    f"{node!r:.120} does not confirm it (its block: iters "
                    f"{benchmark.get('iters')!r}, launches_per_sample "
                    f"{benchmark.get('launches_per_sample')!r}, verify.ok "
                    f"{(benchmark.get('verify') or {}).get('ok')!r}): {means}")
    return None


def _repeat_counts(got: dict, key: str, judged: list) -> dict:
    counts = got.get(key)
    if (not isinstance(counts, dict) or set(counts) != {str(i) for i in judged}
            or not all(_count(n) for n in counts.values())):
        raise RemoteRunError("echo", f"repeat.{key} needs a nonnegative count for each judged output")
    return counts


def _check_repeat_reference(got: dict, asked: dict, judged: list, meta: list) -> None:
    ref = got.get("reference")
    if (not isinstance(ref, dict) or not _count(ref.get("item")) or ref["item"] != asked["item"]
            or ref.get("judge", True) is not asked.get("judge", True)):
        raise RemoteRunError("echo", "repeat.reference does not identify the requested comparison")
    tolerances = ("atol", "rtol")
    has_tolerance = any(asked.get(k) is not None for k in tolerances)
    for key in tolerances:
        # The worker fills the other tolerance with zero when only one is set.
        expected = (asked.get(key) or 0.0) if has_tolerance else None
        if ref.get(key) != expected or isinstance(ref.get(key), bool):
            raise RemoteRunError("echo", f"repeat.reference.{key} does not echo the requested tolerance")
    words = got.get("first_run_wrong_words")
    if not isinstance(words, dict):
        raise RemoteRunError("echo", "asked for a repeat reference compare and "
                             "the result carries no wrong-word counts")
    # A reference compares against fixed bytes. If all launches produced
    # the same output, a clean first launch cannot differ on a later one.
    for i in judged:
        n = words.get(str(i))
        if not _count(n):
            raise RemoteRunError(
                "echo", f"output {meta[i]['name']}: the repeat reference compare "
                f"carries no wrong-word count for it (got {n!r:.40})")
    identical = got["runs"] == 1 or got.get("stable") is True
    for key in ("wrong_runs", "wrong_words"):
        if key in got:
            totals = _repeat_counts(got, key, judged)
            if identical and any(totals[k] and not words[k] for k in totals):
                raise RemoteRunError("echo", f"repeat.{key} contradicts a stable, matching first run")
    # Global reads and numeric tolerances have separate verdicts. Neither
    # can be inferred from counts of differing bytes.
    if (identical and not has_tolerance and not got.get("globals")
            and all(not words[str(i)] for i in judged)
            and (got.get("wrong") is True or got.get("first_wrong_run") is not None)):
        raise RemoteRunError("echo", "repeat reports a mismatch despite stable matching outputs")


def _check_repeat(got, rep: dict, outputs: list, meta: list) -> None:
    runs = rep.get("runs", 1)
    if not isinstance(got, dict) or not _count(got.get("runs"), 1) or got["runs"] != runs:
        raise RemoteRunError("echo", f"asked for repeat.runs={runs} "
                             "and the result does not echo it")
    if runs >= 2 and not isinstance(got.get("stable"), bool):
        raise RemoteRunError(
            "echo", f"asked for repeat.runs={runs} and the result "
            "carries no stability verdict (repeat.stable): whether the "
            "outputs held across the launches is unknown, so they cannot be "
            "judged byte-exact")
    want = rep.get("outputs")
    if want is None:
        # The worker's default leaves out probes and buffers with no return.
        want = [
            i for i, o in enumerate(outputs)
            if not isinstance(o, dict)
            or (o.get("role") != "probe" and (o.get("return") or {}).get("mode") != "none")
        ]
    judged = got.get("judged")
    if (not isinstance(judged, list) or not judged or not all(_count(i) and i < len(meta) for i in judged)
            or len(set(judged)) != len(judged)
            or sorted(judged) != sorted(want)):
        raise RemoteRunError(
            "echo", f"asked the repeat to judge outputs {want} and it judged {judged}")
    if got.get("stable") is True and got.get("first_unstable_run") is not None:
        raise RemoteRunError("echo", "repeat.stable contradicts repeat.first_unstable_run")
    for key in ("unstable_runs", "unstable_words"):
        if key in got:
            counts = _repeat_counts(got, key, judged)
            if got.get("stable") is True and any(counts.values()):
                raise RemoteRunError("echo", f"repeat.stable contradicts repeat.{key}")
    if got.get("stable") is True:
        globals_ = got.get("globals", {})
        if not isinstance(globals_, dict):
            raise RemoteRunError("echo", "repeat.globals must be an object")
        for name, counts in globals_.items():
            if not isinstance(counts, dict) or any(
                    not _count(counts.get(k)) or counts[k] for k in ("unstable_runs", "unstable_words")):
                raise RemoteRunError("echo", f"repeat.stable needs zero instability counts "
                                     f"for module global {name!r}")
    if rep.get("reference") is not None:
        _check_repeat_reference(got, rep["reference"], judged, meta)


def check_echoes(result: dict, item: dict, meta: list) -> None:
    """Refuse a result that does not answer its item: every output with its
    sha256 and size, and every echo it asked for."""
    outs = result.get("outputs")
    if not isinstance(outs, list) or len(outs) != len(meta):
        raise RemoteRunError(
            "echo", "the result carries %s output(s) for the %d requested: a "
            "partial reply cannot vouch for the buffers it left out"
            % (len(outs) if isinstance(outs, list) else "no", len(meta)))
    for m, o in zip(meta, outs):
        want = m["count"] * ELEM_BYTES[m["elem"]]
        sha = o.get("sha256") if isinstance(o, dict) else None
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            # two malformed hashes could compare equal for different bytes
            raise RemoteRunError("echo", f"output {m['name']} came back without "
                                 f"a well-formed sha256 (64 lowercase hex; got "
                                 f"{sha!r:.80})")
        if not _count(o.get("nbytes")) or o["nbytes"] != want:
            raise RemoteRunError(
                "echo", f"output {m['name']} is {o.get('nbytes')} bytes, the "
                f"request was {want} ({m['count']} x {m['elem']})")
    seeds = result.get("seeds")
    if not isinstance(seeds, list) or len(seeds) != len(meta):
        raise RemoteRunError("echo", "the result carries no per-output "
                             "'seeds' echo: this worker may not have applied "
                             "the seeds it was sent")
    for i, (m, echo) in enumerate(zip(meta, seeds)):
        got = echo.get("source") if isinstance(echo, dict) else None
        if got != m["seed_source"]:
            raise RemoteRunError(
                "echo", f"output {m['name']}: sent a {m['seed_source']} seed, "
                f"the worker applied {got!r}")
        if got != "pattern":
            continue
        from rsi_core import digest as _digest
        said = _digest.echo_digest(echo)
        if said is None:
            raise RemoteRunError(
                "echo", f"output {m['name']}: the pattern seed echo carries no "
                "well-formed digest of the bytes it wrote (got "
                f"{echo.get('digest', echo.get('sha256'))!r:.80})")
        sent = ((item.get("outputs") or [{}] * len(meta))[i] or {}).get("seed")
        try:
            asked = (_digest.recipe_digest(sent) if isinstance(sent, dict)
                     else None)
        except ValueError:
            asked = None
        if asked is not None and said != asked:
            raise RemoteRunError(
                "echo", f"output {m['name']}: the worker echoed {said[:23]}… "
                f"for a seed sent with {asked[:23]}…")
    if item.get("cooperative") and result.get("cooperative") is not True:
        raise RemoteRunError("echo", "asked for a cooperative launch and the "
                             "result does not echo one: its grid barriers "
                             "may have been no-ops")
    if item.get("repeat") is not None:
        _check_repeat(result.get("repeat"), item["repeat"], item.get("outputs") or meta, meta)
    if item.get("benchmark") is not None:
        b = result.get("benchmark")
        if not isinstance(b, dict):
            raise RemoteRunError("echo", "asked for a benchmark and the "
                                 "result carries none")
        verify = b.get("verify")
        if result.get("ok") is True and (
                b.get("withheld") or result.get("benchmark_withheld") is True
                or (isinstance(verify, dict) and verify.get("ok") is False)):
            raise RemoteRunError("echo", "the result reports success but its benchmark "
                                 "failed verification or withheld the timings")
        want_n = item["benchmark"].get("launches")
        got_n = b.get("launches_per_sample")
        if want_n is not None and got_n is None and not b.get("withheld"):
            raise RemoteRunError(
                "echo", "asked for benchmark.launches and the result does not "
                "echo launches_per_sample: this server may have timed one "
                "launch per event pair")
        if got_n is not None and not _count(got_n, 1):
            raise RemoteRunError("echo", "benchmark.launches_per_sample must be a positive integer")
        if _count(want_n, 1) and got_n not in (None, want_n):
            raise RemoteRunError(
                "echo", f"asked for {want_n} launches per sample, the result "
                f"says {got_n}")
        bad_key = bench_key_echo_refusal(item["benchmark"], b)
        if bad_key is not None:
            raise RemoteRunError("echo", bad_key)
        if b.get("withheld"):
            # the server's check launch disagreed: no timing rides
            return
        if bad := _bad_stats(b):
            # without a variance a verdict would be judged against an unmeasured zero
            raise RemoteRunError(
                "echo", "the benchmark lacks or garbles " + ", ".join(bad)
                + ": without them its timings cannot be judged")
