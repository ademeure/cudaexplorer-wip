"""The compact and one-line-per-item summary views of run results."""
import math
import re
from types import MappingProxyType

# Compact folds metadata only; it keeps full identity and every echo a caller can verify.
_COMPACT_FOLD = frozenset({"kind", "mode", "timings", "security",
                           "handler_duration_s"})
_COMPACT_ENVELOPE_FOLD = ("handler_duration_s", "worker_s", "server_s",
                          "backend_s", "handoff_s", "batch_glue_s",
                          "clock_sample_s", "seed_memo_s")
_COMPACT_TIMINGS = ("session_s", "layout_s", "seed_s", "run_s", "readback_s",
                    "repeat_s", "benchmark_s", "compiled_s", "numscope_s",
                    "page_side_s", "input_sha256_s")


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _slice_of(e) -> "tuple[int, int] | None":
    off, end = e.get("return_offset"), e.get("return_end")
    if _is_int(off) and _is_int(end) and off > 0:
        return off, end
    return None


def _meta_line(r: dict) -> str:
    parts = []
    gpu = r.get("gpu") if isinstance(r.get("gpu"), dict) else {}
    clocks = gpu.get("clocks_mhz") if isinstance(gpu.get("clocks_mhz"), dict) else {}
    cur = clocks.get("current") if isinstance(clocks.get("current"), dict) else {}
    top = clocks.get("max") if isinstance(clocks.get("max"), dict) else {}
    if _is_num(cur.get("sm")):
        # NVML clocks sampled after the batch are not under-load clocks.
        when = (["after the batch, not under load"]
                if clocks.get("scope") == "post_batch" else [])
        when += [f"max {top['sm']}"] if _is_num(top.get("sm")) else []
        parts.append(f"sm clock {cur['sm']} MHz"
                     + (f" ({'; '.join(when)})" if when else ""))
    t = r.get("timings") if isinstance(r.get("timings"), dict) else {}
    if _is_num(t.get("container_total_s")):
        split = ", ".join(f"{k[:-2]} {t[k]:.3g}" for k in _COMPACT_TIMINGS
                          if _is_num(t.get(k)))
        parts.append(f"worker {t['container_total_s']:.3g} s"
                     + (f" ({split})" if split else ""))
    if _is_num(r.get("handler_duration_s")):
        parts.append(f"handler {r['handler_duration_s']:.3g} s")
    sec = r.get("security") if isinstance(r.get("security"), dict) else {}
    if sec.get("container"):
        parts.append(str(sec["container"]))
    return " | ".join(parts)


def _compact_result(r):
    """Fold fixed metadata into 'meta' right after ok; identity, unknown keys
    and meaningful transform/placement echoes stay."""
    if not isinstance(r, dict):
        return r
    transformed = isinstance(r.get("inputs_transform"), list) and any(
        x is not None for x in r["inputs_transform"])
    out: dict = {}
    for k, v in r.items():
        if k in _COMPACT_FOLD or (k == "mlop" and not (
                isinstance(v, dict) and v.get("placed"))) or (
                k == "input_transform_schema" and not transformed):
            continue
        if k == "gpu" and isinstance(v, dict):
            v = {gk: gv for gk, gv in v.items() if gk != "clocks_mhz"}
        if k == "compiled":
            v = _sass_by_reference(v)
        out[k] = v
        if k == "ok":
            out["meta"] = _meta_line(r)
    out.setdefault("meta", _meta_line(r))
    return out


_SASS_LEFT_OUT = ("left out of the compact reply ({n} bytes of SASS): "
                  "compact: false returns it (on this call, or on batch_result "
                  "for a pending one)")
_COMPACT_SHARED = ("gpu", "kernels")
_COMPACT_SHARED_NOTE = ("every item's {keys} are these, whole; each item "
                        "leaves them out")


def _sass_by_reference(compiled):
    if not isinstance(compiled, dict) or not isinstance(compiled.get("cubins"), list):
        return compiled
    rows = []
    for row in compiled["cubins"]:
        if isinstance(row, dict) and row.get("sass"):
            n = row.get("sass_bytes")
            n = n if _is_num(n) else len(str(row["sass"]).encode())
            row = dict(row, sass=_SASS_LEFT_OUT.format(n=n))
        rows.append(row)
    return dict(compiled, cubins=rows)


def _share_blocks(results: list) -> tuple[list, dict]:
    """Print a gpu/kernels block once when every item has the same nonempty one."""
    if len(results) < 2 or not all(isinstance(r, dict) for r in results):
        return results, {}
    shared = {}
    for key in _COMPACT_SHARED:
        first = results[0].get(key)
        if first and all(key in r and r[key] == first for r in results):
            shared[key] = first
    if not shared:
        return results, {}
    results = [{k: v for k, v in r.items() if k not in shared} for r in results]
    return results, {"note": _COMPACT_SHARED_NOTE.format(
        keys=" and ".join(shared)), **shared}


def _compact_envelope(env: dict) -> dict:
    out: dict = {}
    for k, v in env.items():
        if k in _COMPACT_ENVELOPE_FOLD:
            continue
        if k == "results" and isinstance(v, list):
            out[k], shared = _share_blocks([_compact_result(r) for r in v])
            if shared:
                out["shared"] = shared
            continue
        out[k] = v
    split = [f"{k[:-2]} {env[k]:.3g}" for k in _COMPACT_ENVELOPE_FOLD
             if _is_num(env.get(k))]
    if split:
        out["meta"] = "server time (s): " + ", ".join(split)
    return out


_SUMMARY_SHAS = 4
#: more references than this to one note on one line become "<note>x<n>"
_SUMMARY_SAME_NOTE = 3
# The final MCP JSON, measured, stays under 40 KB: inside the client's ~50 KB text budget.
SUMMARY_CAP_BYTES = 40_000
_SUMMARY_NOTE_CHARS = 200
# Note texts that differ only in their numbers share one template.
_NOTE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_BENCH_INFO = ("headline", "l2_note")
_BENCH_MARKS = MappingProxyType({"withheld": "timing withheld",
                                 "seed_note": "seeds drift"})
_VERIFY_MARKS = MappingProxyType({"unchecked": "timing unchecked",
                                  "rewrite_unchecked": "timing partly unchecked",
                                  "warning": "timing warning",
                                  "why": "timing check failed",
                                  "hint": "timing check failed",
                                  "skipped": "timing not checked"})
_HEAD_MARKS = ("error", "not ok")
_SCAN_TEXT_KEYS = ("error", "warning", "why", "unchecked", "withheld")
_SCAN_INFO_PATHS = ("benchmark.launches_auto.why",
                    "benchmark.vs_reference.why",
                    "coredump.why")
_VS_INFO = ("caveat", "inconclusive")
_SUMMARY_FREE_CHARS = 80
_SUMMARY_MARK_CHARS = 60
_SUMMARY_MARKS = 8
_SUMMARY_COUNTS = (
    "items_ok counts the items whose ok is true. items_with_caveats counts "
    "the items, ok or not, whose line names a caveat: an error or a not-ok "
    "result, a timing unchecked, withheld, not checked or with a warning, "
    "a sanitizer finding or a run the sanitizer did not cover "
    "(UNSANITIZED), a warning, a board other than the one asked for (gpu "
    "mismatch), an unstable or wrong repeat, a failed compare, an output "
    "cut short, nan or inf in output values, and at any depth an ok or "
    "passed that is false, a stable false, a wrong true, an error count, "
    "sanitizer faults, or an error, warning, why, unchecked or withheld text.")
_SUMMARY_NOTES_KEY = (
    "A line's 'notes 0 1(602) 2x128' names shared.notes 0 as it is, "
    "shared.notes 1 with {1} = 602, and note 2 128 times (its values are in "
    "compact=false): notes that differ only in their numbers are listed once.")
SUMMARY_LEAVES_OUT = (
    "The lines leave out output data and values, benchmark stats other "
    "than median and cv, kernels' cubin_sha256, seeds, logs, sanitizer "
    "faults, timings, tracebacks and every other field, and cut names and "
    f"errors to {_SUMMARY_FREE_CHARS} characters")


def _first_words(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] if " " in text[:limit] else text[:limit]
    return cut + " ..."


def _said(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _non_finite(v) -> str | None:
    if isinstance(v, float) and v != v:
        return "nan"
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return "inf"
    if isinstance(v, str) and v.strip().lower() in ("nan", "inf", "-inf", "+inf"):
        return "nan" if "nan" in v.lower() else "inf"
    return None


def _scan(r) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Nested failure flags and texts, and nonfinite output previews; the
    top-level ok/error belong to the line head."""
    flags: list = []
    texts: list = []

    def walk(obj, keys):
        path = ".".join(k for k in keys if isinstance(k, str))
        if isinstance(obj, list):
            for j, x in enumerate(obj):
                walk(x, keys + [j])
            return
        if not isinstance(obj, dict):
            return
        at = path or "result"
        for k, v in obj.items():
            k = str(k)
            if k in ("ok", "passed") and v is False and path:
                flags.append((path, f"{at} failed"))
            elif k == "stable" and v is False:
                flags.append((path, f"{at} unstable"))
            elif k == "wrong" and v is True:
                flags.append((path, f"{at} wrong"))
            elif k == "error_count" and _is_num(v) and v > 0:
                flags.append((path, f"{at} errors {v:g}"))
            elif k == "faults" and isinstance(v, list) and v:
                flags.append((path, f"{at} faults {len(v)}"))
            elif k == "faults_truncated" and v is True:
                flags.append((path, f"{at} faults cut"))
            elif k in _SCAN_TEXT_KEYS and _said(v) and path:
                here = f"{path}.{k}"
                texts.append((here, v))
                if here not in _SCAN_INFO_PATHS:
                    flags.append((here, here))
            elif (k in ("values", "head_values") and isinstance(v, list)
                  and keys[:1] == ["outputs"]):
                found = {x for x in map(_non_finite, v) if x}
                kinds = [x for x in ("nan", "inf") if x in found]
                if kinds:
                    idx = next((x for x in reversed(keys) if isinstance(x, int)), 0)
                    flags.append((f"{path}.{k}", f"{'/'.join(kinds)} in out {idx}"))
            if isinstance(v, (dict, list)):
                walk(v, keys + [k])
    walk(r, [])
    return flags, texts


def _item_notes(r) -> list[tuple[str, str]]:
    return _review_result(r)[0]


def _named(r: dict) -> list[tuple[str, str]]:
    """Named caveat markers, each with the path it covers so the recursive
    scan does not repeat it."""
    out: list = []
    if r.get("error") or r.get("error_type"):
        out.append(("error", ""))
    elif r.get("ok") is not True:
        out.append(("not ok", ""))
    b = r.get("benchmark")
    if isinstance(b, dict):
        v = b.get("verify")
        if _said(b.get("withheld")):
            out.append(("timing withheld", "benchmark"))
        if _said(b.get("seed_note")):
            out.append(("seeds drift", "benchmark.seed_note"))
        if b.get("pool_overlap"):
            # a worker of the pool started or exited inside the timed window
            out.append(("pool overlap", "benchmark.pool_overlap"))
        if not _said(b.get("withheld")):
            said = [k for k in _VERIFY_MARKS if isinstance(v, dict) and _said(v.get(k))]
            if not isinstance(v, dict) or ("ok" not in v and not said):
                out.append(("timing not checked", "benchmark.verify"))
            else:
                if "ok" in v and v["ok"] is None:
                    out.append(("timing unchecked", "benchmark.verify.ok"))
                elif "ok" in v and v["ok"] is not True:
                    out.append(("timing check failed", "benchmark.verify"))
                out += [(_VERIFY_MARKS[k], f"benchmark.verify.{k}") for k in said]
    san = r.get("sanitizer")
    if isinstance(san, dict) and san.get("status") != "clean":
        status = san.get("status")
        if status == "errors":
            n = san.get("error_count")
            n = n if _is_num(n) and n else len(san.get("faults") or []) or "some"
            out.append((f"sanitizer: {n} error" + ("" if n == 1 else "s"), "sanitizer"))
        elif status == "unavailable":
            out.append(("UNSANITIZED", "sanitizer"))
        elif status == "truncated":
            out.append(("sanitizer: report cut short", "sanitizer"))
        else:
            out.append((f"sanitizer: {status or 'no status'}", "sanitizer"))
    core = r.get("coredump")
    if isinstance(core, dict) and core.get("captured") is True:
        exc = core.get("exception")
        out.append((f"coredump: {exc}" if _said(exc) and core.get("summary")
                    else "coredump: not summarized", "coredump"))
    warns = r.get("warnings")
    if isinstance(warns, list) and warns:
        out.append((f"{len(warns)} warning" + ("" if len(warns) == 1 else "s"),
                    "warnings"))
    if _said(_dict(r.get("gpu")).get("note")):
        out.append(("gpu mismatch", "gpu.note"))
    rep = _dict(r.get("repeat"))
    if rep.get("stable") is False:
        out.append((f"repeat {rep.get('runs', '?')} unstable", "repeat"))
    if rep.get("wrong"):
        out.append(("repeat wrong", "repeat"))
    if _dict(r.get("compare")).get("pass") is False:
        out.append(("compare FAIL", "compare"))
    outs = r.get("outputs") if isinstance(r.get("outputs"), list) else []
    cut = sum(1 for o in outs if isinstance(o, dict) and o.get("truncated") is True)
    if cut:
        out.append(("out cut" if cut == 1 else f"{cut} outs cut", "outputs.truncated"))
    return out


def _under(path: str, cover: str) -> bool:
    return bool(cover) and (path == cover or path.startswith(cover + "."))


def _review_result(r) -> tuple[list, list]:
    """(notes, caveats): one review feeds both the shared notes and every
    summary cut's caveat verdict."""
    if not isinstance(r, dict):
        return [], [("not ok", "")]
    flags, texts = _scan(r)
    b = _dict(r.get("benchmark"))
    v = _dict(b.get("verify"))
    notes = [(f"benchmark.{k}", b[k]) for k in (*_BENCH_INFO, *_BENCH_MARKS)
             if _said(b.get(k))]
    notes += [(f"benchmark.verify.{k}", v[k]) for k in _VERIFY_MARKS if _said(v.get(k))]
    vs = _dict(b.get("vs_reference"))
    notes += [(f"benchmark.vs_reference.{k}", vs[k]) for k in _VS_INFO if _said(vs.get(k))]
    warns = r.get("warnings")
    notes += [("warnings", w) for w in (warns if isinstance(warns, list) else [])
              if _said(w)]
    for label, source in (("gpu.note", r.get("gpu")), ("sanitizer.note", r.get("sanitizer"))):
        if _said(_dict(source).get("note")):
            notes.append((label, _dict(source)["note"]))
    seen_texts = {text for _label, text in notes}
    notes += [(label, text) for label, text in texts if text not in seen_texts]
    caveats = _named(r)
    covers = [path for _marker, path in caveats]
    caveats += [(_cut(marker, _SUMMARY_MARK_CHARS), path) for path, marker in flags
                if not any(_under(path, cover) for cover in covers)]
    seen_markers = set()
    caveats = [pair for pair in caveats
               if not (pair[0] in seen_markers or seen_markers.add(pair[0]))]
    return notes, caveats


def _caveats(r) -> list[str]:
    return [marker for marker, _path in _review_result(r)[1]]


def _cut(text, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."


def _note_table(notes_by_item: list) -> tuple[list[str], list[list[tuple]]]:
    """Group notes that differ only in their numbers under one template; only
    the positions that vary become reference slots."""
    groups: dict = {}
    per_item = []
    split: dict = {}                   # one text, split once (items repeat it)
    for notes in notes_by_item:
        mine = []
        for label, text in notes:
            if text not in split:
                split[text] = (tuple(_NOTE_NUMBER.split(text)),
                               tuple(_NOTE_NUMBER.findall(text)))
            parts, nums = split[text]
            g = groups.setdefault(parts, {"label": label, "seen": {}})
            g["seen"].setdefault(nums, None)
            mine.append((parts, nums))
        per_item.append(mine)
    texts, slots, index = [], {}, {}
    for parts, g in groups.items():
        seen = list(g["seen"])
        first = seen[0]
        vary = [j for j in range(len(first))
                if any(other[j] != first[j] for other in seen)]
        names = {j: "{%d}" % (m + 1) for m, j in enumerate(vary)}
        text = parts[0] + "".join(names.get(j, first[j]) + parts[j + 1]
                                  for j in range(len(first)))
        index[parts] = len(texts)
        slots[parts] = vary
        texts.append(f"{g['label']}: {text}")
    refs = []
    for mine in per_item:
        out = []
        for parts, nums in mine:
            ref = (index[parts], tuple(nums[j] for j in slots[parts]))
            if ref not in out:             # one text under two keys
                out.append(ref)
        refs.append(out)
    return texts, refs


def _refs_text(refs: list[tuple], values: bool) -> str:
    counts: dict = {}
    for idx, _vals in refs:
        counts[idx] = counts.get(idx, 0) + 1
    out, done = [], set()
    for idx, vals in refs:
        n = counts[idx]
        if n > _SUMMARY_SAME_NOTE or not values:
            if idx not in done:
                out.append(f"{idx}x{n}" if n > 1 else str(idx))
                done.add(idx)
        else:
            out.append(str(idx) + (f"({' '.join(vals)})" if vals else ""))
    return " ".join(out)


def _summary_line(i: int, r, refs: list[tuple], *, values: bool = True,
                  notes: bool = True, review=None) -> str:
    if not isinstance(r, dict):
        return f"#{i} not ok: not a result ({type(r).__name__})"
    ks = r.get("kernels") if isinstance(r.get("kernels"), list) else []
    fn = _cut("+".join(_cut(k.get("function"), _SUMMARY_FREE_CHARS) for k in ks
                       if isinstance(k, dict) and k.get("function")) or "?",
              _SUMMARY_FREE_CHARS)
    cav = _review_result(r)[1] if review is None else review[1]
    shown = [m for m, _p in cav if m not in _HEAD_MARKS]
    parts = shown[:_SUMMARY_MARKS]
    if len(shown) > _SUMMARY_MARKS:
        parts.append(f"+{len(shown) - _SUMMARY_MARKS} more caveats")

    def clear(block):              # no caveat at or under this block
        return not any(p == block or p.startswith(block + ".") for _m, p in cav)
    if _dict(r.get("sanitizer")).get("status") == "clean" and clear("sanitizer"):
        parts.append("sanitizer clean")
    if r.get("error") or r.get("error_type"):
        err = _first_words(r.get("error") or "", _SUMMARY_FREE_CHARS)
        etype = _cut(r.get("error_type") or "error", _SUMMARY_FREE_CHARS // 2)
        head = f"#{i} error {fn}: {etype}: {err}"
    else:
        word = "ok" if r.get("ok") is True else "not ok"
        head = f"#{i} {word} {fn}"
        b = _dict(r.get("benchmark"))
        med = b.get("median_us")
        if not _is_num(med) and _is_num(b.get("median_ms")):
            med = b["median_ms"] * 1e3
        if _is_num(med):
            from kernelbox._bench_format import plan_steps
            steps = plan_steps(b.get("headline"))
            parts.append(f"median {_sig5(med)} us"
                         + (f" per plan ({steps} steps)" if steps else ""))
        if _is_num(b.get("cv")):
            parts.append(f"cv {b['cv']:.2g}")
        vs = _vs_word(b.get("vs_reference"))
        if vs:
            parts.append(vs)
    outs = [o for o in (r.get("outputs") if isinstance(r.get("outputs"), list)
                        else []) if isinstance(o, dict)]
    if outs:
        more = len(outs) - _SUMMARY_SHAS
        parts.append("out " + " ".join(_out_word(o) for o in outs[:_SUMMARY_SHAS])
                     + (f" +{more} more" if more > 0 else ""))
    rep = _dict(r.get("repeat"))
    if rep.get("stable") is True and clear("repeat"):
        parts.append(f"repeat {_cut(rep.get('runs', '?'), 12)} stable")
    tol = _tol_word(rep)
    if tol:
        parts.append(tol)
    if _dict(r.get("compare")).get("pass") is True and clear("compare"):
        parts.append("compare pass")
    if refs and notes:
        parts.append("notes " + _refs_text(refs, values))
    sep = ", " if head.startswith(f"#{i} error") else ": "
    return head + sep + ", ".join(parts) if parts else head


def _sig5(x: float) -> str:
    """Five significant plain digits: rounded scientific notation hides ranking differences."""
    if not math.isfinite(x) or x == 0:
        return f"{x:g}"
    return f"{x:.{max(0, 4 - math.floor(math.log10(abs(x))))}f}"


def _short_float(x) -> str:
    if not _is_num(x):
        return "?"
    if x == 0:
        return "0"
    m, _e, ex = f"{x:.1e}".partition("e")
    return f"{m}e{int(ex)}"


def _tol_word(rep: dict) -> str | None:
    tol = rep.get("tolerance") if isinstance(rep, dict) else None
    if not isinstance(tol, dict):
        return None
    worst = [v for v in _dict(tol.get("max_abs")).values() if _is_num(v)]
    n_bad = sum(v for v in _dict(tol.get("n_bad")).values() if _is_num(v))
    max_abs = _short_float(max(worst)) if worst else "?"
    if tol.get("ok") is True:
        return f"tol ok max_abs {max_abs}"
    if tol.get("ok") is False:
        return f"tol FAIL n_bad {n_bad:g}"
    if tol.get("judged") is False:
        return f"tol not judged n_bad {n_bad:g} max_abs {max_abs}"
    return "tol no verdict"


def _vs_word(v) -> str | None:
    if not isinstance(v, dict):
        return None
    k = v.get("item")
    head = f"vs #{k}" if isinstance(k, int) and not isinstance(k, bool) else "vs ?"
    call = v.get("call")
    if call is None:
        return f"{head} no call"
    word = f"{head} {_cut(call, 16)}"
    if _is_num(v.get("delta_pct")):
        extra = [f"noise {v['noise_pct']:.2g}%"] if _is_num(v.get("noise_pct")) else []
        if v.get("launch_differs"):
            extra.append("plans differ")
        word += f" {v['delta_pct']:+.3g}%" + (f" ({', '.join(extra)})" if extra else "")
    return word


def _out_word(o: dict) -> str:
    word = str(o.get("sha256") or "?")[:12]
    sl = _slice_of(o)
    return word + (f"[{sl[0]}:{sl[1]})" if sl else "")


def _summary_size(out: dict) -> int:
    import pydantic_core
    return len(pydantic_core.to_json(out, fallback=str, indent=2))


_SUMMARY_CUTS = (
    (True, True, False, None),
    (False, True, False,
     "To fit, the lines name their notes without their own numbers ({1}, "
     "...)"),
    (False, False, True,
     "To fit, the lines name no notes and each shared note is cut to its "
     f"first {_SUMMARY_NOTE_CHARS} characters"),
)


def _summary_envelope(env: dict, *, full: str) -> dict:
    """Counts, shared notes and GPU, and one line per item, under SUMMARY_CAP_BYTES
    of final JSON: details are cut in _SUMMARY_CUTS order, then tail lines."""
    results = env.get("results")
    if not isinstance(results, list):
        return _compact_envelope(env)
    reviews = [_review_result(r) for r in results]
    notes, refs = _note_table([notes for notes, _caveats in reviews])
    shared: dict = {}
    # Only the scalar GPU identity is shared; clocks and facts stay in the full view.
    gpus = [r.get("gpu") for r in results
            if isinstance(r, dict) and isinstance(r.get("gpu"), dict)]
    idents = [{k: v for k, v in g.items()
               if k != "note" and not isinstance(v, (dict, list))} for g in gpus]
    if idents and all(g == idents[0] for g in idents):
        shared["gpu"] = idents[0]
    elif idents:
        shared["gpu"] = "differs by item: the full view shows each"
    ok = sum(1 for r in results if isinstance(r, dict) and r.get("ok") is True)
    counts = {"items_ok": ok, "items_failed": len(results) - ok,
              "items_with_caveats": sum(bool(caveats) for _notes, caveats in reviews),
              "counts": _SUMMARY_COUNTS}
    base = _compact_envelope({k: v for k, v in env.items() if k != "results"})

    def build(lines, notes_now, cut):
        sh = dict(shared)
        if notes_now:
            sh["notes"] = notes_now
            sh["notes_key"] = _SUMMARY_NOTES_KEY
        add = {**counts, "summary": lines, "shared": sh, "full": full}
        if cut:
            add["cut"] = cut
        out: dict = {}
        for k, v in base.items():
            out[k] = v
            if k == "ok":                    # the counts and lines right after ok
                out.update(add)
        out.update({k: v for k, v in add.items() if k not in out})
        return out

    for values, with_refs, cut_notes, why in _SUMMARY_CUTS:
        lines = [_summary_line(i, result, refs[i], values=values,
                               notes=with_refs, review=reviews[i])
                 for i, result in enumerate(results)]
        notes_now = ([_first_words(n, _SUMMARY_NOTE_CHARS) for n in notes]
                     if cut_notes else notes)
        cut = (f"{why}; compact: false returns them whole." if why else None)
        out = build(lines, notes_now, cut)
        if _summary_size(out) <= SUMMARY_CAP_BYTES:
            return out
    why = ("To fit, the shared notes are left out and the lines name none; "
           "compact: false returns them whole.")
    keep = len(lines)
    out = None
    while keep > 0:
        more = len(lines) - keep
        out = build(lines[:keep], None, why)
        if more:
            out["more_items"] = (f"{more} more items (#{keep} to "
                                 f"#{len(lines) - 1}): compact: false with "
                                 f"item: [{keep}, ...] returns them under "
                                 "max_bytes.")
        if _summary_size(out) <= SUMMARY_CAP_BYTES:
            return out
        # each line is about the same size: jump close, then step
        over = _summary_size(out) - SUMMARY_CAP_BYTES
        per = max(1, _summary_size(lines[:keep]) // keep)
        keep = max(0, min(keep - 1, keep - over // per))
    n = len(results)
    return {"ok": env.get("ok"), "submission_id": env.get("submission_id"),
            "count": n, **counts, "summary": [],
            "cut": ("To fit, this reply keeps only its counts: the envelope, "
                    "the notes and the lines are left out; compact: false "
                    "returns them whole."),
            "more_items": (f"{n} more items (#0 to #{n - 1}): compact: false "
                           "with item: [0, ...] returns them under max_bytes."
                           if n else "no items"),
            "full": _cut(full, 1000)}
