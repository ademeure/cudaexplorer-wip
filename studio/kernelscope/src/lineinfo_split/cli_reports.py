"""The verbs that read, compare and explain stored results: *-get, ktime-report/db/sql,
trace-diff, compare, correlate, provenance, explain, match and variants."""
from __future__ import annotations

import collections
import gzip
import json
import os
import re
import shutil
import sys
import zlib
from typing import List, Optional

from . import cli
from .cli import (_EXIT_INPUTS_DIFFER, _EXIT_NOTHING_PAIRED, _EXIT_PARTIAL, ArtifactNameCollision, _dim,
                  _is_webui_data, _print_table, _tdiff_exit)
from .cli_capture import _traced_plan, _traced_plan_launch
from rsi_core import mcp as _mcp


def _register_tdiff(data_dir: str, filename: str, td: dict, body: bytes) -> dict:
    """The diff ``td`` (its bytes ``body``) as a tdiff in the data dir ``data_dir`` -> its row."""
    from . import captures, items
    s, a, b = td["summary"], td["a_meta"], td["b_meta"]
    with items.heads.kernel_write(data_dir, str(a['kernel']), maker=True):
        return captures.publish_tdiff(data_dir, filename, body, {
            "name": f"{a['kernel']} vs {b['kernel']}", "a": a["kernel"], "b": b["kernel"],
            "identical": s["identical"], "complete": s.get("complete", True), "partial": s.get("partial"),
            "inputs": s.get("inputs"), "threads_diverged": s["threads_diverged"],
            "first_line": (s["first_diff"]["line"] if s["first_diff"] else None),
            "n_compared": s.get("n_compared"), "verdict": s.get("verdict")}, kernel=str(a["kernel"]))


def cmd_sass_trace_get(args) -> int:
    from .sasstrace import page as _page
    from .sasstrace.model import SasstraceError
    as_ = getattr(args, "as_", None)
    collapse, compact = getattr(args, "collapse_uniform", False), getattr(args, "compact", False)
    if (as_ or collapse) and args.format == "columns":
        print("sass-trace-get: --as and --collapse-uniform decode records; columns is the tab's wire form of "
              "the raw words: use --format rows, jsonl, csv or table")
        return 2
    if collapse and args.format == "csv":
        print("sass-trace-get: csv keeps one column per lane; --collapse-uniform needs --format rows, "
              "jsonl or table")
        return 2
    if compact and args.format not in ("rows", "columns"):
        print("sass-trace-get: --compact applies to --format rows and columns (jsonl is always compact)")
        return 2
    try:
        doc, decoded, page = _sass_trace_page(args)
    except (OSError, ValueError, KeyError, SasstraceError) as e:
        print(f"sass-trace-get: {e}")
        return 2
    if getattr(args, "export", None):
        return _sass_trace_export(args, doc, decoded, page)
    if args.list:
        for w in decoded.warps:
            print(f"warp {w.warp}: {'seen' if w.seen else 'not seen'}, {len(w.records)} record(s)"
                  f"{f', {w.lost} lost' if w.lost else ''}"
                  + (f" — {'; '.join(w.notes)}" if w.notes else ""))
        return 0
    if page["count"] == 0 and not page["seen"]:
        if page["notes"]:
            print(f"sass-trace-get: warp {page['warp']}: {'; '.join(page['notes'])}")
        else:
            w = doc["warps"]
            # a set's warps are not one run, so its ids say which were traced
            traced = ((", ".join(str(i) for i in sorted(x for x in w["ids"] if x is not None)) or "no warp")
                      if w.get("ids")
                      else f"{w['first']}..{w['first'] + w['count'] - 1}")
            print(f"sass-trace-get: warp {args.warp} is not in this capture ({traced}); --list names them")
        return 2
    out = _page.encode(page, args.format, doc, as_=as_, collapse_uniform=collapse,
                       listed=args.lanes is not None)
    text = out if isinstance(out, str) else (
        json.dumps(out, separators=(",", ":")) if compact else json.dumps(out, indent=1)) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[sass-trace-get] {page['count']} record(s) of warp {page['warp']} -> {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def _sass_trace_page(args):
    from .sasstrace import decode as _decode, page as _page
    from .sasstrace.model import Layout
    with open(args.doc, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != "kernelscope/sasstrace@1":
        raise ValueError(f"{args.doc} is not a kernelscope/sasstrace@1 document")
    layout = Layout.of_document(doc)
    if doc.get("addrmap"):
        # an address map keeps no ring (§3e): its buffer is the map's region, never read as warps, as the serve
        # reads a stored map run
        decoded = _decode.Decoded(first_warp=int(doc["warps"]["first"]), n_warps=layout.n_warps,
                                  ring_bytes=layout.ring_bytes, warps=[])
    else:
        here = os.path.dirname(os.path.abspath(args.doc))
        rel = doc.get("records_file") or ""
        # beside the document (both are one capture item), or under a data dir the document is in
        cands = [os.path.join(here, os.path.basename(rel)), os.path.join(here, rel),
                 os.path.join(os.path.dirname(here), rel)]
        with open(next((c for c in cands if rel and os.path.isfile(c)), cands[0]), "rb") as f:
            raw = _decode.records_of(f.read(), doc)
        decoded = _decode.decode_buffer(raw, layout, first_warp=int(doc["warps"]["first"]),
                                        profile=layout.profile, partial=bool(doc.get("stopped")))
    lanes = _page.parse_lanes(args.lanes)
    keep = _page.record_filter(doc, dests=_page.parse_dests(getattr(args, "dest", None)),
                               rows=_page.parse_rows(getattr(args, "rows", None)),
                               ops=_page.parse_ops(getattr(args, "op", None)))
    if getattr(args, "export", None):
        return doc, decoded, {"keep": keep, "lanes": lanes}
    page = _page.page_of(decoded, args.warp, lanes, args.offset, args.limit, keep=keep, doc=doc)
    return doc, decoded, page


def _sass_trace_export(args, doc: dict, decoded, cut: dict) -> int:
    """``--export``: a stored address log's addresses (cut by --rows, --op, --warp and --lanes) or an address
    map's ranges, as the CSV the capture wrote beside its document (docs/SASS_TRACE.md §3e, §3f)."""
    from .sasstrace import addrmap as _addrmap, page as _page
    if args.export == "map":
        if not doc.get("addrmap"):
            print(f"sass-trace-get: {args.doc} is no address map (sass-trace --address-map makes one)")
            return 2
        text, said = _addrmap.to_csv(doc["addrmap"]), "the address map"
    else:
        if (doc.get("reads") or {}).get("mode") != "address":
            print(f"sass-trace-get: {args.doc} is no address log (sass-trace --address-log makes one)")
            return 2
        log = _page.addresses_csv(decoded, doc, keep=cut["keep"], warp=args.warp, lanes=cut["lanes"])
        text = log["csv"]
        said = f"{log['lines']:,} address line(s)" + (f", {log['past_cap']:,} past the cap" if log["past_cap"] else "")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[sass-trace-get] {said} -> {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def _stored_ktime(target: str, data_dir: str):
    from .serve.ktime_docs import normalize_doc
    path = _stored_ktime_path(target, data_dir)
    opener = gzip.open if path.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            doc = json.load(f)
    except (EOFError, zlib.error) as e:
        raise ValueError(f"{path}: the compressed capture is cut short or corrupt ({e})") from None
    if not isinstance(doc, dict) or doc.get("schema") != "kernelscope/ktime@1":
        raise ValueError(f"{path} is not a kernelscope/ktime@1 document")
    return normalize_doc(doc), path


def _run_data(args) -> Optional[str]:
    """The data dir a stored run id was read from, whose sm_side cache describes its GPU; None
    for a document read from a file, which may come from any box."""
    return None if os.path.isfile(args.doc) else args.data


def _stored_ktime_path(target: str, data_dir: str) -> str:
    if os.path.isfile(target):
        return target
    if not target.startswith("rn_"):
        raise ValueError(f"{target}: no such file (a stored run id starts with rn_)")
    from lineinfo_split.items.run_items import row as run_row
    row = run_row(data_dir, target)
    if row is None:
        raise ValueError(f"no stored run {target!r} in {data_dir}")
    if row.get("kind") != "ktime" or not row.get("ktime_file"):
        raise ValueError(f"run {target!r} is a {row.get('kind')!r} run, not a stored ktime")
    from . import captures
    try:
        return captures.payload_path(data_dir, row["ktime_file"])
    except FileNotFoundError as e:
        raise ValueError(f"run {target!r}'s ktime document is no longer kept: {e}") from None


def cmd_ktime_report(args) -> int:
    from . import ktime_digest as digest
    try:
        warps = _ktime_report_warp_options(args)
        opts = digest.validate_options(args.buckets, args.top, args.by, args.cap_warps,
                                       args.bytes_moved, args.roof_gbs, args.sm,
                                       args.load_window, args.load_warp, args.load_timing)
        doc, path = _stored_ktime(args.doc, args.data)
        if warps is not None:
            from . import ktime_warps
            out = ktime_warps.build(doc, **warps)
            render = ktime_warps.render
        else:
            from types import SimpleNamespace
            from . import ktime_pred
            from .ktime_lens import lens_summary
            lst, why = ktime_pred.listing_of(SimpleNamespace(data_dir=args.data, workdir=None), doc)
            from . import ktime_sides
            out = digest.build(doc, lens=ktime_sides.apply(lens_summary(doc), _run_data(args), doc),
                               include_exit=args.exit_block,
                               pred_listing=lst if lst is not None else why, **opts)
            render = digest.render
    except (OSError, ValueError) as e:
        print(f"ktime-report: {e}")
        return 2
    out["path"] = path
    sys.stdout.write(digest.dumps(out) + "\n" if args.json else render(out))
    return 0


def _ktime_report_warp_options(args) -> Optional[dict]:
    if args.warp_table is not None or args.by_sm:
        from . import ktime_warps
        warps = ktime_warps.validate_options(args.warp_table, args.warp_cols, args.warp_points, args.by_sm,
                                             long=args.warp_long)
        extra = [f for f,
                 v in (("--buckets", args.buckets), ("--top", args.top),
                       ("--by", None if args.by == "class" else args.by),
                       ("--exit-block", args.exit_block or None), ("--cap-warps", args.cap_warps),
                       ("--bytes", args.bytes_moved), ("--roof-gbs", args.roof_gbs), ("--sm", args.sm),
                       ("--load-window", args.load_window), ("--load-warp", args.load_warp),
                       ("--load-timing", args.load_timing)) if v is not None]
        if extra:
            raise ValueError(f"{', '.join(extra)} shape the report, which --warp-table "
                             "/ --by-sm replace: drop them, or drop --warp-table")
        return warps
    if args.warp_cols or args.warp_points or args.warp_long:
        raise ValueError("--warp-cols, --warp-points and --warp-long shape the warp table: add --warp-table")
    return None


def cmd_ktime_get(args) -> int:
    from . import ktime_digest as digest
    from .ktime_lens import lens_summary, with_schedule_label
    try:
        doc, path = _stored_ktime(args.doc, args.data)
        group = digest.group_view(doc, args.warps) if args.warps else None
    except (OSError, ValueError) as e:
        print(f"ktime-get: {e}")
        return 2
    from . import ktime_sides
    lens = ktime_sides.apply(lens_summary(doc), _run_data(args), doc)
    table = digest.point_table(doc, digest.stored_wait_stats(doc)) if args.points or args.loops else None
    if args.json:
        out = {"schema": digest.SUMMARY_SCHEMA, "path": path, "summary": lens}
        if args.points:
            out["points"] = table
        if args.loops:
            out["loops"] = {"loops": doc.get("loops") or [], "points": digest.loop_rows(table),
                            "rings": digest.ring_view(doc)}
        if group is not None:
            out["group"] = group
        sys.stdout.write(digest.dumps(with_schedule_label(doc, out)) + "\n")
        return 0
    # a run measured on a changed kernel or an unverified build says so first, as the
    # capture's own summary did
    lines = (digest.schedule_lines(doc.get("schedule"), sys.stdout.isatty()) + [f"[ktime] {path}"]
             + digest.render_lens(lens, caveats=len(lens.get("caveats") or [])))
    if args.points:
        lines += ["", "## per-point waits"] + digest.render_points(table)
    if args.loops:
        lines += ["", "## loop points (per iteration)"] + digest.render_loops(
            table, doc.get("loops"), digest.ring_view(doc), ring_offer=digest.ring_offer_text(doc))
    sys.stdout.write("\n".join(lines) + "\n")
    if group is not None:
        sys.stdout.write("\n" + digest.render_group(group))
    return 0


def _ktime_db_of(target: str, data_dir: str, out: Optional[str] = None, force: bool = False):
    from . import ktime_db
    if target.endswith(".sqlite") and os.path.isfile(target):
        if out is not None or force:
            raise ValueError("-o / --force build from a ktime@1 document or a run id, not from a .sqlite")
        return target, None
    path = _stored_ktime_path(target, data_dir)
    run_id = target if target.startswith("rn_") and not os.path.isfile(target) else None
    if out is None and not force:
        return ktime_db.ensure(path, lambda: _stored_ktime(path, data_dir)[0], run_id=run_id)
    dest = out or ktime_db.db_path_for(path)
    if os.path.abspath(dest) == os.path.abspath(path) or (
            os.path.exists(dest) and os.path.samefile(dest, path)):
        raise ValueError(f"-o {dest} is the capture itself: name another file")
    sig = ktime_db.source_sig(path)
    return dest, ktime_db.build(_stored_ktime(path, data_dir)[0], dest, run_id=run_id,
                                source=path, source_sig=sig)


def _print_schedule_label(db: str) -> None:
    """#4482: SQL over a run measured on a changed kernel or an unverified build prints its label
    first, on stderr, so stdout stays the plain TSV a script reads. The label is the database's
    own meta row alone: a capture is never read for it, so a labelled run's database built before
    the row prints none (item 15). A run with no label whose dual copy built as proven
    although the request asked to reschedule prints that warning there instead."""
    from . import ktime_db
    label = ktime_db.schedule_label_of(db)
    for line in ([label] if label else []) + ktime_db.not_rescheduled_of(db):
        print(line, file=sys.stderr)


def cmd_ktime_db(args) -> int:
    import sqlite3
    from . import ktime_db
    try:
        db, info = _ktime_db_of(args.doc, args.data, args.out, args.force)
    except (OSError, ValueError, sqlite3.Error) as e:
        print(f"ktime-db: {e}")
        return 2
    _print_schedule_label(db)
    size = os.path.getsize(db)
    if info is None:
        print(f"[ktime-db] {db} ({size / 1e6:.1f} MB): fresh, reused (--force rebuilds)")
    else:
        rows = ", ".join(f"{k} {v}" for k, v in info["rows"].items())
        print(f"[ktime-db] {db} ({size / 1e6:.1f} MB, built in {info['ms'] / 1000:.1f} s): {rows}")
    print(f"query: lineinfo-split ktime-sql {db} \"SELECT ...\" (.schema lists the tables; median(x), "
          f"pctl(x, q), us(cy) are defined; {ktime_db.ROWS_DEFAULT} rows unless --limit)")
    return 0


def cmd_ktime_sql(args) -> int:
    import sqlite3
    from . import ktime_db
    sql = args.sql
    if args.schema:
        if sql not in (None, ".schema"):
            print("ktime-sql: --schema prints the tables; give it without SQL")
            return 2
        sql = ".schema"
    if sql is None:
        print("ktime-sql: give one SELECT statement, or .schema (--schema) for the tables")
        return 2
    try:
        db, info = _ktime_db_of(args.doc, args.data)
        _print_schedule_label(db)
        if info is not None:
            print(f"[ktime-sql] built {db} ({info['bytes'] / 1e6:.1f} MB, "
                  f"{info['ms'] / 1000:.1f} s)", file=sys.stderr)
        text, _res = ktime_db.answer(db, sql, limit=args.limit, timeout_s=args.timeout)
    except (OSError, ValueError, sqlite3.Error) as e:
        print(f"ktime-sql: {e}")
        return 2
    sys.stdout.write(text)
    return 0


def cmd_trace_get(args) -> int:
    from . import trace_view as tv
    from .explain import _thread_waveform
    try:
        with open(args.trace) as f:
            t = json.load(f)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"error: cannot read trace json: {e}\n")
        return 2
    if not isinstance(t, dict) or t.get("schema") != "lineinfo-split/trace@1":
        sys.stderr.write(f"error: {args.trace} is not a lineinfo-split/trace@1 file\n")
        return 2
    try:
        flt = {k: tv.parse_intervals(getattr(args, k)) for k in ("lanes", "lines", "parts", "iter")}
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    if args.offset < 0 or not 1 <= args.limit <= 100_000:
        sys.stderr.write("error: --offset must be >= 0 and --limit 1..100000\n")
        return 2
    ws = tv.warps_of(t)
    if args.warp is not None and args.warp not in ws:
        sys.stderr.write(f"error: warp {args.warp} has no records; the trace holds warps {ws}\n")
        return 2
    insts, shown, _all, warp = tv.select(t, warp=args.warp, lanes=flt["lanes"], lines=flt["lines"],
                                         parts=flt["parts"], iters=flt["iter"])
    page = insts[args.offset:args.offset + args.limit]
    if args.format == "json":
        print(json.dumps({"summary": tv.summary(t), "warp": warp,
                          "instances": {"offset": args.offset, "count": len(page), "matched": len(insts)},
                          "rows": tv.instances_json(t, page, shown)}, indent=1))
        return 0
    print(json.dumps(tv.summary(t), separators=(",", ":")))
    if args.format == "threads":
        sub_t = tv.threads_of(t, page, shown[:4], warp)
        tids = sorted({r.get("tid") for r in sub_t["records"]})
        print("\n".join(_thread_waveform(sub_t, tids, max_records=10 ** 9)))
        return 0
    print(f"# warp {warp}: instances {args.offset}..{args.offset + len(page)} of {len(insts)}")
    sys.stdout.write(tv.matrix_text(t, page, shown, first=args.offset))
    return 0


def cmd_trace_diff(args) -> int:
    from .trace import diff_traces, to_text_diff
    if args.run:
        if not args.against:
            args._parser.error("--run requires --against <other.cu>")
        ta = _trace_diff_capture(args, args.run, args.kernel, "kernel")
        tb = _trace_diff_capture(args, args.against, args.against_kernel, "against-kernel")
        if ta is None or tb is None:
            return 2
    else:
        if not (args.a and args.b):
            args._parser.error("provide two trace jsons (a b), or --run <a.cu> --against <b.cu>")
        pair = _trace_diff_inputs(args.a, args.b)
        if pair is None:
            return 2
        ta, tb = pair
    td = diff_traces(ta, tb)
    data = getattr(args, "data", None)
    if args.out or data:
        from . import captures, items
        from .json_indent import json_sanitize
        body = json.dumps(json_sanitize(td)).encode()
        if args.out:
            # the user's copy goes where they asked, never into a data dir: there the store's
            # copy is the compare item, which goes with its kernel
            inside = _data_dir_holding(args.out, data)
            if inside is not None:
                print(f"trace-diff: refusing to write {args.out}: it is inside the data dir "
                      f"{inside}, whose copy of the diff is its compare item; list it there with "
                      f"--data {inside}, and give -o a path outside it")
                return 2
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "wb") as f:
                f.write(body)
            print(f"wrote {args.out}  [{_tdiff_verdict(td['summary'])}]")
        if data:
            why = captures.cli_data_dir(data)
            if why is not None:
                print(f"trace-diff: cannot list the diff in {data}: {why}")
                return 2
            name = os.path.basename(args.out) if args.out else _tdiff_name(td)
            row = _register_tdiff(data, name, td, body)
            print(f"listed in {data}: {items.resolve(data, row['file'])}"
                  + ("" if args.out else f"  [{_tdiff_verdict(td['summary'])}]"))
    if args.text or not (args.out or data):
        print(to_text_diff(td))
    return _tdiff_exit(td["summary"])


def _data_dir_holding(path: str, data: Optional[str]) -> Optional[str]:
    """The data dir ``path`` would land in: ``data`` when it lies under it, else the nearest parent
    directory with the item store's layout stamp, or None."""
    from . import items
    p = os.path.realpath(os.path.abspath(path))
    if data:
        d = os.path.realpath(os.path.abspath(data))
        if os.path.commonpath((d, p)) == d:
            return data
    cur = os.path.dirname(p)
    while True:
        if os.path.isfile(os.path.join(cur, items.FORMAT_FILE)):
            return cur
        up = os.path.dirname(cur)
        if up == cur:
            return None
        cur = up


def _tdiff_name(td: dict) -> str:
    """The name a diff listed with no -o goes under: its two kernels'."""
    from .names import _sanitize_name
    a, b = (td.get("a_meta") or {}).get("kernel"), (td.get("b_meta") or {}).get("kernel")
    return f"{_sanitize_name(str(a))}__vs__{_sanitize_name(str(b))}.tdiff.json"


def _trace_diff_capture(args, path: str, kern: Optional[str], tag: str) -> Optional[dict]:
    from .gdb_validate import list_kernels
    from .trace import run_trace
    ks = [kern] if kern else list_kernels(path)
    if not ks:
        print(f"{path}: no __global__ kernels found")
        return None
    if len(ks) > 1 and not kern:
        print(f"{path}: multiple kernels {ks}; pass --{tag}")
        return None
    t = run_trace(path, ks[0], arch=args.arch, grid=_dim(args.grid),
                  block=_dim(args.block), timeout=args.timeout)
    if t is None:
        print(f"{ks[0]}: could not build driver")
        return None
    if "error" in t:
        print(f"{ks[0]}: {t['error']}\n{t.get('stderr', '')[:1500]}")
        return None
    return t


def _trace_diff_inputs(path_a: str, path_b: str):
    from .trace import iteration_models_differ, trace_diff_problem
    try:
        with open(path_a) as fa:
            ta = json.load(fa)
        with open(path_b) as fb:
            tb = json.load(fb)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"error: cannot read trace json: {e}\n")
        return None
    for path, t in ((path_a, ta), (path_b, tb)):
        schema = t.get("schema") if isinstance(t, dict) else type(t).__name__
        if schema != "lineinfo-split/trace@1":
            sys.stderr.write(f"error: {path} is not a lineinfo-split/trace@1 file (schema {schema!r})\n")
            return None
        if why := trace_diff_problem(t):
            sys.stderr.write(f"error: {path} is not a usable lineinfo-split/trace@1 file: {why}\n")
            return None
    if why := iteration_models_differ(ta, tb):
        sys.stderr.write(f"error: {path_a} (A) and {path_b} (B) cannot be diffed: {why}\n")
        return None
    return ta, tb


def _tdiff_verdict(s: dict) -> str:
    inputs = s.get("inputs") or {}
    if inputs.get("same") is False:
        return f"INPUTS DIFFER: {inputs.get('note')}"
    if s.get("n_compared") == 0 and s.get("n_paired") and not s.get("exit_moved"):
        from .trace import nothing_compared_words
        return f"NOTHING COMPARED: {nothing_compared_words(s)}; no verdict"
    if s.get("n_compared") == 0 and not s.get("exit_moved"):
        return "NOTHING PAIRED: no record of A has a partner in B; no verdict"
    if s["identical"]:
        return ("IDENTICAL" if s.get("complete", True)
                else "IDENTICAL over the captured records only; a capture is partial")
    if s["first_diff"]:
        return (f"first divergence: thread {s['first_diff']['tid']} line "
                f"{s['first_diff']['line']} `{s['first_diff']['text']}`")
    if (s.get("verdict") or {}).get("reason") == "partly_paired":
        return f"NOT COMPARED: {s['verdict']['text'].split(': ', 1)[-1]}; no verdict"
    if (s.get("verdict") or {}).get("outcome") == "differs":
        return f"DIFFERS: {s['verdict']['text'].split(': ', 1)[-1]}"
    return f"structural-only ({s['a_only']} A-only, {s['b_only']} B-only records)"


def _read_json_object(path: Optional[str], what: str) -> Optional[dict]:
    if path is None:
        return None
    from . import items
    # a version's stored artifact.json may be gzip-encoded
    value = json.loads(items.read_payload(path))
    if not isinstance(value, dict):
        raise ValueError(f"{what} must contain a JSON object")
    return value


def _write_json_result(value: dict, output: Optional[str]) -> None:
    from .json_indent import dump_json
    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w") as f:
            dump_json(value, f)
    else:
        dump_json(value, sys.stdout)
        sys.stdout.write("\n")


def cmd_compare(args) -> int:
    from .comparison import build_comparison
    from .versions import version_descriptor
    try:
        art_a = _read_json_object(args.a, "reference artifact")
        art_b = _read_json_object(args.b, "candidate artifact")
        if art_a.get("schema") != "lineinfo-split/artifact@1" or \
                art_b.get("schema") != "lineinfo-split/artifact@1":
            raise ValueError("A and B must both be artifact@1 JSON")
        trace_a = _read_json_object(args.trace_a, "reference source trace")
        trace_b = _read_json_object(args.trace_b, "candidate source trace")
        sass_a = _read_json_object(args.sass_trace_a, "reference direct-SASS trace")
        sass_b = _read_json_object(args.sass_trace_b, "candidate direct-SASS trace")
        reference = version_descriptor(art_a, artifact_file=args.a, label=args.label_a or art_a.get("kernel"))
        candidate = version_descriptor(art_b, artifact_file=args.b, label=args.label_b or art_b.get("kernel"))
        comparison = build_comparison(art_a, art_b, reference=reference, candidate=candidate, trace_a=trace_a,
                                      trace_b=trace_b, sass_trace_a=sass_a, sass_trace_b=sass_b,
                                      name=args.name)
        _write_json_result(comparison, args.output)
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.stderr.write(f"error: cannot build comparison: {e}\n")
        return 2
    return 0


def cmd_correlate(args) -> int:
    from .correlation import CorrelationError, correlate
    try:
        artifact = _read_json_object(args.comparison, "comparison")
        body = {"anchor": args.anchor, "against": args.against, "top_k": args.top_k,
                "min_common": args.min_common, "raw_interpretation": args.raw_interpretation,
                "include_self": args.include_self}
        if args.candidate:
            body["candidates"] = args.candidate
        _write_json_result(correlate(artifact, body), args.output)
    except CorrelationError as e:
        detail = f" [{e.stage}]" if getattr(e, "stage", None) else ""
        sys.stderr.write(f"error: cannot correlate{detail}: {e}\n")
        return 2
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.stderr.write(f"error: cannot correlate: {e}\n")
        return 2
    return 0


def cmd_provenance(args) -> int:
    from . import provenance
    try:
        artifact = _read_json_object(args.artifact, "the artifact")
    except (OSError, ValueError) as e:
        sys.stderr.write(f"error: cannot read {args.artifact}: {e}\n")
        return 2
    try:
        doc = provenance.build(artifact, function=args.function, by=args.by, plain=args.plain, key=args.key,
                               tail=args.tail, rows=args.rows, groups_only=args.groups_only
                               and not args.opcodes, opcodes=args.opcodes)
    except provenance.ProvenanceError as e:
        sys.stderr.write(f"error: no provenance [{e.code}]: {e}\n")
        return 2
    if args.json:
        _write_json_result(doc, None)
    else:
        sys.stdout.write(provenance.render_text(doc, top=args.top))
    return 0


def cmd_explain(args) -> int:
    from .explain import explain
    grid, block = _dim(args.grid or "1"), _dim(args.block or "32")
    launch = None
    planned, rc = _traced_plan(args, [args.kernel])          # the kernel's #plan block, if any
    if rc is not None:
        return rc
    if planned:
        from .gdb_validate import list_kernels
        ks = [args.kernel] if args.kernel else list_kernels(args.source)
        launch, rc = _traced_plan_launch(args, ks, None)
        if rc is not None:
            return rc
        grid, block = launch.grid, launch.block
        args.kernel = ks[0]
    # explain resolves an absent --arch itself, after picking its kernels: a pending one goes in as None
    arch = (None if args.__dict__.get("_arch_pending") else args.arch)
    try:
        res = explain(args.source, against=args.against, kernel=args.kernel,
                      against_kernel=args.against_kernel, arch=arch,
                      grid=grid, block=block, timeout=args.timeout,
                      **({"trace_kw": launch.kw} if launch is not None and launch.kw else {}))
    finally:
        if launch is not None:
            shutil.rmtree(launch.plan.cfg.workdir, ignore_errors=True)
    if "error" in res:
        print(res["error"])
        if res.get("stderr"):
            print(res["stderr"][:1500])
        return 2
    from .json_indent import dump_json
    md = res["markdown"]
    if args.output:
        with open(args.output, "w") as f:
            f.write(md + "\n")
        print(f"wrote bundle -> {args.output}  ({md.count(chr(10)) + 1} lines)")
        print(f"  VERDICT: {res['data'].get('verdict', '')}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            dump_json(res["data"], f, indent=2)
        print(f"wrote json   -> {args.json}")
    if not args.output and not args.json:
        print(md)
    if args.against is None:
        return 0
    rc = _tdiff_exit(res["data"].get("summary") or {})
    if rc:
        why = {1: "the two versions differ", _EXIT_PARTIAL: "identical over a partial capture only",
               _EXIT_INPUTS_DIFFER: "the captures ran on different inputs",
               _EXIT_NOTHING_PAIRED: ((res["data"].get("summary") or {}).get("verdict") or {}).get("text")
               or "no record of one capture pairs with the other's"}[rc]
        print(f"  exit {rc}: {why} (trace-diff's codes: explain --help)", file=sys.stderr)
    return rc


def _slim_artifact(art: dict) -> dict:
    parts = [{"text": p.get("text"), "temp": p.get("temp"), "op": p.get("op"),
              **{k: True for k in ("arith", "load", "cast", "cond", "assign", "decl") if p.get(k)}}
             for p in (art.get("parts") or [])]
    funcs = {fn: {"rows": {str(r["idx"]): {k: r.get(k) for k in ("addr", "sass", "part", "line")}
                           for r in (F.get("split_insns") or []) if "label" not in r}}
             for fn, F in (art.get("functions") or {}).items()}
    return {"kernel": art.get("kernel"), "arch": art.get("arch"),
            "ptxas_opt": art.get("ptxas_opt"), "parts": parts, "functions": funcs}


def _match_filename(name_a: str, name_b: str) -> str:
    return "__vs__".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", s or "k").strip("_.") or "k"
                         for s in (name_a, name_b)) + ".match.json"


def _values_summary(pairs) -> str:
    got = collections.Counter(p["value"] for p in pairs if p.get("value"))
    order = ["diverged", "inputs-differ", "domain-mismatch", "partial", "confirmed"]
    order += sorted(set(got) - set(order))
    return ", ".join(f"{got.get(v, 0)} {v}" for v in order if v == "diverged" or got.get(v))


def _register_match(data_dir: str, filename: str, view: dict, body: bytes) -> dict:
    """The match view ``view`` (its bytes ``body``) as a match in the data dir -> its mindex row.
    The file name is its identity: the same two kernels again replace the older view."""
    from . import captures
    m = view["match"]
    funcs = [{"a": f["a"], "b": f["b"], "pct_a": f["stats"]["pct_a"], "pct_b": f["stats"]["pct_b"],
              "unmatched_a": f["stats"]["unmatched_a"], "unmatched_b": f["stats"]["unmatched_b"],
              "tiers": f["stats"]["tiers"]} for f in (m.get("functions") or [])]
    entry = {"name": view["name"], "file": filename, "a": (m.get("a") or {}).get("kernel"),
             "b": (m.get("b") or {}).get("kernel"), "arch": view.get("arch"),
             "has_values": view.get("has_values", False), "functions": funcs}
    doc = captures.publish(data_dir, captures.COMPARE, captures.cli_id("mx_", filename),
                           captures.MATCH, {filename: body}, row=entry, row_files={"file": filename},
                           kernel=str(entry["a"] or filename), replace=True)
    return doc["meta"]["row"]


def _write_matchview(art_a: dict, art_b: dict, m: dict, out_dir: str, arch: str, a_source: str, b_source: str,
                     has_values: bool = False, view_notes: Optional[List[str]] = None):
    """The match view, published into the data dir ``out_dir`` -> (its path, its row's file, view)."""
    from . import captures
    from .json_indent import json_sanitize
    view = {"schema": "lineinfo-split/matchview@1", "name": f"{art_a.get('kernel')} vs {art_b.get('kernel')}",
            "arch": arch, "a_source": os.path.abspath(a_source), "b_source": os.path.abspath(b_source),
            "a": _slim_artifact(art_a), "b": _slim_artifact(art_b), "match": m, "has_values": has_values,
            "view_notes": list(view_notes or [])}
    why = captures.cli_data_dir(out_dir)
    if why is not None:
        raise ValueError(f"cannot store the match view in {out_dir}: {why}")
    fname = _match_filename(art_a.get("kernel", "a"), art_b.get("kernel", "b"))
    row = _register_match(os.path.abspath(out_dir), fname,
                          view, json.dumps(json_sanitize(view), indent=2).encode())
    from . import items
    return items.resolve(out_dir, row["file"]), row["file"], view


def cmd_match(args) -> int:
    from . import items
    from .pipeline import _kernel_name
    from . import captures
    from .source_text import refuse_if_not_utf8
    for path in (args.a, args.b):            # refused by name before either is compiled
        refuse_if_not_utf8(path, path)
    if (rc := cli._advanced_target_refusal(args)) is not None:
        return rc
    why = captures.cli_data_dir(args.out)
    if why is not None:
        print(f"cannot store the match view in --out: {why}")
        return 2
    with items.heads.kernel_write(args.out, _kernel_name(args.a), maker=True):
        from .pipeline import build_artifact
        from .match import match_artifacts
        work = os.path.abspath(os.path.join("work", "match"))
        art_a = build_artifact(args.a, arch=args.arch, workdir=os.path.join(work, "a"))
        art_b = build_artifact(args.b, arch=args.arch, workdir=os.path.join(work, "b"))
        for tag, art in (("A", art_a), ("B", art_b)):
            if not art.get("compiled"):
                print(f"{tag} did not compile:\n{art.get('compile_stderr', '')[:1500]}")
                return 2
        view_notes: List[str] = []
        trace_a, trace_b = (_match_traces(args, work, view_notes) if args.trace else (None, None))
        m = match_artifacts(art_a, art_b, trace_a=trace_a, trace_b=trace_b)
        if (m.get("inputs") or {}).get("same") is False:
            view_notes.append("values not compared: the two traces ran on "
                              f"different inputs ({m['inputs']['note']})")
        path, fname, view = _write_matchview(art_a, art_b, m, args.out, args.arch, args.a, args.b,
                                             has_values=bool(trace_a and trace_b), view_notes=view_notes)
        for f in (m.get("functions") or []):
            st = f["stats"]
            edits = sorted({(art_a["parts"][p["a"]]["text"], art_b["parts"][p["b"]]["text"])
                            for p in m["part_map"]["pairs"] if p["tier"] == "edited-slot"})
            edstr = ("  edit: " + ", ".join(f"{x} -> {y}" for x, y in edits)) if edits else ""
            vstr = (f"  values: {_values_summary(f['insn_pairs'])}" if view["has_values"] else "")
            print(f"  {f['a']} <-> {f['b']}: A {st['matched_a']}/{st['a_insns']} ({st['pct_a']}%)  B "
                  f"{st['matched_b']}/{st['b_insns']} ({st['pct_b']}%)  tiers={st['tiers']}  unmatched "
                  f"A={st['unmatched_a']} B={st['unmatched_b']}{edstr}{vstr}")
        for n in view_notes:
            print(f"  note: {n}")
        print(f"[match] wrote {path} + refreshed mindex.json (matchview@1 JSON; the table above is its summary)")
        return 0


def _match_traces(args, work: str, view_notes: List[str]):
    # kbox_client installs KernelScope's words on the transport (a hosted studio's explanation of
    # a missing GPU server) when it is first imported, and this may be the process's first call
    from . import kbox_client, nvtools  # noqa: F401
    _mcp_ok, _mcp_why = _mcp.configured()
    if not nvtools.have_toolchain():
        view_notes.append("value layer skipped: --trace needs the CUDA "
                          "toolchain (nvcc) to instrument-compile")
        return None, None
    if not _mcp_ok:
        view_notes.append(f"value layer skipped: --trace executes on a GPU through the KernelBox MCP "
                          f"boundary, which is not configured ({_mcp_why})")
        return None, None
    from .trace import run_trace
    from .gdb_validate import list_kernels
    ka, kb = list_kernels(args.a), list_kernels(args.b)
    if not (ka and kb):
        view_notes.append("value layer skipped: no __global__ kernel to trace")
        return None, None
    def traced(path, kern, sub):
        return run_trace(path, kern, arch=args.arch, grid=_dim(args.grid), block=_dim(args.block),
                         timeout=args.timeout, workdir=os.path.join(work, sub))
    trace_a, trace_b = traced(args.a, ka[0], "ta"), traced(args.b, kb[0], "tb")
    if any(not t or "error" in (t or {}) for t in (trace_a, trace_b)):
        errs = "; ".join(str((t or {}).get("error", "no driver")) for t in (trace_a, trace_b))
        view_notes.append(f"value layer skipped: trace failed ({errs})")
        return None, None
    view_notes.append(f"value layer: traced {ka[0]} vs {kb[0]} (block {args.block}, grid {args.grid})")
    return trace_a, trace_b


def _register_artifact_entry(data_dir: str, entry: dict) -> None:
    # index.json is the view of the kernels' picker heads (catalog_heads.py)
    from . import catalog_heads, items
    items.ensure_layout(data_dir)
    prev = catalog_heads.picker_row(data_dir, catalog_heads.kernel_of_file(entry["file"]))
    if prev is not None:
        a, b = prev.get("base_source"), entry.get("base_source")
        if a and b and os.path.realpath(a) != os.path.realpath(b):
            raise ArtifactNameCollision("%s is already registered for source %s (this run built it from "
                                        "%s) — same basename, different kernel. Rename a source or use a "
                                        "separate --out." % (entry["file"], a, b))
    catalog_heads.put_picker_row(data_dir, entry)


_VARIANT_COLUMNS = [("variant", "variant"), ("fn", "kernel"), ("split", "split-identical"),
                    ("insns", "insns base->var"), ("match", "%matched A/B"), ("headline", "headline")]


def cmd_variants(args) -> int:
    from .pipeline import build_artifact, _kernel_name
    from . import variants as V
    if (unknown := next((n for n in args.variant if n not in V.VARIANTS), None)) is not None:
        sys.stderr.write("error: unknown variant %r; available: %s\n"
                         % (unknown, ", ".join(sorted(V.VARIANTS))))
        return 2
    names = list(dict.fromkeys(args.variant))
    if (rc := cli._advanced_target_refusal(args)) is not None:
        return rc
    from . import items
    from . import captures
    why = captures.cli_data_dir(args.out)
    if why is not None:
        print(f"cannot store variants in --out: {why}")
        return 2
    with items.heads.kernel_write(args.out, _kernel_name(args.source), maker=True):
        work = os.path.abspath(os.path.join("work", "variants"))
        from .cli import math_flags
        base = math_flags(args)
        base_art = build_artifact(args.source, arch=args.arch, workdir=os.path.join(work, "base"),
                                  nvcc_flags=base)
        if not base_art.get("compiled"):
            print("base did not compile:\n" + base_art.get("compile_stderr", "")[:1500])
            return 2
        base_ok = bool(base_art.get("verified"))
        rc = 0 if base_ok else 1
        if not base_ok:
            print(f"  base {base_art.get('kernel')}: split identity NOT verified "
                  f"({base_art.get('equivalence', {}).get('note', '?')}) — the A side of every diff is unproven")
        from . import captures
        why = captures.cli_data_dir(args.out)
        if why is not None:
            print(f"cannot store the variants in --out: {why}")
            return 2
        rows, match_files = [], []
        for name in names:
            done = _variant_diff(args, name, base_art, base_ok, work, base)
            if done is None:
                rc = 2
                continue
            mfname, verified, variant_rows = done
            match_files.append(mfname)
            if not verified:
                rc = max(rc, 1)
            rows.extend(variant_rows)
        _print_table(_VARIANT_COLUMNS, rows)
        print(f"[variants] wrote {len(match_files)} variant artifact(s) + "
              f"matchview(s) to {args.out} (index.json/mindex.json merged)")
        if _is_webui_data(args.out) and match_files:
            print("[variants] open a variant in CUDA Explorer: its banner's \"compare with base\" diffs it against "
                  "the base once both builds have a saved version (a run or a rebuild on the live serve saves "
                  "one)")
        return rc


def _variant_diff(args, name: str, base_art: dict, base_ok: bool, work: str, base: list):
    from . import variants as V
    from . import items
    with items.heads.kernel_write(args.out, V.variant_kernel_name(args.source, name), maker=True):
        try:
            vb = V.build_variant(args.source, name, arch=args.arch, workdir=work,
                                 mirror_files=base_art.get("files"), base_flags=base)
        except V.VariantError as e:
            print(f"  {name}: REFUSED — {e}")
            return None
        art = vb.artifact
        if not art.get("compiled"):
            print(f"  {name}: variant did not compile:\n" + art.get("compile_stderr", "")[:1500])
            return None
        from . import items
        out_dir = os.path.abspath(args.out)
        items.ensure_layout(out_dir)
        try:
            # every write of the variant kernel (its picker row, its artifact, its match view) under its
            # write lock in the data dir, as its maker (items.heads.kernel_write): the lock file lives in
            # the data dir, so a serve over that data dir and its delete of the kernel exclude this CLI
            with items.heads.kernel_write(out_dir, vb.kernel, maker=True):
                result = _variant_written(args, name, base_art, base_ok, vb, art)
            items.flush(out_dir)
            return result
        except items.ItemError as e:
            if e.code != "kernel_gone":
                raise
            print(f"  {name}: REFUSED — {e}")
            return None


def _variant_written(args, name: str, base_art: dict, base_ok: bool, vb, art: dict):
    """_variant_diff's writes, under the variant kernel's write lock."""
    from . import variants as V
    from .match import match_artifacts
    # Registered before the file is written: the collision guard runs under the index lock, and a
    # refusal must not have clobbered the other source's file.
    afname, eq = vb.kernel + ".json", art.get("equivalence")
    try:
        _register_artifact_entry(os.path.abspath(args.out), {
            "kernel": vb.kernel, "arch": args.arch, "file": afname, "source": os.path.relpath(vb.src_path),
            "base_source": os.path.realpath(args.source),      # vb.src_path is a shared workdir copy
            "compiled": True, "identical": eq["identical"] if eq else None,
            "stmts_transformed": art["stmts_transformed"], "variant": name, "base": base_art.get("kernel")})
    except ArtifactNameCollision as e:
        print(f"  {name}: REFUSED — {e}")
        return None
    # the variant's version is its artifact, as a serve build's is (Atlas 4 item D4)
    from . import versions
    versions.snapshot_version(os.path.abspath(args.out), art, artifact_file=afname, label=vb.kernel)
    m = match_artifacts(base_art, art)
    verified = bool(art.get("verified"))
    notes = [f"variant {name}: {V.VARIANTS[name].description}",
             "A = base build, B = variant; the SASS difference is BY DESIGN (no cross-side identity is ever "
             "claimed)",
             "split==unsplit verified: A(base)=%s, "
             "B(variant)=%s%s" % (base_ok, verified, "" if (base_ok and verified)
                                  else " — an UNVERIFIED side's rows may not be the unsplit source's SASS")]
    reloc = (art.get("variant") or {}).get("relocation_check") or {}
    if reloc.get("identical") is not True:
        notes.append("relocation check: %s" % reloc.get("note", "not checked"))
    if vb.transform is not None:
        notes.append("nounroll: %d pragma(s) injected, %d loop(s) skipped (see the variant artifact's "
                     "`variant.transform`)" % (len(vb.transform.injected), len(vb.transform.skipped)))
    _path, mfname, _view = _write_matchview(base_art, art, m, args.out, args.arch, args.source, vb.src_path,
                                            view_notes=notes)
    split = "yes" if verified else "NO"
    rows = [{"variant": name, "fn": fun["a"] if fun["a"] == fun["b"] else f"{fun['a']}<->{fun['b']}",
             "split": split, "insns": f"{fs['a_insns']} -> {fs['b_insns']}",
             "match": f"{fs['pct_a']}/{fs['pct_b']}", "headline": "; ".join(V.headline_diffs(fs))}
            for fun in (m.get("functions") or []) for fs in [V.summarize_function_diff(fun)]]
    if not m.get("functions"):
        rows.append({"variant": name, "fn": "-", "split": split, "insns": "-", "match": "-",
                     "headline": "no matched functions"})
    return mfname, verified, rows
