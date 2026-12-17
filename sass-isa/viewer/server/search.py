"""Corpus search and the kernel view (VIEWER plan P3). /api/search: a regex over every corpus SASS
instruction, or with q2 an adjacent-pair search, with arch, PTX, source, dependency, stall and
cubin-name filters (ranked and paged in Rust by the packed helper, else ripgrep over index.tsv).
/api/kernel expands one kernel; /api/corpus_meta, /api/corpus_names, /api/isa_search and
/api/isa_forms describe the index and the schema. State lives on `app.search`.

After the idle sweep stopped a helper (corpus.py), /api/search answers `starting` at once while it
starts again, and every other read through a helper waits for it: /api/kernel's, /api/witness's
runtime sample, and the source join's, which /api/corpus_meta may build once. /api/corpus_names
reads only the kernel list here.
"""
from __future__ import annotations

import concurrent.futures
import functools
import json
import os
import re as _re
import shutil
import subprocess
import sys
import threading
import time

import viewerstore as VS
from viewer.server import corpus as C, disasm as D, kernel_labels as KL
from viewer.server.cache import LRU, PER_ARCH
from viewer.server.http import _limit_offset, _qs, carry_context

_PROX_MAX_SCAN = 1500

_PROX_PAIRS_PER_KERNEL = 6

_PROX_SCAN_BUDGET_S = 8.0

_PROX_CONTROL_BUDGET_S = 6.0

# Stall-filter deadlines skip unread kernels rather than guess.
_PROX_STALL_BUDGET_S = 6.0

# Bounds memory; truncation is reported.
_PROX_STALL_MAX_PAIRS = 500_000

# Stall searches are serialized; a bounded wait returns busy.
_STALL_SEARCH_WAIT_S = 20.0

# Stall is four bits at 105 (tools/stall/NOTES.md).
_CTRL_STALL_SHIFT = 105

_CTRL_STALL_WIDTH = 4


def _ic_stall(ic_hex) -> "int | None":
    """Stall cycles (0..15) of a "0x%032x" control word; None if absent/bad."""
    if not isinstance(ic_hex, str):
        return None
    try:
        return (int(ic_hex, 16) >> _CTRL_STALL_SHIFT) & (
            (1 << _CTRL_STALL_WIDTH) - 1)
    except ValueError:
        return None


def _stall_filter_pairs(app, cand_pairs: dict, bounds: tuple, ex_cap: int) -> tuple:
    """Keep candidate (A, B) pairs whose stalls fall inside `bounds` (a_min, a_max, b_min, b_max;
    None = open) -> (counts, examples, skipped, budget_hit). Kernels whose words were not read
    count in `skipped`, never as matches; a pair with an unread word never passes."""
    a_min, a_max, b_min, b_max = bounds
    deadline = time.time() + _PROX_STALL_BUDGET_S
    wanted: dict = {}
    keys: dict = {}
    for kid, held in cand_pairs.items():
        rec = app.corpus.index.get(kid) or {}
        cubin, fn_name = rec.get("cubin", ""), rec.get("function", "")
        if not (cubin and fn_name):
            continue
        keys[kid] = (cubin, fn_name)
        addrs = wanted.setdefault(cubin, {}).setdefault(fn_name, set())
        for a, b, _dep in held:
            addrs.add(a)
            addrs.add(b)
    ic_by_fn = _section_ic_by_fn(app, wanted, deadline, "prox-stall")
    counts: dict = {}
    examples: dict = {}
    skipped = 0
    for kid, held in cand_pairs.items():
        words = ic_by_fn.get(keys[kid]) if kid in keys else None
        if not words:
            skipped += 1
            continue
        n = 0
        ex: list = []
        for a, b, dep in held:
            sa, sb = _ic_stall(words.get(a)), _ic_stall(words.get(b))
            if sa is None or sb is None:
                continue
            if (a_min is not None and sa < a_min) or                (a_max is not None and sa > a_max):
                continue
            if (b_min is not None and sb < b_min) or                (b_max is not None and sb > b_max):
                continue
            n += 1
            if ex_cap and len(ex) < ex_cap:
                ex.append([a, None, b, None, words[a], words[b], dep])
        if n:
            counts[kid] = n
            examples[kid] = ex
    return counts, examples, skipped, (skipped > 0 and time.time() >= deadline)


def _fill_pair_texts(app, kid: int, ex: list) -> list:
    """Fill a stall-pass example list's texts from one blob read; pairs missing from the blob are
    dropped."""
    rec = app.corpus.index.get(kid)
    if rec is None or not ex:
        return []
    text = {addr: t for addr, t in app.corpus.index.read_sass(rec)}
    out = []
    for a, _ta, b, _tb, a_ic, b_ic, dep in ex:
        ta, tb = text.get(a), text.get(b)
        if ta is None or tb is None:
            continue
        if dep is None:
            dep = _pair_is_dep(app, ta, tb)
        out.append([a, ta, b, tb, a_ic, b_ic, dep])
    return out


_RG_TIMEOUT = "search timed out (refine the regex)"


def _rg_cmd(app, pattern: str, max_lines: int, nocase: bool = False,
            threads: bool = True) -> list:
    """ripgrep over the v1 index.tsv, whose lines are `<kid>\t<sass>`."""
    return ([app.corpus.rg_bin] + ["-i"] * nocase
            + ["--no-config", "--no-line-number", "--no-filename", "--color", "never"]
            + ["--threads", str(app.cfg.rg_threads)] * threads
            + ["-e", pattern, "--max-count", str(max_lines),
               app.corpus.index.index_tsv])


def _rg(cmd: list):
    """(proc, 0, "") or (None, code, why): -1 when rg gave no answer, 2 for a bad regex; exit 1 is
    no match."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return None, -1, _RG_TIMEOUT
    except FileNotFoundError:
        return None, -1, "ripgrep not on PATH"
    if proc.returncode == 2:
        err = (proc.stderr or "").strip().splitlines()
        return None, 2, err[-1] if err else "invalid regex"
    return proc, 0, ""


def _rg_hits(lines: list):
    """(kid, sass text) per `<kid>\t<text>` line of rg output."""
    for ln in lines:
        head, tab, text = ln.partition("\t")
        if not tab:
            continue
        try:
            kid = int(head)
        except ValueError:
            continue
        yield kid, text


def _rg_kid_set(app, pattern: str, nocase: bool, max_lines: int,
                arch: str | None = None) -> tuple:
    """(kids, rc, err, capped) of a flat-index rg for `pattern`; narrows proximity candidates."""
    if app.corpus.index.packed:
        try:
            result = app.corpus.index.packed_search(pattern, nocase, 0, arch=arch)
            return {m["id"] for m in result["matches"]}, 0, "", False
        except C.MemberDemotedError:
            raise  # Infrastructure, never status 2.
        except TimeoutError:
            return set(), -1, _RG_TIMEOUT, False
        except (KeyError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            return set(), 2, str(exc), False
    proc, rc, err = _rg(_rg_cmd(app, pattern, max_lines, nocase, threads=False))
    if proc is None:
        return set(), rc, err, False
    lines = proc.stdout.splitlines()
    return ({kid for kid, _ in _rg_hits(lines)}, proc.returncode, "",
            len(lines) >= max_lines)


def _section_ic_by_fn(app, wanted: dict, deadline: float, prefix: str) -> dict:
    """Asked-for control words from the cubins' bytes, concurrently; cubins past `deadline` give
    nothing."""
    ic_by_fn: dict = {}

    def _read_one(cubin: str) -> tuple:
        if time.time() >= deadline:
            return cubin, {}
        try:
            return cubin, D._section_ic_words(app, cubin, wanted[cubin])
        except Exception:  # pragma: no cover - the helper is defensive
            return cubin, {}

    if wanted and getattr(app.corpus.index, "gallery", False):
        return app.corpus.index.example_words.select(wanted)
    if wanted:
        workers = min(app.cfg.prox_ic_workers, len(wanted))
        if workers > 1:
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix=prefix) as pool:
                read = list(pool.map(carry_context(_read_one), list(wanted)))
        else:
            read = [_read_one(cubin) for cubin in wanted]
        for cubin, got in read:
            for fn_name, words in got.items():
                if words:
                    ic_by_fn[(cubin, fn_name)] = words
    return ic_by_fn


def _ic_by_addr_for(app, cubin: str, fn_name: str, ic_by_fn: dict,
                    deadline: float) -> dict:
    """Address -> control hex for one function, memoized; a miss falls back to a function disasm,
    past the deadline {}."""
    if not (cubin and fn_name):
        return {}
    ic_by_addr = ic_by_fn.get((cubin, fn_name))
    if ic_by_addr is None:
        fmap: dict = {}
        # A shared studio keeps nvdisasm off, so a function whose bytes gave no control words gets none.
        if time.time() < deadline and not app.cfg.shared:
            try:
                fmap = D._disasm_function(app, cubin, fn_name) or {}
            except Exception:  # pragma: no cover - helper is defensive
                fmap = {}
        ic_by_addr = fmap.get("ic") or {}
        ic_by_fn[(cubin, fn_name)] = ic_by_addr
    return ic_by_addr


def _attach_control(app, results: list, rows, addrs, splice,
                    prefix: str) -> None:
    """Give result rows their control words in place (.text bytes, else nvdisasm) under one budget;
    with no cubin root every row gets None slots and the result names the cause (/api/kernel's
    ic_error)."""
    todo = [(r, rs) for r in results if (rs := rows(r))]
    if not todo:
        return
    embedded = not app.cfg.public and getattr(app.corpus.index, "example_words", None) is not None
    rootres = None if embedded else app.cubin_root()
    if rootres is not None and not rootres["usable"]:
        for r, rs in todo:
            r["ic_error"] = (rootres["detail"] if app.cfg.public else
                             f"corpus cubin root unavailable ({rootres['detail']}) — set VIEWER_CORPUS_ROOT")
            for row in rs:
                splice(row, {})
        return
    deadline = time.time() + _PROX_CONTROL_BUDGET_S
    wanted: dict = {}
    for r, rs in todo:
        cubin, fn_name = r.get("cubin", ""), r.get("function", "")
        if cubin and fn_name:
            got = wanted.setdefault(cubin, {}).setdefault(fn_name, set())
            for row in rs:
                got.update(addrs(row))
    ic_by_fn = _section_ic_by_fn(app, wanted, deadline, prefix)
    # The functions a shared studio did not send to nvdisasm: their bytes gave no control words, and the
    # budget had not run out, so only the setting kept nvdisasm from reading them.
    kept_off: set = set()
    for r, rs in todo:
        key = (r.get("cubin", ""), r.get("function", ""))
        if app.cfg.shared and all(key) and key not in ic_by_fn and time.time() < deadline:
            kept_off.add(key)
        ic_by_addr = _ic_by_addr_for(app, key[0], key[1], ic_by_fn, deadline)
        if key in kept_off:
            r["off_note"] = D.CONTROL_WORDS_OFF
        for row in rs:
            splice(row, ic_by_addr)


def _open_pairs(r: dict) -> list:
    """Pairs still in the 5-element shape."""
    return [p for p in r.get("pairs") or [] if len(p) == 5]


def _splice_pair(p: list, ic_by_addr: dict) -> None:
    # Control slots precede the dependency flag.
    p[4:4] = [ic_by_addr.get(p[0]), ic_by_addr.get(p[2])]


def _attach_pair_control(app, results: list) -> None:
    """Splice each proximity pair's A and B control words in place."""
    _attach_control(app, results, _open_pairs, lambda p: (p[0], p[2]),
                    _splice_pair, "prox-ic")


_DEMANGLE_BIN = shutil.which("c++filt")
_DEMANGLE_CACHE_MAX = 8192


def _attach_demangled(app, results) -> None:
    """Add ``fn_demangled`` to each result row in place (best effort)."""
    if not results or _DEMANGLE_BIN is None:
        return
    names = {r.get("function", "") for r in results}
    todo = sorted(n for n in names
                  if n.startswith("_Z") and "\n" not in n
                  and n not in app.search.demangle)
    if todo:
        try:
            proc = subprocess.run(
                [_DEMANGLE_BIN], input="\n".join(todo) + "\n",
                capture_output=True, text=True, timeout=10)
            lines = proc.stdout.splitlines()
            if proc.returncode == 0 and len(lines) == len(todo):
                for name, out in zip(todo, lines):
                    app.search.demangle.put(name, out.strip())
        except (OSError, subprocess.SubprocessError):
            return
    for r in results:
        dm = app.search.demangle.get(r.get("function", ""))
        if dm and dm != r.get("function"):
            r["fn_demangled"] = dm


def _finish_pair_control(app, results: list, want_ctrl: bool) -> None:
    """Give every proximity pair its 7-element shape."""
    if want_ctrl:
        _attach_pair_control(app, results)
        return
    for r in results:
        for p in _open_pairs(r):
            _splice_pair(p, {})


def _example_rows(match: dict):
    """Single-search examples: [[addr, text]], or with context [[addr, text, None, is_match]]."""
    ctx = match.get("example_ctx") or []
    if ctx:
        return [[a, t, None, bool(m)] for a, t, m in ctx]
    exs = match.get("examples", [])
    addrs = match.get("example_addrs") or []
    if addrs and len(addrs) == len(exs):
        return [[a, t] for a, t in zip(addrs, exs)]
    return exs


def _example_ic_rows(r: dict) -> list:
    return [e for e in (r.get("examples") or []) if isinstance(e, list)
            and (len(e) == 2 or (len(e) == 4 and e[2] is None))]


def _splice_example(e: list, ic_by_addr: dict) -> None:
    ic = ic_by_addr.get(e[0])
    if len(e) == 4:
        e[2] = ic
    else:
        e.append(ic)


def _attach_example_control(app, results: list) -> None:
    """Give each single-search example its control word in place."""
    _attach_control(app, results, _example_ic_rows, lambda e: (e[0],),
                    _splice_example, "ex-ic")


# Adjacent RAW dependencies use the scheduler's classifier, never text heuristics.


def _load_rw(app):
    """The scheduler's read/write classifier, wired lazily, or None (the dep filter goes inert, not
    wrong)."""
    if app.search.rw["tried"]:
        return app.search.rw["classify"]
    with app.search.rw_lock:
        if app.search.rw["tried"]:
            return app.search.rw["classify"]
        try:
            _stall_dir = os.path.join(app.repo_dir, "tools", "stall")
            if _stall_dir not in sys.path:
                sys.path.insert(0, _stall_dir)
            try:
                import sass_rw      # noqa: E402  (tools/stall now on sys.path)
            except ImportError:
                import sass_rw      # one stale .pyc fails the import that removes it
            import analyze_deps     # noqa: E402
            data_dir = app.cfg.sched_data
            lrw = os.path.join(data_dir, "learned_rw_v3.json")
            try:
                if os.path.exists(lrw):
                    sass_rw.load_learned(lrw)  # Exact register-pair widths.
            except Exception:
                pass
            app.search.rw["classify"] = analyze_deps.classify_cached
            print("dep filter: authoritative read/write model loaded "
                  f"({'learned' if os.path.exists(lrw) else 'analytic'})",
                  file=sys.stderr)
        except Exception as e:  # pragma: no cover - environment dependent
            app.search.rw["classify"] = None
            print(f"dep filter: read/write model unavailable "
                  f"({type(e).__name__}: {e}) — filter inert", file=sys.stderr)
        app.search.rw["tried"] = True
        return app.search.rw["classify"]


def _pair_is_dep(app, a_line: str, b_line: str):
    """True when B reads a register A writes (RAW); None if the classifier cannot load."""
    cc = _load_rw(app)
    if cc is None:
        return None
    try:
        a_writes = cc(a_line)[1]  # (reads, writes, sig, root, barrier).
        b_reads = cc(b_line)[0]
        return not set(a_writes).isdisjoint(set(b_reads))
    except Exception:
        return None


def _kernel_row(app, kid: int, matches: int, **extra):
    """One search-result kernel row (`extra`: examples= or pairs=), or None."""
    rec = app.corpus.index.get(kid)
    if rec is None:
        return None
    ref = C.kernel_ref(app, kid, rec)
    has_ptx = ref.pop("has_ptx")
    return {**ref, "matches": matches, "has_ptx": has_ptx,
            "has_src": C._kernel_has_src(app, rec), **extra}


def _arch_tally(app, kids) -> dict:
    """Per-arch tally over all matching kernels, densest arch first."""
    tally: dict[str, int] = {}
    for k in kids:
        a = (app.corpus.index.get(k) or {}).get("arch", "")
        tally[a] = tally.get(a, 0) + 1
    return _densest_first(tally)


def _densest_first(tally: dict) -> dict:
    return dict(sorted(tally.items(), key=lambda kv: -kv[1]))


def _result_page(q, ptx, src, results, total_kernels, total_matches, offset,
                 limit, t0, tally, **extra) -> dict:
    """One /api/search answer; `extra` adds a mode's fields; t0 None reports no time."""
    return {"ok": True, "query": q, "ptx": ptx, "src": src,
            "total_kernels": total_kernels, "total_matches": total_matches,
            "shown": len(results), "offset": offset, "limit": limit,
            "truncated": False,
            "elapsed_ms": 0.0 if t0 is None else round((time.time() - t0) * 1000, 1),
            "arch_tally": tally, "results": results, **extra}


# Response key order is public wire bytes.
_NAME_ONLY_ORDER = ("ok", "query", "ptx", "src", "total_kernels", "total_matches",
                    "shown", "offset", "limit", "truncated", "name_only",
                    "elapsed_ms", "arch_tally", "results")
_PROXIMITY_ORDER = ("ok", "query", "query_b", "proximity", "ptx", "src", "dep",
                    "total_kernels", "total_matches", "shown", "offset", "limit",
                    "truncated", "candidates", "elapsed_ms", "arch_tally", "results")


def _in_order(out: dict, keys: tuple) -> dict:
    return {k: out[k] for k in keys}


# Cubin-name filters require one SM; packed keep lists use member-local ids.

def _corpus_owner_base(app, arch: str):
    """(global-id base, member) owning ``arch``, or None."""
    if isinstance(app.corpus.index, C.CorpusFederation):
        owner = app.corpus.index._arch_members.get(arch)
        return (owner[0], owner[1]) if owner else None
    member = C._corpus_owner(app, app.corpus.index, arch)
    return (0, member) if member is not None else None


def _split_cubin_name(cubin: str) -> tuple[str, str]:
    """(source directory, filename) of one cubin path."""
    if "/" in cubin:
        head, _, tail = cubin.rpartition("/")
        return head, tail
    return "", cubin


_DIR_ARCH_TAIL_RE = _re.compile(r"/sm_\d+[a-z]{0,2}$", _re.IGNORECASE)


def _dir_display(dirname: str) -> str:
    """Source directory with a trailing arch segment removed."""
    out = _DIR_ARCH_TAIL_RE.sub("", "/" + dirname)
    return out[1:] if out.startswith("/") else out


def _filenames(app, member, arch):
    if getattr(member, "gallery", False):
        yield from member.filenames(arch)
        return
    for lid, rec in enumerate(member.kernels):
        if rec is not None and rec.get("arch", "") == arch:
            dirname, basename = _split_cubin_name(C.cubin_name(app, rec) or "")
            yield lid, _dir_display(dirname), basename


def _name_keep_ids(app, arch: str, file_re: str, dir_re: str, nocase: bool):
    """(base, local ids, global-id set) for one arch's name filters, or None; raises _re.error;
    empty patterns do not filter."""
    owner = _corpus_owner_base(app, arch)
    if owner is None:
        return None
    base, member = owner
    getattr(member, "_ensure", lambda: None)()
    flags = _re.IGNORECASE if nocase else 0
    f_re = _re.compile(file_re, flags) if file_re else None
    d_re = _re.compile(dir_re, flags) if dir_re else None
    local_ids = []
    for lid, dirname, basename in _filenames(app, member, arch):
        if f_re is not None and not f_re.search(basename):
            continue
        if d_re is not None and not d_re.search(dirname):
            continue
        local_ids.append(lid)
    return base, local_ids, {base + lid for lid in local_ids}


def _checked_gallery(handler):
    @functools.wraps(handler)
    def checked(*args, **kwargs):
        try:
            return handler(*args, **kwargs)
        except C.InvalidGallery as exc:
            return {"ok": False, "error": str(exc)}
    return checked


@_checked_gallery
def api_corpus_names(app, query_string: str) -> dict:
    """Every distinct cubin filename and source dir for one arch, counted."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [""])[0]).strip().lower()
    if not arch:
        return {"ok": False, "error": "missing arch="}
    refusal = C.corpus_refusal(app, "corpus index is still loading")
    if refusal:
        return refusal
    owner = _corpus_owner_base(app, arch)
    if owner is None:
        return {"ok": False, "error": f"no corpus member for {arch}"}
    _base, member = owner
    getattr(member, "_ensure", lambda: None)()
    key = id(member.kernels)
    with app.search.names_lock:
        cached = app.search.names.get(arch)
        if cached and cached[0] == key:
            return cached[1]
    files: dict[tuple[str, str], int] = {}
    dirs: dict[str, int] = {}
    for _, dirname, basename in _filenames(app, member, arch):
        files[(dirname, basename)] = files.get((dirname, basename), 0) + 1
        if not app.cfg.public:
            dirs[dirname] = dirs.get(dirname, 0) + 1
    payload = {
        "ok": True, "arch": arch,
        "files": sorted(([name, count, dirname]
                         for (dirname, name), count in files.items()),
                        key=lambda row: (-row[1], row[0], row[2])),
        "dirs": sorted(dirs.items(), key=lambda kv: (-kv[1], kv[0])),
    }
    with app.search.names_lock:
        app.search.names[arch] = (key, payload)
    return payload


def _name_only_listing(app, keep, kid_ok, ptx_filter, src_filter,
                       limit, offset, t0) -> dict:
    """Kernels by cubin name alone (empty q), biggest first."""
    base, local_ids, _gset = keep
    kids = [base + lid for lid in local_ids if kid_ok(base + lid)]
    kids.sort(key=lambda k: (-(app.corpus.index.get(k) or {}).get("n_sass", 0), k))
    total = len(kids)
    results = []
    for kid in kids[offset:offset + limit]:
        row = _kernel_row(app, kid, 0, examples=[])
        if row:
            results.append(row)
    return _in_order(_result_page(
        "", ptx_filter, src_filter, results, total, 0, offset, limit, t0,
        _arch_tally(app, kids), name_only=True), _NAME_ONLY_ORDER)


def _proximity_search(app, q, q2, nocase, arch_filter, kid_ok, ptx_filter,
                      src_filter, dep_filter,
                      limit, offset, ex_per, t0, keep_gset=None,
                      stall=None) -> dict:
    """Kernels where an A match is immediately followed by a B match. `dep_filter` and `stall`
    bounds act inside the pairing loop, so totals, rank and examples reflect them; pairs whose
    control words cannot be read never pass."""
    stall_on = bool(stall) and any(v is not None for v in stall)
    if stall_on and (app.cfg.public or getattr(app.corpus.index, "example_words", None) is None):
        rootres = app.cubin_root()
        if app.cfg.public:
            return {"ok": False, "error": rootres["detail"]}
        if not rootres["usable"]:
            return {"ok": False, "error":
                    "the stall filters read control words from the corpus "
                    f"cubins, which are unavailable ({rootres['detail']}) "
                    "— set VIEWER_CORPUS_ROOT"}
    sides = (("A", q), ("B", q2))
    flags = _re.IGNORECASE if nocase else 0
    compiled = []
    for side, pattern in sides:
        try:
            compiled.append(_re.compile(pattern, flags))
        except _re.error as e:
            return {"ok": False, "error": f"regex error ({side}): {e}"}
    re_a, re_b = compiled

    MAX_LINES = 400_000
    cand, prefilter_capped = None, False
    for side, pattern in sides:
        kids, rc, err, capped = _rg_kid_set(app, pattern, nocase, MAX_LINES,
                                            arch_filter or None)
        if rc == 2 or rc == -1:
            return {"ok": False, "error": f"regex error ({side}): {err}"}
        cand = kids if cand is None else cand & kids
        prefilter_capped = prefilter_capped or capped
    if arch_filter:
        cand = {k for k in cand
                if (app.corpus.index.get(k) or {}).get("arch", "") == arch_filter}
    if keep_gset is not None:
        cand &= keep_gset
    cand = {k for k in cand if kid_ok(k)}

    cand_list = sorted(cand, key=lambda k: (-(app.corpus.index.get(k) or {}).get(
        "n_sass", 0), k))
    scan_truncated = len(cand_list) > _PROX_MAX_SCAN
    cand_list = cand_list[:_PROX_MAX_SCAN]

    deadline = time.time() + _PROX_SCAN_BUDGET_S
    budget_hit = False
    counts: dict[int, int] = {}
    pairs: dict[int, list] = {}
    # Under a stall bound every candidate pair waits until its control words are read.
    cand_pairs: dict[int, list] = {}
    n_cand_pairs = 0
    ex_cap = min(ex_per, _PROX_PAIRS_PER_KERNEL) if ex_per else 0
    for kid in cand_list:
        if time.time() > deadline or n_cand_pairs >= _PROX_STALL_MAX_PAIRS:
            budget_hit = True
            break
        rec = app.corpus.index.get(kid)
        if rec is None:
            continue
        sass = app.corpus.index.read_sass(rec)
        if not sass:
            continue
        a_pos = [i for i, (_a, t) in enumerate(sass) if re_a.search(t)]
        if not a_pos:
            continue
        b_set = {i for i, (_a, t) in enumerate(sass) if re_b.search(t)}
        if not b_set:
            continue
        n = len(sass)
        npairs = 0
        ex: list = []
        held: list = []
        for i in a_pos:
            j = i + 1  # B must be the immediate next instruction.
            if j >= n or j not in b_set:
                continue
            is_dep = None
            if dep_filter != "either":
                is_dep = _pair_is_dep(app, sass[i][1], sass[j][1])
                if dep_filter == "with" and is_dep is False:
                    continue
                if dep_filter == "without" and is_dep is True:
                    continue
            if stall_on:
                held.append((sass[i][0], sass[j][0], is_dep))
                if n_cand_pairs + len(held) >= _PROX_STALL_MAX_PAIRS:
                    budget_hit = True  # A floor.
                    break
                continue
            npairs += 1
            if ex_cap and len(ex) < ex_cap:
                if is_dep is None:
                    is_dep = _pair_is_dep(app, sass[i][1], sass[j][1])
                ex.append([sass[i][0], sass[i][1],
                           sass[j][0], sass[j][1], is_dep])
        if stall_on:
            if held:
                cand_pairs[kid] = held
                n_cand_pairs += len(held)
            if budget_hit:
                break
        elif npairs:
            counts[kid] = npairs
            pairs[kid] = ex

    stall_skipped = 0
    if stall_on:
        counts, pairs, stall_skipped, stall_hit = _stall_filter_pairs(app,
            cand_pairs, stall, ex_cap)
        budget_hit = budget_hit or stall_hit

    kids = sorted(counts.keys(), key=lambda k: (-counts[k], k))
    total_kernels = len(kids)
    total_matches = sum(counts.values())
    page = kids[offset:offset + limit]

    if stall_on:
        for kid in page:
            pairs[kid] = _fill_pair_texts(app, kid, pairs.get(kid, []))
    results = [row for kid in page
               if (row := _kernel_row(app, kid, counts[kid],
                                      pairs=pairs.get(kid, [])))]
    if not stall_on:
        _attach_pair_control(app, results)

    out = _in_order(_result_page(
        q, ptx_filter, src_filter, results, total_kernels,
        total_matches, offset, limit, t0, _arch_tally(app, kids),
        query_b=q2, proximity=True, dep=dep_filter, candidates=len(cand),
        truncated=prefilter_capped or scan_truncated or budget_hit), _PROXIMITY_ORDER)
    if stall_on:
        out["stall"] = {"a": [stall[0], stall[1]], "b": [stall[2], stall[3]]}
        out["stall_skipped"] = stall_skipped
    return out


def _search_result_rows(app, page, proximity: bool, want_ctrl: bool,
                        keep=None) -> list:
    """The rows of one sliced search page (`keep`: the name filter or None)."""
    results = []
    for match in page:
        kid = match["id"]
        if keep is not None and kid not in keep[2]:
            continue
        if proximity:
            shown = {"pairs": [[a, ta, b, tb, _pair_is_dep(app, ta, tb)]
                               for a, ta, b, tb in match.get("pairs", [])]}
        else:
            shown = {"examples": _example_rows(match)}
        if row := _kernel_row(app, kid, match["count"], **shown):
            results.append(row)
    if proximity:
        _finish_pair_control(app, results, want_ctrl)
    elif want_ctrl:
        _attach_example_control(app, results)
    return results


def _packed_search_page(app, q, nocase, arch_filter, ptx_filter, src_filter,
                        limit, offset, examples, t0, q2=None,
                        keep=None, want_ctrl=True, context=0, stall=None, facets=False) -> dict:
    """_packed_search ranked in the helper; `keep` is the name filter, `want_ctrl` gates control
    words."""
    proximity = bool(q2)
    try:
        # The helper sees the original offsets in kernels.jsonl, even when no auxiliary text ships.
        ptx, src = ("either", "either") if app.cfg.public else (ptx_filter, src_filter)
        extra = {"stall": stall} if stall else {}
        if facets:
            extra["facets"] = True
        raw = app.corpus.index.packed_search_page(
            q, nocase, examples, q2, arch_filter or None, limit, offset,
            ptx, src, keep=(keep[1] if keep else None),
            context=(0 if q2 else context), **extra)
    except C.MemberDemotedError as exc:
        return {"ok": False, "degraded": True, "error": str(exc)}
    except C.HELPER_ERRORS as exc:
        return {"ok": False, "error": f"regex error: {exc}"}
    # Older helpers ignore keep: reapply it.
    results = _search_result_rows(app, raw["page"][offset:offset + limit],
                                  proximity, want_ctrl, keep)
    pair = (dict(query_b=q2, proximity=True, dep="either",
                 candidates=raw["total_kernels"]) if proximity else {})
    if stall:
        pair.update(stall={"a": list(stall[:2]), "b": list(stall[2:])}, stall_skipped=0)
    if "facets" in raw:
        pair["facets"] = raw["facets"]
    return _result_page(q, ptx_filter, src_filter, results,
                        raw["total_kernels"], raw["total_matches"], offset,
                        limit, t0, _densest_first(raw["arch_tally"]), **pair)


def _packed_search(app, q, nocase, arch_filter, kid_ok, ptx_filter,
                   src_filter, limit, offset, ex_per, t0,
                   q2=None, keep=None, want_ctrl=True, context=0, facets=False) -> dict:
    """Complete v2 regex/adjacent-pair search with no match-count cap."""
    proximity = bool(q2)
    examples = (min(ex_per, _PROX_PAIRS_PER_KERNEL) if proximity else ex_per)
    if getattr(app.corpus.index, "supports_search_page", False):
        return _packed_search_page(app,
            q, nocase, arch_filter, ptx_filter, src_filter,
            limit, offset, examples, t0, q2, keep, want_ctrl, context, facets=facets)
    try:
        raw = app.corpus.index.packed_search(q, nocase, examples, q2,
                                   arch_filter or None)
    except C.MemberDemotedError as exc:
        return {"ok": False, "degraded": True, "error": str(exc)}
    except C.HELPER_ERRORS as exc:
        return {"ok": False, "error": f"regex error: {exc}"}
    matched = [m for m in raw["matches"]
               if (not arch_filter
                   or (app.corpus.index.get(m["id"]) or {}).get("arch", "") == arch_filter)
               and (keep is None or m["id"] in keep[2])
               and kid_ok(m["id"])]
    matched.sort(key=lambda m: (-m["count"], m["id"]))
    results = _search_result_rows(app, matched[offset:offset + limit],
                                  proximity, want_ctrl)
    pair = (dict(query_b=q2, proximity=True, dep="either",
                 candidates=len(matched)) if proximity else {})
    return _result_page(q, ptx_filter, src_filter, results,
                        len(matched), sum(m["count"] for m in matched), offset,
                        limit, t0, _arch_tally(app, [m["id"] for m in matched]),
                        **pair)


_SEARCH_CACHE_MAX = 64


@_checked_gallery
def api_search(app, query_string: str) -> dict:
    """TTL-cached search, keyed on the parsed query multiset (order-free)."""
    if app.cfg.search_cache_ttl <= 0:
        out = _api_search_uncached(app, query_string)
        if isinstance(out, dict):
            _attach_demangled(app, out.get("results"))
        return out
    # A dead membership misses.
    key = (getattr(app.corpus.index, "generation", None), tuple(sorted(
        (k, tuple(v)) for k, v in _qs(query_string).items())))
    hit = app.search.cache.lookup(key)
    if hit is not None:
        return {**hit, "cached": True}
    out = _api_search_uncached(app, query_string)
    if isinstance(out, dict):
        _attach_demangled(app, out.get("results"))
    if isinstance(out, dict) and out.get("ok"):
        app.search.cache.put(key, out)
    return out


def _api_search_uncached(app, query_string: str) -> dict:
    """Regex search over every corpus SASS instruction: q, limit, offset, arch, examples, nocase,
    ptx, src; with q2 a proximity search filtered by dep and stall_{a,b}_{min,max}."""
    qs = _qs(query_string)
    # A shared studio keeps the Followed-by (q2) search off, before any corpus work.
    if app.cfg.shared and (qs.get("q2", [""])[0]).strip():
        return D.off(D.FOLLOWED_BY_OFF)
    q = (qs.get("q", [""])[0]).strip()
    file_re = (qs.get("file", [""])[0]).strip()
    dir_re = (qs.get("dir", [""])[0]).strip()
    if not q and not (file_re or dir_re):
        return {"ok": False, "error": "missing regex query (q=)"}
    if len(q) > 512 or len(file_re) > 512 or len(dir_re) > 512:
        return {"ok": False, "error": "query too long"}
    refusal = C.corpus_refusal(
        app, "corpus index is still loading after a server restart — search "
             "returns automatically when the load finishes (can take a few "
             "minutes)")
    if refusal:
        return refusal if refusal.get("warming") else {
            **refusal, "hint": "run tools/build_corpus_index.py"}
    if not app.corpus.index.packed and not C.rg_ok(app):
        return {"ok": False, "error": "ripgrep not installed on server"}

    def _int(name, default, lo, hi):
        try:
            return max(lo, min(hi, int(qs.get(name, [str(default)])[0])))
        except (TypeError, ValueError):
            return default

    limit = _int("limit", 100, 1, 1000)
    offset = _int("offset", 0, 0, 1_000_000)
    ex_per = _int("examples", 3, 0, 20)
    nocase = (qs.get("nocase", ["0"])[0]).strip() in ("1", "true", "yes", "on")
    arch_filter = (qs.get("arch", [""])[0]).strip().lower()
    if arch_filter and C._corpus_owner(app, app.corpus.index, arch_filter) is None:
        deg = (getattr(app.corpus.index, "member_error_arches", None) or {}).get(
            arch_filter)
        return {"ok": False, "degraded": bool(deg),
                "error": (f"corpus member for {arch_filter} is unavailable "
                          f"({deg}) — the server retries it in the "
                          f"background; other architectures remain searchable"
                          if deg else
                          f"corpus search is unavailable for {arch_filter}")}
    def _either(name) -> str:
        value = (qs.get(name, ["either"])[0]).strip().lower()
        return value if value in ("with", "without") else "either"

    ptx_filter, src_filter, dep_filter = map(_either, ("ptx", "src", "dep"))
    # Stall bounds 0..15 come from verified words in the examples, else from the cubins.
    bounds: list = []
    for name in ("stall_a_min", "stall_a_max", "stall_b_min", "stall_b_max"):
        raw = (qs.get(name, [""])[0]).strip().lower()
        if raw in ("", "any"):
            bounds.append(None)
            continue
        try:
            val = int(raw)
        except ValueError:
            val = -1
        if not 0 <= val <= 15:
            return {"ok": False, "error": f"{name} must be 0..15 or any"}
        bounds.append(val)
    stall_bounds = tuple(bounds)
    stall_on = any(v is not None for v in stall_bounds)
    for side, lo, hi in (("A", stall_bounds[0], stall_bounds[1]),
                         ("B", stall_bounds[2], stall_bounds[3])):
        if lo is not None and hi is not None and lo > hi:
            return {"ok": False,
                    "error": f"stall {side}: min {lo} is above max {hi}"}
    want_ctrl = (qs.get("ctrl", ["1"])[0]).strip().lower() not in (
        "0", "false", "off", "no")
    ex_context = _int("context", 0, 0, 3)
    facets = getattr(app.corpus.index, "gallery", False) and qs.get("facets") == ["1"]
    # A shared studio stops the corpus-index helpers nobody has used (memory.py:release_idle). A search
    # starts those it may read through, its members' and the source corpus's, in the background before
    # any of it reads one, and says so at once; the page asks again until the answer comes
    # (app/results.js searchStartingRetryMs).
    if not app.corpus.wake(arch_filter or None):
        return {"ok": False, "starting": True, "error": C.HELPER_STARTING}
    keep = None
    if file_re or dir_re:
        if not arch_filter:
            return {"ok": False, "error":
                    "the file/source name filters need the Selected SM "
                    "scope (arch=)"}
        try:
            keep = _name_keep_ids(app, arch_filter, file_re, dir_re, nocase)
        except _re.error as exc:
            return {"ok": False, "error": f"name filter regex error: {exc}"}
        if keep is None:
            return {"ok": False,
                    "error": f"corpus search is unavailable for {arch_filter}"}

    def _echo(out: dict) -> dict:
        if (file_re or dir_re) and isinstance(out, dict) and out.get("ok"):
            out["file"] = file_re
            out["dir"] = dir_re
        return out

    if (keep is not None and not keep[1]) or (app.cfg.public and "with" in (ptx_filter, src_filter)):
        # No matched name: no helper call (an empty keep would mean unfiltered).
        return _echo(_result_page(q, ptx_filter, src_filter, [], 0, 0, offset,
                                  limit, None, {}))

    def _passes(want, has, kid) -> bool:
        return want == "either" or (
            has(app, app.corpus.index.get(kid)) == (want == "with"))

    def kid_ok(kid) -> bool:
        """The PTX and source filters."""
        return (_passes(ptx_filter, C._kernel_has_ptx, kid)
                and _passes(src_filter, C._kernel_has_src, kid))

    q2 = (qs.get("q2", [""])[0]).strip()
    if len(q2) > 512:
        return {"ok": False, "error": "second query too long"}
    if stall_on and not q2:
        return {"ok": False,
                "error": "the stall filters need a 2nd criterion (q2=)"}
    t0 = time.time()
    if not q:
        if q2:
            return {"ok": False,
                    "error": "the 2nd criterion needs a 1st (q=)"}
        return _echo(_name_only_listing(app, keep, kid_ok, ptx_filter,
                                        src_filter, limit, offset, t0))
    if q2:
        if stall_on and dep_filter == "either" and getattr(app.corpus.index, "gallery", False):
            return _echo(_packed_search_page(app,
                q, nocase, arch_filter, ptx_filter, src_filter, limit, offset,
                min(ex_per, _PROX_PAIRS_PER_KERNEL), t0, q2, keep, want_ctrl, stall=stall_bounds, facets=facets))
        if app.corpus.index.packed and dep_filter == "either" and not stall_on:
            return _echo(_packed_search(app,
                q, nocase, arch_filter, kid_ok, ptx_filter, src_filter,
                limit, offset, ex_per, t0, q2, keep, want_ctrl, facets=facets))
        if stall_on and not app.search.stall_sem.acquire(
                timeout=_STALL_SEARCH_WAIT_S):
            return {"ok": False, "busy": True, "error":
                    "server busy: a stall-filtered search is already "
                    "running — retry shortly"}
        try:
            return _echo(_proximity_search(app,
                q, q2, nocase, arch_filter, kid_ok, ptx_filter, src_filter,
                dep_filter, limit, offset, ex_per, t0,
                keep_gset=(keep[2] if keep else None),
                stall=(stall_bounds if stall_on else None)))
        except C.MemberDemotedError as exc:
            return {"ok": False, "degraded": True, "error": str(exc)}
        finally:
            if stall_on:
                app.search.stall_sem.release()

    if app.corpus.index.packed:
        return _echo(_packed_search(app,
            q, nocase, arch_filter, kid_ok, ptx_filter, src_filter,
            limit, offset, ex_per, t0, None, keep, want_ctrl, ex_context, facets=facets))

    MAX_LINES = 400_000

    t0 = time.time()
    proc, rc, err = _rg(_rg_cmd(app, q, MAX_LINES, nocase))
    if proc is None:
        return {"ok": False, "error": err if rc == -1 else f"regex error: {err}"}

    counts: dict[int, int] = {}
    examples: dict[int, list[str]] = {}
    lines = proc.stdout.splitlines()
    truncated = len(lines) > MAX_LINES
    for kid, text in _rg_hits(lines[:MAX_LINES]):
        counts[kid] = counts.get(kid, 0) + 1
        if ex_per and len(examples.get(kid, ())) < ex_per:
            examples.setdefault(kid, []).append(text)

    kids = [k for k in counts
            if (not arch_filter
                or (app.corpus.index.get(k) or {}).get("arch", "") == arch_filter)
            and (keep is None or k in keep[2]) and kid_ok(k)]
    kids.sort(key=lambda k: (-counts[k], k))
    total_kernels = len(kids)
    total_matches = sum(counts[k] for k in kids)
    page = kids[offset:offset + limit]

    results = [row for kid in page
               if (row := _kernel_row(app, kid, counts[kid],
                                      examples=examples.get(kid, [])))]

    return _echo(_result_page(q, ptx_filter, src_filter, results, total_kernels,
                              total_matches, offset, limit, t0,
                              _arch_tally(app, kids), truncated=truncated))


_KERNEL_CACHE_MAX = 48
# The most SASS rows a kernel reply carries; a longer kernel's reply has no words and no label map. The
# label store's builder (kernel_labels.main) skips the same kernels.
KERNEL_SASS_CAP = 60_000
# A shared studio's ic_error for a kernel whose .text bytes gave no words; like the other ic_error texts it has no
# full stop, as the page adds its own ("Instruction unavailable: <why>.", xray.js).
KERNEL_WORDS_OFF = "this kernel's instruction words need nvdisasm here, which is off on this shared studio"
# A shared studio's off_note for a kernel whose text names a branch target by a label it has no map for (only
# nvdisasm's listing gives one): the page shows it as plain text and turns off the two layers that need the targets.
KERNEL_LABELS_OFF = ("Branch targets are not resolved on this shared studio, which runs no nvdisasm, so the "
                     "blocks + CFG and live registers layers are off for this kernel.")


@_checked_gallery
def api_kernel(app, query_string: str) -> dict:
    """Full SASS + PTX expansion of one kernel id, cached."""
    qs = _qs(query_string)
    try:
        kid = int(qs.get("id", [""])[0])
    except (TypeError, ValueError):
        return {"ok": False, "error": "missing or bad kernel id"}
    refusal = C.corpus_refusal(app, "corpus index is still loading after a "
                                    "server restart — retry in a few minutes")
    if refusal:
        return refusal
    requested_arch = (qs.get("arch", [""])[0] or "").strip().lower()
    if requested_arch:
        rec = app.corpus.index.get(kid)
        if rec is None:
            return {"ok": False, "error": f"no kernel {kid}"}
        if rec.get("arch") != requested_arch:
            return {
                "ok": False,
                "error": f"kernel {kid} belongs to {rec.get('arch') or 'unknown'}, "
                         f"not {requested_arch}",
            }
    hit = app.search.kernels.lookup(kid)
    if hit is not None:
        return hit
    out = _build_kernel(app, kid)
    # Cache only heavy successes with expected encodings. A shared studio's words come from the .text bytes, and a
    # read that failed part way can return only the few words search memoized, so it caches only a reply where
    # every row got its word; any other is read again from the bytes, which is cheap.
    expects_ic = bool(out.get("cubin") and out.get("function")
                      and not out.get("sass_truncated"))
    partial = app.cfg.shared and None in (out.get("ic") or ())
    if out.get("ok") and (out.get("ic") or not expects_ic) and not partial:
        app.search.kernels.put(kid, out)
    return out


def _build_kernel(app, kid: int) -> dict:
    """Assemble the full SASS + PTX expansion for one kernel id (uncached)."""
    rec = app.corpus.index.get(kid)
    if rec is None:
        return {"ok": False, "error": f"no kernel {kid}"}
    sass = app.corpus.index.read_sass(rec)
    if app.cfg.public:
        # No auxiliary reads, source join, label store or byte recovery, even on a full local member.
        return {"ok": True, **C.kernel_ref(app, kid, rec), "sass": sass[:KERNEL_SASS_CAP],
                "sass_truncated": len(sass) > KERNEL_SASS_CAP, "ic_error": app.cubin_root()["detail"]}
    ptx = app.corpus.index.read_ptx(rec)
    linemap = app.corpus.index.read_linemap(rec)
    srcmap = app.corpus.index.read_srcmap(rec)
    srctext = app.corpus.index.read_srctext(rec)
    # Source twins fill only missing PTX/line/source; primary fields win.
    src_from_index = False
    if not (srcmap and srctext and ptx and linemap):
        src_kid = app.corpus.src_join.src_kid(rec)
        if src_kid is not None:
            src_rec = app.corpus.src.get(src_kid)
            if src_rec is not None:
                if not srcmap:
                    srcmap = app.corpus.src.read_srcmap(src_rec)
                    src_from_index = bool(srcmap)
                if not srctext:
                    srctext = app.corpus.src.read_srctext(src_rec)
                if not ptx:
                    ptx = app.corpus.src.read_ptx(src_rec)
                if not linemap:
                    linemap = app.corpus.src.read_linemap(src_rec)
    cubin = rec.get("cubin", "")
    n_full = rec.get("n_sass", len(sass))
    PTX_CAP_CHARS = 2_000_000
    sass_truncated = False
    if len(sass) > KERNEL_SASS_CAP:
        sass = sass[:KERNEL_SASS_CAP]
        sass_truncated = True
    ptx_truncated = False
    if ptx and len(ptx) > PTX_CAP_CHARS:
        ptx = ptx[:PTX_CAP_CHARS] + "\n; … (PTX truncated for display) …"
        ptx_truncated = True
    out = {
        "ok": True,
        "id": kid,
        "arch": rec.get("arch", ""),
        "function": rec.get("function", ""),
        "cubin": cubin,
        "cubin_base": os.path.basename(cubin),
        "n_sass": n_full,
        "sass": sass,
        "ptx": ptx,
        "has_ptx": ptx is not None,
        "sass_truncated": sass_truncated,
        "ptx_truncated": ptx_truncated,
    }
    if linemap:
        out["linemap"] = {int(a): v for a, v in linemap.items()}
    if srcmap:
        out["srcmap"] = {int(a): v for a, v in srcmap.items()}
        out["has_src"] = True
        out["src_from_index"] = src_from_index
    if srctext:
        out["srctext"] = srctext
    fn_name = rec.get("function", "")
    if cubin and fn_name and sass_truncated:
        # ic must align with the full listing: a truncated payload gets no bytes.
        out["ic_error"] = (f"kernel has {rec.get('n_sass', '?')} rows, past "
                           "the transfer cap — bytes are omitted for "
                           "truncated payloads")
    if cubin and fn_name and not sass_truncated:
        ic_error = None
        try:
            if app.cfg.shared:
                # A shared studio keeps nvdisasm off: the words come from the cubin's .text bytes, as search
                # reads them. The reply then has no label map, which only nvdisasm's listing gives, so the page
                # cannot resolve a branch target the corpus text writes as a label (SERVER.md "Kernel disassembly").
                words = D._section_ic_words(app, cubin, {fn_name: {addr for addr, _ in sass}}).get(fn_name)
                fmap = {"ic": words} if words else None
            else:
                fmap = D._disasm_function(app, cubin, fn_name)
        except C.InvalidGallery:
            raise
        except Exception as exc:  # pragma: no cover - defensive; the helper is safe
            fmap = None
            ic_error = f"byte recovery failed: {exc}"
        if not (fmap and fmap.get("ic")) and ic_error is None:
            rootres = app.cubin_root()
            root = rootres["root"]
            if not rootres["usable"]:
                ic_error = ("corpus cubin root is unavailable on this host "
                            f"({rootres['detail']}) — set VIEWER_CORPUS_ROOT "
                            "to the directory holding the corpus cubin blobs")
            elif root and not os.path.isdir(root):
                ic_error = (f"corpus cubin root {root} (via "
                            f"{rootres['source']}) is not present on this "
                            "host — restore it or set VIEWER_CORPUS_ROOT")
            else:
                try:
                    resolved = D._resolve_cubin(app, cubin)
                except RuntimeError as exc:
                    resolved, ic_error = None, f"cubin path rejected: {exc}"
                if ic_error is None and resolved is None:
                    ic_error = (f"cubin {cubin} not found under corpus root "
                                f"{root or '(unset)'} (via "
                                f"{rootres['source']})")
                elif ic_error is None:
                    ic_error = (KERNEL_WORDS_OFF if app.cfg.shared else
                                "disassembly produced no encodings for this "
                                "function")
        if ic_error:
            out["ic_error"] = ic_error
        if fmap and fmap.get("ic"):
            ic_by_addr = fmap["ic"]
            out["ic"] = [ic_by_addr.get(addr) for addr, _ in sass]
            out["ic_present"] = sum(1 for v in out["ic"] if v is not None)
            labels = D._corpus_label_names(fmap, sass)
            if labels:
                out["labels"] = labels
    # A shared studio takes the map a private viewer would give from the member's label store, made once from
    # the static corpus (kernel_labels.py). The store also says when that map is empty, so no note is needed.
    stored = (KL.labels_for(app, rec, sass) if app.cfg.shared and cubin and fn_name and not sass_truncated
              else None)
    if stored:
        out["labels"] = stored
    # Any target the text names in backticks counts, a call's too: the page looks such a target up by its name alone
    # (kernel.js parseBranch), and a subroutine's name may be one only the listing's label map resolves.
    if (app.cfg.shared and stored is None and "labels" not in out
            and any(D._RE_BACKTICK_LABEL.search(text) for _, text in sass)):
        out["off_note"] = KERNEL_LABELS_OFF
    return out


def _vk_base_name(app, vk: str, schema: dict | None = None) -> str | None:
    """The mnemonic of a variant key, from the schema or else the key."""
    v = ((schema or app.schema).get("variants") or {}).get(vk)
    if v and isinstance(v.get("base_name"), str) and v["base_name"]:
        return v["base_name"]
    _, _, rest = vk.partition(".")
    head = rest.split("_", 1)[0] if rest else ""
    return head or None


# The mnemonic after the kid tab and optional guard.
_RE_MNEMONIC_SAFE = _re.compile(r"^[A-Z][A-Z0-9_]*$")


def _index_candidate_kids(app, base_name: str, want: int, arch: str | None,
                          max_lines: int) -> "list[int] | None":
    """A reservoir sample of kernel ids holding this mnemonic, filtered by arch; None on
    infrastructure failure, [] for no match (never cached)."""
    if not app.corpus.index.ok or not (app.corpus.index.packed or C.rg_ok(app)):
        return None
    if not _RE_MNEMONIC_SAFE.match(base_name or ""):
        return []
    pat = r"\t(@!?U?P[0-9T]+ )?" + _re.escape(base_name) + r"([ .]|$)"
    if app.corpus.index.packed:
        pat = r"^(@!?U?P[0-9T]+ )?" + _re.escape(base_name) + r"([ .]|$)"
        try:
            matched = app.corpus.index.packed_search(
                pat, False, 0, arch=arch)["matches"]
        except C.HELPER_ERRORS:
            return None
        kids = [m["id"] for m in matched
                if not arch or (app.corpus.index.get(m["id"]) or {}).get("arch", "") == arch]
        import random
        random.shuffle(kids)
        return kids[:want]
    try:
        proc = subprocess.run(_rg_cmd(app, pat, max_lines), capture_output=True, text=True, timeout=20)
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode not in (0, 1):  # 1 = no matches.
        return None
    import random
    seen: set[int] = set()
    reservoir: list[int] = []
    n = 0
    for kid, _ in _rg_hits(proc.stdout.splitlines()):
        if kid in seen:
            continue
        if arch and (app.corpus.index.get(kid) or {}).get("arch", "") != arch:
            continue
        seen.add(kid)
        n += 1
        if len(reservoir) < want:
            reservoir.append(kid)
        else:
            j = random.randint(0, n - 1)
            if j < want:
                reservoir[j] = kid
    random.shuffle(reservoir)
    return reservoir


def api_isa_search(app, query_string: str) -> dict:
    """Substring search over the live schema's mnemonics and modifier tokens, grouped per mnemonic;
    q (>= 2 chars), optional sibling arch (viewerstore.isa_search_py)."""
    qs = _qs(query_string)
    q = (qs.get("q", [""])[0]).strip()
    if len(q) < 2:
        return {"ok": False, "error": "query must be at least 2 characters"}
    requested_arch = qs.get("arch", [""])[0]
    try:
        ctx = app.arch_ctx(requested_arch)
    except KeyError:
        return {"ok": False, "error": app.schema_request_error(requested_arch)}
    variants = (ctx["schema"] if ctx else app.schema).get("variants") or {}
    return VS.isa_search(variants, q)


def api_isa_forms(app, query_string: str = "") -> dict:
    """Form search (tools/isa_forms.py, docs/isa-forms.md) over the schema-bound form index;
    totals are exact. Without a built index it refuses and names the command that builds one."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    raw_q = qs.get("q", [""])[0]
    q = raw_q.strip()
    if not q:
        return {"ok": False, "error": "empty query"}
    if len(q) > 256:
        return {"ok": False, "error": "query too long"}
    scope = (qs.get("scope", [""])[0] or "").strip() or None
    any_order = (qs.get("any_order", ["0"])[0] or "0") not in ("0", "", "false")
    if app.cfg.public:
        # A public viewer's visitors are anyone: their text goes to ripgrep's backtracking PCRE2 as
        # literal text, each word on its own when any_order splits it; scope is escaped already.
        q = " ".join(_re.escape(t) for t in q.split()) if any_order else _re.escape(q)
    try:
        limit, offset = _limit_offset(qs, 100, 500)
    except ValueError:
        return {"ok": False, "error": "bad limit/offset"}
    import isa_forms as IF
    res = IF.search(None, arch, q, any_order=any_order, scope=scope,
                    limit=limit, offset=offset)
    if app.cfg.public and "q" in res:
        res["q"] = raw_q
    return res


def api_corpus_meta(app, query_string: str = "") -> dict:
    """Report global or architecture-scoped corpus metadata."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [""])[0] or "").strip().lower()
    refusal = C.corpus_refusal(app, "corpus index is still loading after a "
                                    "server restart — retry in a few seconds")
    if refusal:
        return refusal if app.cfg.public or refusal.get("warming") else {
            "ok": False, "meta": app.corpus.index.meta, "error": refusal["error"]}
    rg = bool(app.corpus.index.packed or C.rg_ok(app))
    if not arch:
        return {"ok": True, "meta": app.corpus.index.meta, "rg": rg,
                "src_kernels": 0 if app.cfg.public else app.corpus.src_join.union_count(app.corpus.index)}
    owner = C._corpus_owner(app, app.corpus.index, arch)
    if owner is None:
        deg = (getattr(app.corpus.index, "member_error_arches", None) or {}).get(arch)
        return {"ok": False,
                "error": (f"corpus member for {arch} is unavailable ({deg}) "
                          f"— retrying in the background" if deg else
                          f"corpus search is unavailable for {arch}")}
    counts = dict(C._corpus_arch_stats(app).get(arch) or {})
    meta = {
        **({} if app.cfg.public else {"corpus": (owner.meta or {}).get("corpus")}),
        "selected_arches": [arch],
        **counts,
    }
    return {
        "ok": True, "arch": arch, "meta": meta,
        "rg": bool(getattr(owner, "packed", False) or C.rg_ok(app)),
        "src_kernels": int(counts.get("source_kernels") or 0)
                       + int(counts.get("source_join_kernels") or 0),
    }


class State:
    """Search memos: responses, kernels, demangling, name lists, classifier."""

    def __init__(self, cfg, *, classify_pairs=True):
        self.cache = LRU(_SEARCH_CACHE_MAX, ttl=cfg.search_cache_ttl)
        self.kernels = LRU(_KERNEL_CACHE_MAX)
        self.demangle = LRU(_DEMANGLE_CACHE_MAX)
        self.names = LRU(PER_ARCH)
        self.names_lock = threading.Lock()
        # The offline CLI can show adjacent instructions and encoded stalls
        # without importing the scheduler or guessing dependencies.
        self.rw = {"tried": not classify_pairs, "classify": None}
        self.rw_lock = threading.Lock()
        self.stall_sem = threading.BoundedSemaphore(1)
