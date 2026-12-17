"""Command-line interface for lineinfo-split."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import glob
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Optional

from rsi_core import names as _names
from rsi_core.io import locked as io_locked
from rsi_core.mathmode import NO_FAST_MATH, with_default_math

from . import source_text
from .source_text import SourceNotUtf8

# The verbs live in cli_capture, cli_reports and cli_args; cli.<name> still finds them, and the parser
# reads its handlers through this module, so a patched cli.cmd_* is the one that runs.
_VERB_MODULES = ("cli_capture", "cli_reports", "cli_args")


def __getattr__(name: str):
    for mod in () if name.startswith("__") else _VERB_MODULES:    # the import system probes __path__
        found = vars(importlib.import_module("." + mod, __package__))
        if name in found:
            return found[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _kernel_out(args, suffix: str) -> str:
    return os.path.join(args.out, _names.cap_stem(args.kernel) + suffix)


class ArtifactNameCollision(Exception):
    pass


def _write_json_atomic(path: str, write, *, fsync: bool = True, binary: bool = False) -> None:
    # fsync=False is for the big derived catalogs the store re-renders: rename still replaces the
    # file whole.
    from .nofollow import atomic_output
    with atomic_output(path, "wb" if binary else "w", fsync=fsync, mkdir=True) as f:
        write(f)


def _index_lock(path: str):
    # A writer that holds this lock passes locked=True to _locked_json_index, since a second flock
    # from this process would block.
    return io_locked(path)


# Catalogs that grow on every edit are written compact: one C-encoder write instead of an indented walk.
_COMPACT_INDEXES = ("lineinfo-split/vindex@1", "lineinfo-split/xindex@1")


@contextlib.contextmanager
def _locked_json_index(path: str, schema: str, list_key: str, dump=json.dump, post=None, *,
                       fsync: bool = True, locked: bool = False):
    with (contextlib.nullcontext() if locked else _index_lock(path)):
        idx = {"schema": schema, list_key: []}
        with contextlib.suppress(Exception):    # a corrupt catalog is rebuilt by the write-back
            with open(path) as f:
                loaded = json.load(f)
            loaded.setdefault(list_key, [])
            idx = loaded
        yield idx
        if dump is json.dump and schema in _COMPACT_INDEXES:
            _write_json_atomic(path, lambda f: f.write(json.dumps(idx, separators=(",", ":"))), fsync=fsync)
        else:
            _write_json_atomic(path, lambda f: dump(idx, f, indent=2), fsync=fsync)
        if post is not None:
            post(idx)


def _default_shadow(source: str) -> str:
    return os.path.join("work", os.path.splitext(os.path.basename(source))[0] + ".shadow")


def _is_webui_data(out_dir: str) -> bool:
    return os.path.abspath(out_dir) == os.path.abspath(os.path.join("webui", "data"))


def cmd_split(args) -> int:
    shadow = args.shadow_dir or _default_shadow(args.source)
    if args.no_verify:
        from .splitter import split_tree
        res = split_tree(args.source, project_root=args.project_root, shadow_dir=shadow, arch=args.arch_num,
                         comments=not args.no_comments, parse_mode=args.parse_mode)
        output_src, map_of = res.output_src, res.map_dict
        per_file = ", ".join(f"{fl.path}: {fl.stmts_transformed}" for fl in res.files if fl.stmts_transformed
                             or fl.stmts_tracked)
        said = (f"[split] {args.source}: {res.stmts_transformed} split ({per_file}), {res.stmts_skipped} "
                f"skipped; shadow tree -> {shadow}  (UNVERIFIED — pass without --no-verify to guarantee "
                f"identical SASS)\n")
    else:
        from .verify import split_tree_verified
        vs = split_tree_verified(args.source, project_root=args.project_root, shadow_dir=shadow,
                                 arch=args.arch, comments=not args.no_comments, parse_mode=args.parse_mode,
                                 extra_flags=math_flags(args))
        output_src = vs.output_src

        def map_of():
            return {"schema": "lineinfo-split/map@1", "source_file": os.path.abspath(args.source),
                    "project_root": vs.project_root, "shadow_dir": os.path.abspath(vs.shadow_dir),
                    "files": [f_["path"] for f_ in vs.files], "verified": vs.verified, "note": vs.note,
                    "notes": vs.notes, "stmts_split": vs.stmts_split, "parts": vs.parts}
        flag = ("verified machine-code identical ✓" if vs.verified else "NOT verified")
        said = (f"[split] {args.source}: {vs.note}  [{flag}]; shadow tree "
                f"({len(vs.files)} file(s)) -> {shadow}\n")
    if args.output:
        with open(args.output, "w") as f:
            f.write(output_src)
    if args.map:
        with open(args.map, "w") as f:
            json.dump(map_of(), f, indent=2)
    sys.stderr.write(said)
    if not args.output and not args.map:
        sys.stdout.write(output_src)
    return 0


def cmd_verify(args) -> int:
    from . import nvtools
    from .splitter import split_tree
    from .verify import (compile_linked_pair, granularity, make_modid_witness, mint_proof_link,
                         point_proof_link, release_proof_link, search_dirs, shadow_include_flags,
                         verify_equivalence)
    shadow = args.shadow_dir or _default_shadow(args.source)
    # the proof compiles search the project root (-I <link>): the parse and the granularity
    # compiles search it too, or a root header an angle include reads is missing from the shadow
    incs = search_dirs(None, args.project_root or os.path.dirname(os.path.abspath(args.source)))
    r = split_tree(args.source, project_root=args.project_root, shadow_dir=shadow,
                   arch=args.arch_num, parse_mode=args.parse_mode, extra_includes=incs)
    split_main = os.path.join(shadow, r.files[0].path)
    sflags = shadow_include_flags(shadow, r.project_root, incs)
    work = tempfile.mkdtemp(prefix="lis_cliverify_")
    link = mint_proof_link(work)
    root = os.path.realpath(r.project_root)
    try:
        spell, extra, r1, r2 = compile_linked_pair(
            link, root, shadow, r.files[0].path, arch=args.arch, opt="-O3", base_extra=math_flags(args),
            oc=os.path.join(work, "orig.cubin"), sc=os.path.join(work, "split.cubin"), map_includes=True)
        if r1 is None or r1.returncode == 0:
            rep = verify_equivalence(spell, spell, arch=args.arch, workdir=work, extra=extra,
                                     extra_split=extra, reuse_orig=True, split_result=r2,
                                     pre_witness=lambda: point_proof_link(link, root),
                                     modid_witness=make_modid_witness(link, shadow, r.files[0].path, spell,
                                                                      extra, args.arch, "-O3", work),
                                     only_kernels=(args.kernels or None))
    finally:
        release_proof_link(link)
    if r1 is not None and r1.returncode != 0:
        sys.stderr.write("original does not compile:\n" + nvtools.clip_stderr(r1.stderr, 2000, 800) + "\n")
        return 2
    print(rep.summary())
    if rep.orig_error or rep.split_error:
        print((rep.orig_error or "") + (rep.split_error or ""))
        return 2
    mf = math_flags(args)
    for g in granularity(args.source, split_main, arch=args.arch,
                         extra=[x for d in incs for x in ("-I", d)] + mf, extra_split=sflags + mf):
        print(f"  [{g.func}] attribution points {g.orig_lines} -> {g.split_lines} "
              f"source lines; worst single-line aggregation {g.orig_max} -> {g.split_max}")
    return 0 if rep.identical else 1


def cmd_disasm(args) -> int:
    from . import nvtools
    try:
        insns = nvtools.disasm(args.cubin)
    except nvtools.DisasmError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    if not insns:
        print(f"{args.cubin}: 0 instructions disassembled (valid cubin, but empty or no .text section)")
        return 0
    for i in insns:
        loc = f"{i.file}:{i.line}" if i.line else "-"
        print(f"{i.func:20} /*{i.addr:#06x}*/ {i.sass:50} ; {loc}")
    if not any(i.line for i in insns):
        sys.stderr.write(f"note: {args.cubin} carries no -lineinfo attribution "
                         f"({len(insns)} instructions, none map to a source line)\n")
    return 0


def cmd_pipeline(args) -> int:
    from . import items
    from .pipeline import run_pipeline
    try:
        res = run_pipeline([hit for p in args.sources for hit in (glob.glob(p) or [p])],
                           arch=args.arch, opt_ptxas=args.ptxas, out_dir=args.out, workdir=args.workdir,
                           nvcc_flags=math_flags(args), project_root=args.project_root,
                           replace_index=args.replace_index)
    except items.ItemError as e:
        if e.code not in ("reserved_name", "name_taken", "store_layout"):
            raise
        if e.code == "store_layout":
            # the data dir (--out) or the work dir (--workdir), whichever the message names
            hint = (f"pipeline writes into --out ({args.out}) and the work directory "
                    f"{os.path.abspath(args.workdir)}; carry an old store's pair offline with "
                    "`lineinfo-split store carry-over`, or pass another --out or --workdir")
        else:
            hint = "rename the source file"
        print(f"refused ({e.code}): {e}; {hint}", file=sys.stderr)
        return 2
    failed = 0
    for k in res["kernels"]:
        flag = "==" if k["identical"] else ("!!" if k["identical"] is False else "??")
        print(f"  {k['kernel']:16} {flag} split={k['stmts_transformed']:2}  -> {args.out}/{k['file']}")
        why = None
        if not k.get("compiled", True):
            try:
                with open(os.path.join(args.out, k["file"])) as f:
                    err = json.load(f).get("compile_stderr") or ""
            except (OSError, ValueError):
                err = ""
            first = next((ln for ln in err.splitlines() if "error" in ln),
                         err.strip().splitlines()[0] if err.strip() else "?")
            why = f"{k['kernel']}: compile failed: {first.strip()}"
        elif k["identical"] is False:
            why = f"{k['kernel']}: the split build is NOT identical to the original (see `verify`)"
        if why is not None:
            failed += 1
            print(why, file=sys.stderr)
    for r in res.get("refused") or []:
        # a kernel a delete holds, or one deleted since the run began: the rest were built
        failed += 1
        print(f"{r['kernel']}: refused ({r['code']}): {r['error']}", file=sys.stderr)
    from .items import views
    views.export_file(args.out, "index")
    print(f"[pipeline] wrote {len(res['kernels'])} artifact(s) + index.json to {args.out}")
    print("Open the UI with:  kernelscope serve  (loopback; live API enabled)\n"
          "Viewer-only mode: kernelscope serve --no-allow-run")
    return 1 if failed else 0


def _dim(s: str):
    return tuple(([int(x) for x in str(s).split(",")] + [1, 1, 1])[:3])


def math_flags(args) -> list:
    """The nvcc math flags a CLI build of a user kernel takes: fast math unless --no-fast-math."""
    return with_default_math([NO_FAST_MATH] if getattr(args, "no_fast_math", False) else None)


def _cubin_of(target: str, arch: str, out_dir: str, includes=None, flags=None) -> str:
    """``target`` itself, or a .cu compiled with ``flags`` (None: the fast-math default)."""
    if target.endswith(".cubin"):
        return target
    source_text.refuse_if_not_utf8(target, target)     # refused by name before nvcc reads it
    from . import nvtools
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.splitext(os.path.basename(target))[0] + f".{arch}.cubin")
    cp = nvtools.compile_cubin(target, path, arch=arch,
                               extra=[f"-I{d}" for d in (includes or [])]
                               + (with_default_math(None) if flags is None else list(flags)))
    if cp.returncode != 0:
        raise RuntimeError(f"nvcc failed:\n{nvtools.clip_stderr(cp.stderr, 2000, 800)}")
    return path


_EXIT_PARTIAL = 4
_EXIT_INPUTS_DIFFER = 5
_EXIT_NOTHING_PAIRED = 6


def _tdiff_exit(summary: dict) -> int:
    v = summary.get("verdict")
    if isinstance(v, dict) and v.get("outcome") in ("equal", "differs", "not_compared"):
        # the one verdict (trace.trace_verdict): "not compared" is no pass and no difference
        if v["outcome"] == "not_compared":
            return _EXIT_INPUTS_DIFFER if v.get("reason") == "inputs_differ" else _EXIT_NOTHING_PAIRED
        if v["outcome"] == "differs":
            return 1
        return _EXIT_PARTIAL if v.get("reason") == "partial" else 0
    if (summary.get("inputs") or {}).get("same") is False:
        return _EXIT_INPUTS_DIFFER
    # no record paired: no verdict, neither a difference nor an empty "identical" (a lane that EXITed
    # differently on the two sides is a difference by itself)
    if summary.get("n_compared") == 0 and not summary.get("exit_moved"):
        return _EXIT_NOTHING_PAIRED
    if summary.get("identical"):
        return 0 if summary.get("complete", True) else _EXIT_PARTIAL
    return 1


def cmd_serve(args) -> int:
    from .serve import serve
    return serve(args)


def _print_table(cols, rows) -> None:
    if not rows:
        return
    widths = {k: max(len(h), *(len(str(r.get(k, ""))) for r in rows)) for k, h in cols}
    print("  ".join(h.ljust(widths[k]) for k, h in cols))
    for r in rows:
        print("  ".join(str(r.get(k, "")).ljust(widths[k]) for k, _ in cols))


def _policy_change(sets) -> dict:
    """``KEY=VALUE`` items as a retention change: JSON values (bare text stays text), dotted
    keys nest (``target.max_versions=200``)."""
    change: dict = {}
    for item in sets:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set {item!r} is not KEY=VALUE")
        try:
            val = json.loads(raw)
        except ValueError:
            val = raw
        *path, last = key.split(".")
        node = change
        for p in path:
            node = node.setdefault(p, {})
        node[last] = val
    return change


def cmd_presets_install(args) -> int:
    from . import preset_bake
    try:
        summary = preset_bake.install_into(args.data, args.workdir, args.arch,
                                           parts=[p.strip() for p in args.parts.split(",") if p.strip()])
    except (preset_bake.BakeError, OSError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 1
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def _share_store(args):
    from . import share_store
    return share_store.ShareStore(os.path.abspath(args.dir) if args.dir else share_store.share_dir())


def cmd_share_rm(args) -> int:
    from . import share_store
    try:
        gone = _share_store(args).remove(args.id)
    except share_store.ShareRefused as e:
        sys.stderr.write(f"error: {e.error}\n")
        return 2
    print(f"[share rm] {args.id}: " + ("removed" if gone else "no such link"))
    return 0 if gone else 1


def cmd_share_who(args) -> int:
    from . import share_store
    try:
        lines = _share_store(args).makers(args.id)
    except share_store.ShareRefused as e:
        sys.stderr.write(f"error: {e.error}\n")
        return 2
    for line in lines:
        print(line)
    return 0


def cmd_store_carry_over(args) -> int:
    from . import carryover
    try:
        doc = carryover.carry_over(args.from_data, args.from_workdir, args.data, args.workdir,
                                   in_place=args.in_place)
    except carryover.CarryError as e:
        sys.stderr.write(f"error: the private carry did not complete ({e.code}): {e}\n")
        return 2
    if args.report:
        fd = os.open(args.report, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
    if args.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
        return 0
    print(f"carried {args.from_data} into {args.data} in {doc['seconds']:.1f} s")
    width = max((len(k) for k in doc["counts"]), default=4)
    print(f"  {'kind':<{width}}  {'old':>8}  {'new':>8}")
    for kind, n in doc["counts"].items():
        print(f"  {kind:<{width}}  {n['old']:>8}  {n['new']:>8}")
    for k, v in doc["files"].items():
        print(f"  files {k}: {v}")
    for k, v in doc["left_out"].items():
        print(f"  left out: {k} ({v})")
    print(f"  not carried: {len(doc['not_carried'])}")
    for row in doc["not_carried"]:
        print(f"    {row['path']}: {row['reason']}")
    for note in doc["notes"]:
        print(f"  note: {note}")
    return 0


def cmd_store_retention(args) -> int:
    from . import retention as _ret
    data, work = os.path.abspath(args.data), os.path.abspath(args.workdir)
    if args.set:
        try:
            change = _policy_change(args.set)
        except ValueError as error:
            sys.stderr.write(f"error: {error}\n")
            return 2
        from .items.workspace_records import settings_guard
        path = os.path.join(data, 'settings.json')
        # Every writer, including a deferred sweep, merges against the same guarded snapshot.
        with settings_guard(data):
            try:
                with open(path) as stream:
                    doc = json.load(stream)
            except FileNotFoundError:
                doc = {}
            except (OSError, ValueError) as error:
                sys.stderr.write(f"error: {path} does not read as JSON ({error}); fix it first\n")
                return 2
            if not isinstance(doc, dict):
                sys.stderr.write(f"error: {path} is not a JSON object; fix it first\n")
                return 2
            try:
                old = doc.get(_ret.SETTING)
                new = _ret.merged(old if isinstance(old, dict) else {}, change)
                _ret.coerce(new)
            except ValueError as error:
                sys.stderr.write(f"error: {error}\n")
                return 2
            if new:
                doc[_ret.SETTING] = new
            else:
                doc.pop(_ret.SETTING, None)
            _write_json_atomic(path, lambda stream: json.dump(doc, stream, indent=1, sort_keys=True),
                               fsync=False)
        print(f"[retention] policy saved: {json.dumps(_ret.summary(_ret.load(data)[0]))}")
    pol, why = _ret.load_and_why(data)
    if why:
        sys.stderr.write(f"warning: {why}\n")
    if args.apply and pol["mode"] != "on":
        sys.stderr.write(f"error: retention is in mode {pol['mode']!r}, which deletes nothing; "
                         "--set mode=on first, once the dry run looks right\n")
        return 1
    p = _ret.plan(data, work, pol, target=args.target, project=args.project, ids=args.ids)
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    if args.apply:
        out["applied"] = _ret.apply(data, work, p, actor="human:local",
                                    still_on=lambda: _ret.load(data)[0]["mode"] == "on")
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    gb = lambda b: f"{b / 1e9:.2f} GB"            # noqa: E731
    print(f"[retention] mode {pol['mode']}: {out['versions']} versions hold {gb(out['bytes'])}; "
          f"{'deleted' if args.apply else 'would delete'} {out['delete']['versions']} "
          f"({gb(out['delete']['bytes'])}), keeping {out['keep']['versions']} "
          f"({gb(out['keep']['bytes'])})")
    for why_, a in out["by_reason"].items():
        print(f"  {why_:16s} {a['versions']:6d} versions  {gb(a['bytes'])}")
    print(f"  protected: {out['protected']['versions']} versions "
          + ", ".join(f"{k} {n}" for k, n in out["protected"]["by_reason"].items()))
    for o in out["over_cap"]:
        print(f"  over cap: {o['scope']} {o['name']}: {o['versions']} versions, "
              f"{gb(o['bytes'])} ({o['why']})")
    for t in out["targets"][:10]:
        print(f"  {t['target']}: {t['versions']} of {t['versions'] + t['kept']} go, "
              f"{gb(t['bytes'])}")
    for g in out.get("ids") or []:
        print(f"  {g['id']} {g['target']} {g['created_at']} {g['reason']} {g['bytes']} B")
    return 0


def cmd_reset(args) -> int:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        args.url.rstrip("/") + "/api/reset",
        data=json.dumps({"name": args.name, "to": args.to,
                         **({"file": args.file} if args.file else {})}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        try:
            out = json.load(e)
        except ValueError:
            out = {"ok": False, "error": f"HTTP {e.code}"}
    except OSError as e:
        sys.stderr.write(f"error: no serve at {args.url} ({e})\n")
        return 2
    if args.json:
        print(json.dumps(out, indent=1))
    if not out.get("ok"):
        sys.stderr.write(f"error: {out.get('error') or out}\n")
        return 1
    if not args.json:
        rs = out.get("reset") or {}
        before = rs.get("before") or {}
        print(f"[reset] {out.get('name')}: " + (out.get("note") if out.get("unchanged") else
              f"now at {rs.get('label') or rs.get('state')} ({out.get('version_id')})"
              + (f"; where it was is bookmarked as \u201c{before['label']}\u201d"
                 if before.get("label") else "")))
        for w in out.get("warnings") or []:
            print(f"  warning: {w}")
    return 0


def cmd_stage_ledger(args) -> int:
    from .serve.ledger_ops import LedgerRefusal
    from .serve.stage_ledger import stage_groups, load_stage_ledger, row_stage_ms, stage_ledger_path, stage_summary
    path = stage_ledger_path(args.workdir)
    try:
        ledger = load_stage_ledger(args.workdir)
    except LedgerRefusal as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n  delete the file to start a fresh ledger\n")
        return 2
    entries = [e for e in ledger["entries"] if isinstance(e, dict)]
    for key, attr in (("op", "op"), ("name", "name"), ("arch", "arch_filter")):
        if want := getattr(args, attr, None):
            entries = [e for e in entries if e.get(key) == want]
    summary, groups = stage_summary(entries), stage_groups(entries)
    print(f"[stage-ledger] {path}: {len(entries)} row(s), {len(groups)} group(s)")
    if not entries:
        print(f"  (no rows — run an op through `serve --workdir {args.workdir}` first)")
        return 0
    # groups first: a median across two kernels or packages is a mixture, not a trend
    _print_table([("op", "op"), ("name", "name"), ("arch", "arch"), ("pkg", "pkg"), ("n", "rows")], groups)
    print()
    _print_table([("op", "op"), ("stage", "stage"), ("n", "n"), ("median_ms", "median"), ("last_ms", "last"),
                  ("min_ms", "min"), ("max_ms", "max"), ("median_sum_ms", "sum")], summary)
    if args.limit:
        print()
        _print_table([("t", "when"), ("op", "op"), ("name", "name"), ("ok", "ok"), ("total", "total"),
                      ("stages", "stages")],
                     [{"t": (time.strftime("%m-%d %H:%M:%S", time.localtime(e.get("t")))
                             if isinstance(e.get("t"), int) else "?"), "op": e.get("op"),
                       "name": e.get("name") or "", "ok": "ok" if e.get("ok") else "FAIL",
                       "total": e.get("total_ms"),
                       "stages": " ".join(f"{k}={v}" for k, v in row_stage_ms(e) if k != "total")}
                      for e in entries[-args.limit:]])
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"schema": ledger.get("schema"), "path": path, "entries": entries, "summary": summary,
                       "groups": groups}, f, indent=1)
        print("wrote", args.json)
    return 0


def cmd_plan_new(args) -> int:
    if args.output and os.path.exists(args.output) and not args.force:
        sys.stderr.write(f"error: {args.output} exists; pass --force to replace it\n")
        return 2
    from . import plan_file
    from .serve import plan_render
    work = tempfile.mkdtemp(prefix="lis_plan_new.")
    try:
        try:
            cubin = _cubin_of(args.source, args.arch, work, args.include)
        except RuntimeError as e:
            print(e)
            return 2
        name = plan_file._name_of(args.source)
        cfg = plan_file._cfg(work, os.path.dirname(os.path.abspath(args.source)), name, args.source,
                             args.arch)
        facts, err = plan_render.source_default_plan_facts(cfg, name, cubin, args.kernel, args.source)
        if err is not None:
            sys.stderr.write(f"error: plan-new: {plan_file._refusal_text(err)}\n")
            return 2
        text = plan_render.render_toml(facts, args.comments)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    assumed = (f"grid {facts['grid']} ({facts['for_n_note']}, n = {facts['n']}), "
               f"block {facts['block']}, smem {facts['smem']}")
    head, sep, rest = text.partition("\n")
    text = (f"{head}{sep}# launch assumed: {assumed}; this is the default for a kernel with no launch "
            f"record: set grid, block and smem for your problem\n{rest}")
    note = (f"   launch assumed: {assumed} (no launch record here: the "
            "serve's default for a fresh kernel); set yours in the plan")
    if not args.output:
        sys.stdout.write(text)
        print(note, file=sys.stderr)
        return 0
    _write_json_atomic(args.output, lambda f: f.write(text))
    print(f"[plan-new] wrote {args.output}; run with it: lineinfo-split ktime "
          f"{args.source} --kernel {facts['symbol']} --plan-file {args.output}")
    print(note)
    if facts.get("symbol_note"):
        print(f"   note: {facts['symbol_note']}")
    return 0


def cmd_plan_args(args) -> int:
    from . import plan_file
    try:
        doc = plan_file.plan_args(args.plan, source=args.source, kernel=args.kernel, cubin=args.cubin,
                                  shapes="all" if args.all_shapes else args.shapes, variants=args.variants,
                                  num_sms=args.num_sms, grid=args.grid, block=args.block,
                                  gpu_type=args.gpu_type, arch=args.arch, digests=args.digests,
                                  worker_caps=args.worker_caps, expected_dir=args.expected_dir,
                                  includes=args.include or ())
    except plan_file.PlanFileError as e:
        sys.stderr.write(f"error: plan-args: {e}\n")
        return 2
    text = json.dumps(doc, sort_keys=True)
    if args.output:
        _write_json_atomic(args.output, lambda f: f.write(text))
    else:
        sys.stdout.write(text + "\n")
    return 0


def _write_verdict_json(path: Optional[str], verdict: dict) -> None:
    from .json_indent import dump_json
    if path:
        with open(path, "w") as f:
            dump_json(verdict, f, indent=1)
        print("wrote", path)


def cmd_crossval(args) -> int:
    from . import crossval
    ok_env, why = crossval.available()
    if not ok_env:
        print("crossval unavailable:", why)
        return 2
    v = crossval.cross_validate(args.source, args.kernel, arch=args.arch, grid=_dim(args.grid),
                                block=_dim(args.block), max_slots=args.max_slots, gpu_type=args.gpu_type,
                                nvcc_flags=math_flags(args))
    print(crossval.to_text(v))
    _write_verdict_json(args.json, v)
    return 0 if v.get("ok") else 1


def cmd_crossval_asm(args) -> int:
    from . import crossval_asm
    ok_env, why = crossval_asm.available()
    if not ok_env:
        print("crossval-asm unavailable:", why)
        return 2
    v = crossval_asm.cross_validate_asm(args.cubin, max_report=args.max_report)
    print(crossval_asm.to_text(v))
    _write_verdict_json(args.json, v)
    return 2 if v.get("error") else 0 if v.get("ok") else 1


def _inline_sass_fork_policy(serial_on_single_cpu):
    """A fresh CLI pinned to one CPU finishes the edit sooner with serial speculative work."""
    if serial_on_single_cpu and "KBOX_SCHED_SPECULATE" not in os.environ:
        try:
            # A Linux affinity mask describes one thread. Other threads may have different masks.
            if len(os.sched_getaffinity(0)) == 1 and os.listdir("/proc/self/task") == [str(os.getpid())]:
                from rsi_core import speculate
                return speculate.allow(False)
        except (AttributeError, OSError):
            pass
    return contextlib.nullcontext()


def cmd_inline_sass(args) -> int:
    from . import nvtools
    from .inline_sass import driver
    # the person's own flags, where a comma list of folders becomes one option per folder
    own = nvtools.split_search_lists(getattr(args, "nvcc_flag", None) or [])
    try:
        flags = with_default_math(own + ([NO_FAST_MATH] if getattr(args, "no_fast_math", False) else []))
    except ValueError as e:
        print(f"inline-sass REFUSED_COMPILE: {e}")
        return 1
    extra = [f"-D{d}" for d in (getattr(args, "define", None) or [])] + flags
    if debug := [f for f in extra if f in ("-G", "--device-debug")]:
        print(f"inline-sass REFUSED_COMPILE: {debug[0]} builds are refused: debug codegen "
              "reorders and duplicates the marker loops; build without it")
        return 1
    with open(args.source, "rb") as f:
        src = f.read()
    # one that is not UTF-8 is refused by name before the rewrite or a compile reads it
    source_text.utf8_text(src, args.source)
    mode, mode_level = args.mode, None
    if getattr(args, "mode_via", None):
        if mode is None:
            print("inline-sass REFUSED_SYNTAX: --mode-via names the setting that chose --mode; give --mode too")
            return 1
        from .inline_sass.modes import ModeLevel
        mode_level = ModeLevel("global", args.mode_via)
    if getattr(args, "safe_twin", False):
        if getattr(args, "force", False):
            print("inline-sass REFUSED_SYNTAX: --safe-twin builds every block in "
                  "nvidia_mimicry; --force would undo that")
            return 1
        from .inline_sass.rewrite import safe_twin
        from .inline_sass.syntax import DEFAULT_SCHED_MODE
        src = safe_twin(src, file_label=os.path.basename(args.source))
        mode, mode_level = DEFAULT_SCHED_MODE, None
    # the C++ defines are the #NAME rows' values too, as a serve's build gives them (plan_build_defines.build_cpp_values)
    from .plan_defines import token_pairs
    sass_values = {None: token_pairs(args.define)} if getattr(args, "define", None) else None
    workdir, keep = args.keep_work or tempfile.mkdtemp(prefix="inline_sass_"), bool(args.keep_work)
    try:
        with _inline_sass_fork_policy(getattr(args, "serial_on_single_cpu", False)):
            r = driver.compile_and_patch(src, arch=args.arch, workdir=workdir, mode=mode, mode_level=mode_level,
                                         functions=args.function or None, keep=keep,
                                         file_label=os.path.basename(args.source),
                                         force=bool(getattr(args, "force", False)), extra=extra or None,
                                         sass_values=sass_values)
        from .json_indent import dump_json
        print(r.summary())
        for line in r.refusal_lines():
            print(line)
        for w in r.warnings:
            print("  warning:", w)
        if r.timings_ms:
            print("  timings (ms):")
            for key, val in sorted(r.timings_ms.items(), key=lambda kv: (kv[0] == "total", kv[0])):
                if isinstance(val, dict):
                    inner = "  ".join(f"{k}={v:.0f}" for k, v in sorted(val.items())
                                      if isinstance(v, (int, float)))
                    print(f"    {key:<16} {inner}")
                elif isinstance(val, (int, float)):
                    print(f"    {key:<16} {val:8.1f} ms")
        if r.ok and args.output:
            with open(args.output, "wb") as f:
                f.write(r.cubin_b)
            print("  wrote", args.output)
        if args.json:
            with open(args.json, "w") as f:
                dump_json(r.to_json_dict(), f, indent=1)
            print("  wrote", args.json)
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)
    return 0 if r.ok else 2 if r.code == "REFUSED_UNAVAILABLE" else 1


class _ArchExit(BaseException):
    pass


def _arch_num(arch: Optional[str]) -> Optional[int]:
    if not arch:
        return None
    try:
        return int("".join(c for c in arch if c.isdigit())) * 10
    except ValueError:
        return 890


class _LazyArch(argparse.Namespace):
    # An absent --arch resolves on its first read, after the verb checked its own arguments, and only
    # for a verb that needs one (trace-diff of two stored traces does not).
    def __getattribute__(self, name):
        if name in ("arch", "arch_num", "_arch_target"):
            d = object.__getattribute__(self, "__dict__")
            if d.get("_arch_pending"):
                d["_arch_pending"] = False
                _resolve_arch_now(self)
        return object.__getattribute__(self, name)


def _prepare_arch(args) -> Optional[int]:
    if not args.__dict__.get("_arch_resolve"):
        args.arch_num = _arch_num(args.__dict__.get("arch"))
        return None
    from . import arch_resolve
    if boundary := args.__dict__.get("boundary"):
        if (why := arch_resolve.select_boundary(boundary)) is not None:
            sys.stderr.write(f"error: {why}\n")
            return 2
    if arch := args.__dict__.get("arch"):
        args._arch_target = arch_resolve.Target(arch, "flag", f"--arch {arch}")
        args.arch_num = _arch_num(arch)
        return None
    args.__class__ = _LazyArch
    args.__dict__.update(_arch_pending=True, arch=None, arch_num=None, _arch_target=None)
    return None


def _advanced_target_refusal(args) -> Optional[int]:
    """Check capture and SASS comparison targets before warming a worker or creating output."""
    from rsi_core import distribution
    if not distribution.CUDA_ONLY_SMS:
        return None
    # Without --arch the lazy resolver already reads the target from the cubin.
    target = getattr(args, "target", None)
    own = None
    if args.__dict__.get("arch") and isinstance(target, str) and target.endswith(".cubin"):
        from .launch.gpu import cubin_arch
        own = cubin_arch(target)
    why = distribution.advanced_refusal(own, args.arch)
    if not why:
        return None
    verb = getattr(args, "cmd", None)
    if verb in ("ktime", "sass-trace"):
        from .cli_capture import _refused, _remove_stale
        _remove_stale(args.error_file, getattr(args, "summary_file", None))
        if verb == "ktime":
            from .ktime.model import KtimeError
            return _refused(args, verb, "plan", KtimeError("ktime_arch", why))
        from .sasstrace.model import SasstraceError
        return _refused(args, verb, "plan", SasstraceError("sasstrace_arch", why))
    if verb == "crossval":
        _write_verdict_json(args.json, {"schema": "lineinfo-split/crossval@1", "ok": False,
                                        "error": "cuda_only_arch", "detail": why})
    sys.stderr.write(f"error: {why}\n")
    return 2


def _resolve_arch_now(args) -> None:
    from . import arch_resolve
    d = args.__dict__
    target_file = d.get("target")
    if isinstance(target_file, str) and target_file.endswith(".cubin"):
        from rsi_core.arches import canonical_arch
        from .launch.gpu import cubin_arch
        if own := canonical_arch(cubin_arch(target_file) or "", alias=True):
            t = arch_resolve.Target(own, "cubin", f"{os.path.basename(target_file)}'s ELF header")
            print(f"{arch_resolve.PROG}: {t.line()}", file=sys.stderr, flush=True)
            d.update(arch=own, arch_num=_arch_num(own), _arch_target=t)
            return
    gpu_type = d.get("gpu_type")
    plan_said = None
    if gpu_type is None and "plan_file" in d:
        # a launching verb (one that takes --plan-file) targets its plan's gpu: the --plan-file over
        # the kernel's #plan block in its source
        from . import plan_file
        try:
            infile = plan_file.verb_infile_layer(d)
            if d.get("plan_file") or infile is not None:
                gpu_type = plan_file.plan_gpu(d.get("plan_file"), infile)
                if gpu_type is not None:
                    plan_said = f"(the gpu of {plan_file.plan_label(d.get('plan_file'), infile)})"
        except plan_file.PlanFileError as e:
            raise _ArchExit(f"error: {e}") from None
    # a verb that runs on a boundary takes its arch from the live catalog, not the 24 h cache
    live = d.get("_arch_live", False)
    try:
        t = arch_resolve.resolve(None, gpu_type=gpu_type, boundary=d.get("boundary"),
                                 live=bool(live(args) if callable(live) else live),
                                 announce=plan_said is None)
    except arch_resolve.ArchUnresolved as e:
        raise _ArchExit(f"{arch_resolve.PROG}: {e}") from None
    if plan_said is not None:
        t = dataclasses.replace(t, detail=t.detail.replace("(--gpu-type)", plan_said))
        print(f"{arch_resolve.PROG}: {t.line()}", file=sys.stderr, flush=True)
    d.update(arch=t.arch, arch_num=_arch_num(t.arch), _arch_target=t)


def _refuse_sources_not_utf8(args) -> None:
    """Raise SourceNotUtf8 for a verb's CUDA ``source`` when it is not UTF-8, before the verb
    parses, splits or compiles anything. A .cu ``target`` is checked where it is compiled
    (_cubin_of), match's two sources in cmd_match, and pipeline's ``sources`` one by one
    (pipeline.run_pipeline), so the rest still build. A path that is not a file is the verb's
    own to report."""
    path = getattr(args, "source", None)
    if isinstance(path, str):
        source_text.refuse_if_not_utf8(path, path)


def _plan_comment_present(args) -> bool:
    """Whether the verb's source holds its kernel's #plan comment. A block the scanner refuses counts
    as present, so the plan reader reports it in its own words."""
    from . import plan_file
    try:
        return plan_file.verb_infile_layer(vars(args)) is not None
    except plan_file.PlanFileError:
        return True


def main(argv=None) -> int:
    from .cli_args import _build_parser
    args = _build_parser().parse_args(argv)
    try:
        _refuse_sources_not_utf8(args)
    except SourceNotUtf8 as e:
        sys.stderr.write(f"refused ({e.code}): {e}\n")
        return 2
    if getattr(args, "shape", None) and not getattr(args, "plan_file", None) and not _plan_comment_present(args):
        sys.stderr.write("error: --shape names a shape of a --plan-file plan (or of the kernel's #plan "
                         "comment); give the plan\n")
        return 2
    for attr in getattr(args, "_infiles", []):
        val = getattr(args, attr, None)
        for v in ([] if val is None else val if isinstance(val, list) else [val]):
            if not (any(ch in v for ch in "*?[") and glob.glob(v)) and not os.path.exists(v):
                sys.stderr.write(f"error: no such file: {v}\n")
                return 2
    if (rc := _prepare_arch(args)) is not None:
        return rc
    if argv is None and args.func is not cmd_serve and _console_process():
        # collect as the serve does (it tunes after load_server, so not here); a program calling
        # main() keeps its own collector, since a freeze would keep its garbage cycles for good
        from .gc_tune import tune_gc
        tune_gc()
    from . import request_memo
    # one command is one request: what a memo hit holds to (a unit's text, another process's code
    # map) is checked once in it, not once per kernel; the serve and the preset tools run many
    # requests and open their own
    serves = args.func is cmd_serve or getattr(args.func, "__name__", "").startswith("cmd_presets")
    try:
        if args.cmd in ("ktime", "sass-trace", "trace", "crossval"):
            if (rc := _advanced_target_refusal(args)) is not None:
                return rc
        if getattr(args, "keep_warm_s", None) is not None and args.func is not cmd_serve:
            # A capture's --keep-warm-s rides with every batch it sends.
            from . import kbox_client, keep_warm
            kbox_client.set_keep_warm_s(args.keep_warm_s)
            keep_warm.announce("lineinfo-split", keep_warm.gpu_of(args), args.keep_warm_s)
        with contextlib.nullcontext() if serves else request_memo.scope():
            rc = args.func(args)
    except _ArchExit as e:
        sys.stderr.write(f"{e}\n")
        return 2
    except OSError as e:                # an unwritable output or unreadable input: exit 2, no traceback
        sys.stderr.write(f"error: {e}\n")
        return 2
    except SourceNotUtf8 as e:          # a source that is not UTF-8, refused by name (source_text.py)
        sys.stderr.write(f"refused ({e.code}): {e}\n")
        return 2
    if argv is None and getattr(args, "_exit_early", False) and _console_process():
        _exit_now(rc)                   # a console capture: no interpreter teardown
    return rc


def _console_process() -> bool:
    """Did the command line start this process as the CLI (its console script, or ``python -m
    lineinfo_split.cli``)? Read from ``sys.orig_argv``, which neither a program calling
    :func:`main` nor ``runpy`` rewrites."""
    args = list(getattr(sys, "orig_argv", None) or ())[1:]
    while args and args[0].startswith("-") and args[0] != "-m":
        args = args[2:] if args[0] in ("-X", "-W") else args[1:]   # interpreter options
    if args[:1] == ["-m"]:
        return args[1:2] == [__name__]
    return bool(args) and os.path.basename(args[0]) in ("lineinfo-split", "kernelscope")


def _exit_now(rc) -> None:
    """End the process with ``rc`` the way a normal exit does, less the interpreter's teardown (~1 s
    freeing the ~600 MB of objects a ktime capture leaves): non-daemon threads joined, atexit handlers
    run, streams flushed. Anything unexpected returns, and the normal exit follows."""
    import atexit
    import threading
    try:
        threading._shutdown()
        atexit._run_exitfuncs()
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException:               # noqa: BLE001 - the normal exit then
        return
    os._exit(rc if isinstance(rc, int) else 0 if rc is None else 1)


if __name__ == "__main__":
    # run the package's module, not this __main__ twin the verb modules would not see
    from lineinfo_split.cli import main as _main
    raise SystemExit(_main())
