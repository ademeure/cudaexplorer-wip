"""The SASS composer's command line.

``python -m kerneltools.compose build SPEC OUT.cubin``: link a ``sass-compose/spec@1`` composition, write it
through ``cuda-edit compose`` and check it. Prints one ``sass-compose@1 {json}`` line, or the named refusal and exit
status 2.

``python -m kerneltools.compose check CUBIN[:FUNCTION] ...``: whether each function (``mkc_body`` by default) of
a template cubin keeps the function contract, as a composition would check it. Prints one line per function, and
exits 2 if any refuses."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

from pathlib import Path
from rsi_core import io as _io

from kerneltools.compose import emit, link, spec, verify
from kerneltools.compose.source import Refused, Source


def _row_rw(arch):
    from kerneltools.compose import live
    return live.reader(arch)


def build(args) -> int:
    from rsi_core import paths
    t0 = time.monotonic()
    final_out = os.path.abspath(args.out)
    parent = os.path.dirname(final_out) or "."
    base = os.path.basename(final_out)
    stage_dir = None
    try:
        s = spec.load(args.spec)
        comp = link.link(s, _row_rw(s.arch), settled=False)
        decoded = verify.written_texts(comp)        # the decoder's last work, before the scheduler's engine loads
        link.settle(comp)
        os.makedirs(parent, exist_ok=True)
        stage_dir = tempfile.mkdtemp(prefix=f".{base}.compose.", dir=parent)
        staged_out = os.path.join(stage_dir, base)
        listing = emit.listing_path(final_out)    # the line table names the listing where it is published
        manifest = emit.write(comp, staged_out, paths.cuda_edit(), args.work or final_out + ".work", listing)
        checks = verify.check(comp, staged_out, decoded, listing)
        manifest["cubin"] = final_out
        _io.atomic_write_text(listing, Path(emit.listing_path(staged_out)).read_text())
        _io.atomic_write_text(final_out + ".manifest.json", json.dumps(manifest, indent=1))
        _io.atomic_write_bytes(final_out, Path(staged_out).read_bytes())
    except Refused as e:
        print(f"sass-compose: refused: {e}", file=sys.stderr)
        return 2
    finally:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
    report = {"cubin": os.path.abspath(args.out), "manifest": os.path.abspath(args.out + ".manifest.json"),
              "functions": len(manifest["functions"]), "programs": len(manifest["programs"]),
              "functions_that_may_read_before_writing": sum(bool(f["may_read_before_writing"])
                                                            for f in manifest["functions"].values()),
              "text_bytes": comp.text_size, "checks": checks, "seconds": round(time.monotonic() - t0, 1)}
    walked = {u.name: len(u.landings) for u in comp.units.values() if u.landings}
    if walked:      # SASS_COMPOSE.md section 11
        report["walks"] = {"predicate": comp.upw, "landings": walked}
    print("sass-compose@1 " + json.dumps(report, sort_keys=True))
    return 0


def check(args) -> int:
    rw, refused = _row_rw(args.arch), 0
    for item in args.functions:
        path, _, fn = item.partition(":")
        fn = fn or "mkc_body"
        try:
            src = Source(path, args.arch)
            tree = src.tree(fn)
            copy = link.Copy(fn, tree, tuple(args.allow), link.Unit("unit", src, *src.unit))
            link.inspect(copy, {"caller": args.cap}, rw)
            unset = ",".join(sorted(copy.unset_reads)) or "none"
            print(f"ok {item}: {sum(f.size for f in tree.members)} bytes in {len(tree.members)} function(s), return "
                  f"{','.join(sorted(copy.convention)) or 'none'}, {len(copy.bakes)} baked return(s), "
                  f"frame {tree.source.frame}, may read before writing: {unset}")
        except Refused as e:
            refused += 1
            print(f"refused {item}: {e}")
    return 2 if refused else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kerneltools.compose", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    b = sub.add_parser("build", help="link, write and check one composition")
    b.add_argument("spec", help="the sass-compose/spec@1 JSON")
    b.add_argument("out", help="the composed cubin to write (with OUT.manifest.json beside it)")
    b.add_argument("--work", help="where cuda-edit compose's inputs go (default: OUT.work/)")
    c = sub.add_parser("check", help="check template functions against the function contract")
    c.add_argument("functions", nargs="+", metavar="CUBIN[:FUNCTION]")
    c.add_argument("--arch", default="sm_100a")
    c.add_argument("--cap", type=int, default=160, help="the registers the function's caller runs at")
    c.add_argument("--allow", action="append", default=[], help="a contract exception (see contract.py)")
    args = ap.parse_args(argv)
    return build(args) if args.verb == "build" else check(args)


if __name__ == "__main__":
    sys.exit(main())
