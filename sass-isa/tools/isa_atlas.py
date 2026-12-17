#!/usr/bin/env python3
"""ISA atlas: one human-shaped document per SASS mnemonic.

The schema is organised for the decoder; this answers a reader's questions
(what does IMAD do, which modifiers go together, which PTX produces each form,
which registers it reads and writes, which SMs have it) in one document per
mnemonic (`sass-isa/atlas-op@1`) plus a fleet index (`sass-isa/atlas-index@1`).
`viewer/server/atlas.py` serves it at `/api/atlas` and `viewer/atlas.js` draws it.

Authority: axes (aligned modifier columns) are presentation only. A seen
combination is a head nvdisasm printed for a corpus row; a declared one is a
product of one variant's modifier carriers (`modcombo.carriers`), a schema
hypothesis labelled as such. Operand roles come from `sass_rw.classify`. PTX
links keep `oracle` lowerings and noisy `corpus` co-attribution apart. The
glossary (`isa_atlas_glossary.json`) shapes labels and grouping only.

CLI:
    isa_atlas.py --arch sm_103a --op IMAD            human summary
    isa_atlas.py --arch sm_103a --op IMAD --json     the atlas-op@1 document
    isa_atlas.py --arch sm_103a --index --json       the fleet index
    isa_atlas.py --arch sm_103a --resolve 'IMAD.U32.WIDE R2, R3, 0x10, R4' [--context inline]
                 [--ic HEX] [--json]                 the closest atlas target (atlas-resolve@1)
"""
from __future__ import annotations

import argparse
import functools
import json
import sys

# The declared surface other units and the viewer read from this module
# (docs/PUBLIC_API.md); each name is defined in the module it is imported from.
from isa_atlas_doc import (  # noqa: F401
    FORMAT_INDEX, FORMAT_OP, Inputs, default_schemas_dir, build_index, build_op,
    inputs_from_dir, load_inputs)
from isa_atlas_forms import ResolveError, classify_row, ptx_bridge, rw_input  # noqa: F401
from isa_atlas_resolve import (  # noqa: F401
    RESOLVE_CONTEXTS, RESOLVE_LINES_MAX, compact_verdict, resolve, resolve_input, resolve_lines)


def _print_op(doc: dict) -> None:
    print(f"{doc['mnemonic']} — {doc['title']}   [{doc['arch']}, {doc['category']}]")
    if doc.get("formula"):
        print(f"  {doc['formula']}")
    t = doc.get("timing") or {}
    if t:
        def v(k: str, unit: str = "") -> str:
            f = t.get(k) or {}
            if f.get("value") is None:
                return "not measured"
            tag = "" if f.get("status") in ("CONFIRMED", "measured") else f" ({f.get('status')})"
            return f"{f['value']}{unit}{tag}"
        pl = t.get("pipe_label") or {}
        # the chip's rule: the catalog label unless the law's measured unit overrides it
        print(f"  pipe {v('pipe_label' if pl.get('value') and not pl.get('law_overrides') else 'pipe')}  "
              f"cadence {v('cadence', ' cy/op/SMSP')}  peak {v('peak', ' inst/SM/cy')}  RAW "
              f"{v('raw_same', ' cy')}, across domains {v('raw_cross', ' cy')}")
    elif doc.get("pipe"):
        p = doc["pipe"]
        print(f"  pipe {p.get('pipe_label') or p.get('pipe')}  peak {p.get('peak_inst_per_sm_cy')} inst/SM/cy"
              f"  latency not measured (no timing law in this tree)")
    print(f"  corpus rows {doc['rows']:,}   forms {len(doc['forms'])}   "
          f"seen combinations {len(doc['combos'])}   declared {doc['declared']['count']:,}")
    print("  SMs: " + "  ".join(
        f"{a['arch']}{'' if a.get('present') else '(absent)'}" for a in doc["archs"]))
    print("  axes:")
    for ax in doc["axes"]:
        vals = ", ".join((e["tok"] or "∅") + ("" if e["seen"] else "°")
                         for e in ax["values"])
        print(f"    {ax['id']:4s} {'/'.join(ax['classes']) or '-':18s} {vals}")
    print("  top combinations:")
    for cb in doc["combos"][:12]:
        ptx = ", ".join(o["ptx"] for o in cb["ptx"]["oracle"][:2]) or \
            ", ".join(c["ptx"] for c in cb["ptx"]["corpus"][:2])
        print(f"    {cb['head']:44s} {cb['rows']:>10,}   {ptx}")
    print("  forms:")
    for f in doc["forms"]:
        ops = "  ".join(f"{o['label']}:{o['kind']}"
                        + (f"×{max((r['w'] or r['r']) for r in o['regs'])}"
                           if o["regs"] and max((r['w'] or r['r']) for r in o['regs']) > 1 else "")
                        for o in f["operands"] if not o["never"])
        print(f"    {f['opcode_hex'] or '?':7s} {f['rows']:>9,}  {ops}   "
              f"[rw {((f.get('rw') or {}).get('tier') or '-')}]")


def _print_resolve(r: dict) -> None:
    print(r["input"] + f"   [{r['context']}, {r['arch']}]")
    t = r.get("target")
    if t is None:
        print(f"  -> none   {r['differs'][0]['text'] if r['differs'] else ''}")
        print(f"  route: {r['route']}")
    else:
        seen = (f"seen · {t['rows']:,} rows" if t["seen"] else
                "hypothesis" if t["combo"] else "no combination")
        print(f"  -> {t['head']}   {r['confidence']} ({r['score']})   form {t['form']}"
              f"{' · ' + t['opcode_hex'] if t.get('opcode_hex') else ''} (by the {t['form_from']})"
              f"   {seen}")
        for d in r["differs"]:
            print(f"     {d['text']}")
        if r.get("canonical"):
            print(f"  canonical: {r['canonical']}")
        print(f"  route: {r['route']}")
        if r["alternatives"]:
            print("  also: " + ", ".join(f"{x['head']} [{x['form']}]" for x in r["alternatives"]))
    for x in r["info"]:
        print(f"  read: {x['text']}")


def _resolve_cli(inp: Inputs, a) -> int:
    """Exit 0 when every line got an answer, 2 when an input was refused."""
    texts = a.resolve
    if texts == ["-"]:
        texts = [ln.rstrip("\r\n") for ln in sys.stdin if ln.strip()]
    if a.ic and len(texts) != 1:
        print("--ic goes with one line", file=sys.stderr)
        return 2
    doc = functools.cache(functools.partial(build_op, inp))
    index = build_index(inp)
    views: dict = {}
    rc = 0
    for t in texts:
        try:
            r = resolve(inp, t, context=a.context, ic=a.ic, doc=doc, index=index, views=views)
        except ResolveError as e:
            rc = 2
            if a.json:
                print(json.dumps({"ok": False, "stage": "resolve", "code": e.code,
                                  "error": str(e), "input": t}))
            else:
                print(f"{t}: refused ({e.code}): {e}", file=sys.stderr)
            continue
        if a.json:
            print(json.dumps(r))
        else:
            _print_resolve(r)
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", required=True)
    ap.add_argument("--op", help="mnemonic, e.g. IMAD")
    ap.add_argument("--index", action="store_true", help="the fleet index")
    ap.add_argument("--resolve", nargs="+", metavar="TEXT",
                    help="SASS line(s) as written -> the closest atlas target "
                         "(sass-isa/atlas-resolve@1; '-' reads lines from stdin)")
    ap.add_argument("--context", choices=RESOLVE_CONTEXTS, default="listing",
                    help="with --resolve: a listing row or an inline-SASS body line")
    ap.add_argument("--ic", help="with --resolve: the row's 128-bit word in hex; its bytes decide the form")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--schemas-dir", default=default_schemas_dir())
    ap.add_argument("--no-rw", action="store_true")
    a = ap.parse_args(argv)
    if a.resolve and (a.op or a.index):
        ap.error("--resolve goes alone (not with --op or --index)")
    inp = inputs_from_dir(a.schemas_dir, a.arch)
    if a.resolve:
        return _resolve_cli(inp, a)
    if a.index:
        doc = build_index(inp)
    elif not a.op:
        ap.error("--op or --index")
    else:
        doc = build_op(inp, a.op.upper(), with_rw=not a.no_rw)
        if doc is None:
            print(f"{a.op}: not in the {a.arch} schema", file=sys.stderr)
            return 2
    if a.json:
        json.dump(doc, sys.stdout, indent=1)
        print()
    elif a.index:
        for o in doc["ops"]:
            print(f"{o['mnemonic']:14s} {o['category']:32s} forms {o['forms']:3d}"
                  f"  combos {o['combos']:4d}  rows {o['rows']:>10,}  {o['title']}")
    else:
        _print_op(doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
