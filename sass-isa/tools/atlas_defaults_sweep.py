#!/usr/bin/env python3
"""Check every Atlas head's default-filled most common form on an arch.

The actual browser composition goes through Node, then its returned line goes
through the assembler and nvdisasm. Refused heads are listed with their reasons.
Exit 1 means a supplied default produced a broken line; refusals remain explicit.
Run once per arch from rsi_core.arches.ALL_ARCHS, in separate processes.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import subprocess
import time

import pinned_engine

# Match viewer/serve.py's engine selection before any assembler client loads.
_engine_note = pinned_engine.serve_env()
if _engine_note and 'NOT serving' in _engine_note:
    raise RuntimeError(_engine_note)

import isa_atlas as A
from isa_atlas_defaults import fill_defaults
import sass_assemble as SA
from rsi_core.arches import ALL_ARCHS
from rsi_core import nvdisasm, paths
from rsi_core.io import sha256_file


def sweep(arch, ops=None, heads_filter=None):
    root = Path(__file__).resolve().parents[1]
    inp = A.inputs_from_dir(str(root / 'schemas'), arch)
    index = A.build_index(inp)
    asm = SA.SassAssembler(str(root / 'schemas' / arch / 'schema.json'))
    counts = collections.Counter()
    rows = []
    started = time.monotonic()

    def verdict(value):
        if isinstance(value, SA.AssembleError):
            if isinstance(value, (SA.OracleUnavailableError, SA.LegalityUnavailableError,
                                  SA.LegalityIdentityError, SA.ControlWordUnvouchedError)):
                raise RuntimeError(f"Unmeasured: {type(value).__name__}: {value}")
            reason = '\n'.join([str(value)] + list(value.reasons)[:8])
            return {"ok": False, "error": f"{type(value).__name__}: {reason}", "class": type(value).__name__}
        return {"ok": True, **value}

    class NeedAssembly(Exception):
        pass

    def fill_batch(results, doc):
        # Replay the product helper with exact-text results from batches. A
        # miss suspends that item until the next round; this avoids forking
        # nvdisasm once for every candidate in a fleet-wide proof.
        known = {}
        pending = list(results)
        while pending:
            missing, again = set(), []
            def assemble(text):
                if text not in known:
                    raise NeedAssembly(text)
                return known[text]
            for result in pending:
                try:
                    fill_defaults(result, doc, assemble)
                except NeedAssembly as e:
                    missing.add(e.args[0])
                    again.append(result)
            texts = sorted(missing)
            if texts:
                known.update(zip(texts, map(verdict, asm.assemble_batch(texts))))
            pending = again

    for entry in index['ops']:
        op = entry['mnemonic']
        if ops and op not in ops:
            continue
        if heads_filter is not None and not any(head.split('.')[0] == op for head in heads_filter):
            continue
        doc = A.build_op(inp, op, with_rw=False)
        # Include declared heads too. They may be hypotheses, so the report
        # distinguishes a named refusal from a bad default silently supplied.
        heads = list(dict.fromkeys([c['head'] for c in doc['combos']] + [
            '.'.join([op] + [v for v in c['vals'] if v])
            for c in doc.get('declared', {}).get('combos', [])]))
        if not heads:
            heads = [op]
        if heads_filter is not None:
            heads = [head for head in heads if head in heads_filter]
        if not heads:
            continue
        print(f"{arch} {op}: checking {len(heads)} heads", flush=True)
        results = []
        views = {}
        for head in heads:
            r = A.resolve(inp, head, context='inline', doc=lambda _: doc, index=index, views=views)
            if not r['target']:
                rows.append({"head": head, "status": "refused", "error": r['differs']})
                counts['refused'] += 1
                continue
            results.append(r)
        fill_batch(results, doc)
        node = subprocess.run(['node', str(root / 'tools' / 'atlas_defaults_sweep.mjs')],
                              input=json.dumps({"doc": doc, "results": results}) + '\n',
                              text=True, capture_output=True, check=True)
        composed = [json.loads(raw) for raw in node.stdout.splitlines()]
        assert len(composed) == len(results)
        assert {row['head'] for row in composed} == {result['input'] for result in results}
        texts = [row['line'] for row in composed]
        judged = list(map(verdict, asm.assemble_batch(texts)))
        for row, checked in zip(composed, judged):
            if row['unfinished'] or row['error']:
                row['status'] = 'refused'
            elif checked['ok'] and not checked.get('ur_range') and checked['vk'] == row['form']:
                row['status'] = 'assembles'
                row['word_hex'] = f"{checked['ic']:032x}"
                row['canonical'] = checked['sass']
            else:
                row['status'] = 'broken'
                row['error'] = checked.get('error', f"Assembled as {checked.get('vk')}; Atlas shows {row['form']}.")
            counts[row['status']] += 1
            rows.append(row)
        print(f"{arch} {op}: {dict(counts)}", flush=True)
    return {"arch": arch, "schema_sha256": inp.schema_sha256,
            "assembler": {"path": str(paths.sass_bin()), "sha256": sha256_file(paths.sass_bin())},
            "nvdisasm": nvdisasm.identity()._asdict(), "counts": dict(counts),
            "seconds": round(time.monotonic() - started, 1), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', required=True, choices=ALL_ARCHS)
    parser.add_argument('--ops', help='Limit a diagnostic run to comma-separated mnemonics.')
    parser.add_argument('--heads-file', type=Path, help='Recheck only the heads listed one per line.')
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    selected = set(args.heads_file.read_text().splitlines()) if args.heads_file else None
    result = sweep(args.arch, set(args.ops.split(',')) if args.ops else None, selected)
    args.json.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
    return int(bool(result['counts'].get('broken')) or not result['counts'].get('assembles'))


if __name__ == '__main__':
    raise SystemExit(main())
