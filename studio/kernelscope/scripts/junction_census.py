#!/usr/bin/env python3
"""The inline SASS junction census: run it, summarise it, and keep its golden of shipped .text bytes.

    junction_census.py run DIR [PYTEST ARGS...]   build every corpus input, one receipt each, into DIR
    junction_census.py build DIR OUT.json         summarise DIR's receipts into a census file
    junction_census.py golden DIR (--write | --check) [GOLDEN]
    junction_census.py compare BASE_DIR DIR       list what changed from BASE_DIR's run, and what got worse

`run` is tests/test_inline_sass_marker_elision.py's corpus test, test_final_function_preserves_every_surviving_row,
under scripts/junction_census_plugin.py. It needs the scheduler bundle ($SASS_SCHED_DATA, default ~/stall_data)
and the CUDA toolkit, and resumes from DIR when stopped. A receipt holds the test's checks of every shipped function,
the sha256 of each function's .text bytes, the build's verdict and every junction model call.

Each receipt records the nvcc, bundle pins and schema it was built with (provenance below), and `build`
and `golden` read them from the receipts, so a summary never names a toolkit the census did not use.

`golden --check` compares DIR's per-function hashes with tests/data/inline_sass_text_golden.json and lists
every input whose bytes changed. A stage that must not change output proves it with a clean check. The
golden names the nvcc, bundle pins and schemas it was recorded with, because those change the bytes too.
A built input without per-function hashes has no byte evidence, so `--write` and `--check` refuse it.
No test reads the golden: the scheduler's own lanes change bytes on purpose, so it is a proof tool.

`compare` is the proof of a stage that changes bytes on purpose: it lists every input, function and junction
whose outcome changed between two runs and exits 1 when any got worse (a build lost, a verdict lost, more
stall cycles or rows in a function, more cycles at a junction, or more kept runs).
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

UNIT = Path(__file__).resolve().parents[1]
ROOT = UNIT.parents[1]
GOLDEN = UNIT / 'tests/data/inline_sass_text_golden.json'
TEST = 'tests/test_inline_sass_marker_elision.py'


class CensusError(Exception):
    """A census input this tool cannot summarise; main prints it as one line."""


@functools.lru_cache(maxsize=None)
def _nvcc_version() -> str | None:
    """The last line of `nvcc --version` for the nvcc the corpus builds with (lineinfo_split.nvtools)."""
    from lineinfo_split import nvtools
    try:
        out = subprocess.run([nvtools.tool_path('nvcc'), '--version'], capture_output=True, text=True,
                             timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[-1] if out else None


def provenance(arch: str) -> dict:
    """The nvcc, the bundle pins and arch's schema. The plugin stores it in every receipt. A missing nvcc
    or schema reads None."""
    schema = ROOT / 'sass-isa/schemas' / arch / 'schema.json'
    return {'nvcc_version': _nvcc_version(),
            'bundle_pins_sha256': hashlib.sha256(
                (ROOT / 'sass-isa/tools/stall/bundle_pins.json').read_bytes()).hexdigest(),
            'schema_sha256': {arch: hashlib.sha256(schema.read_bytes()).hexdigest() if schema.is_file() else None}}


def _run(out: Path, extra: list[str]) -> int:
    env = dict(os.environ, KSCOPE_JUNCTION_CENSUS=str(out.resolve()), PYTHONHASHSEED='0',
               PYTHONPATH=os.pathsep.join(filter(None, [str(UNIT / 'scripts'), os.environ.get('PYTHONPATH')])))
    argv = [sys.executable, '-m', 'pytest', TEST + '::test_final_function_preserves_every_surviving_row',
            '-q', '-p', 'junction_census_plugin', *extra]
    return subprocess.call(argv, cwd=UNIT, env=env)


def _receipts(directory: Path) -> list[dict]:
    rows = []
    for p in sorted(directory.glob('*.json')):
        try:
            rows.append(json.loads(p.read_text()))
        except (OSError, ValueError) as e:
            raise CensusError(f'{p}: unreadable receipt ({e}); rerun the census to rebuild it') from None
    trees = {json.dumps(r['tree'], sort_keys=True) for r in rows}
    if len(trees) > 1:
        raise CensusError(f'{directory}: receipts from {len(trees)} trees; census one tree at a time')
    if not rows:
        raise CensusError(f'{directory}: no receipts')
    return rows


def _summary(values) -> dict:
    values = sorted(values)
    if not values:
        return {'count': 0}
    return {'count': len(values), 'sum': round(sum(values), 3), 'p50': statistics.median(values),
            'p95': values[min(len(values) - 1, int(.95 * len(values)))], 'max': values[-1]}


def _provenance(rows) -> dict:
    """The receipts' one nvcc and bundle pin, and each arch's schema. Receipts from before the plugin
    recorded provenance have none, so it is read now and the stderr note says so."""
    recorded = [r['provenance'] for r in rows if r.get('provenance')]
    if not recorded:
        print('receipts record no provenance; reading the nvcc, pins and schemas installed now', file=sys.stderr)
        recorded = [provenance(a) for a in sorted({r['arch'] for r in rows})]
    elif len(recorded) != len(rows):
        raise CensusError(f'{len(rows) - len(recorded)} of {len(rows)} receipts record no provenance; '
                          'rerun the census')
    merged = {'schema_sha256': {}}
    for prov in recorded:
        for key in ('nvcc_version', 'bundle_pins_sha256'):
            if merged.setdefault(key, prov[key]) != prov[key]:
                raise CensusError(f'receipts disagree on {key}: {merged[key]!r} and {prov[key]!r}')
        for arch, sha in prov['schema_sha256'].items():
            if merged['schema_sha256'].setdefault(arch, sha) != sha:
                raise CensusError(f'receipts disagree on the {arch} schema: {merged["schema_sha256"][arch]} '
                                  f'and {sha}')
    return merged


def _keep_reason(warning: str) -> str | None:
    """The reason of a sweep warning that kept a dead row (patch.py), or None for any other warning."""
    _, sep, rest = warning.partition(': kept the dead row at row ')
    return rest.split(': ', 1)[-1] if sep else None


def build(directory: Path, out: Path) -> None:
    rows = _receipts(directory)
    census = {'schema': 'inline-sass-junction-census@2', 'tree': rows[0]['tree'],
              'command': 'studio/kernelscope/scripts/junction_census.py run DIR',
              **_provenance(rows),
              'units': {'cpu_ms': 'ms of CPU time of the thread that called the model', 'stall': 'cycles'}, 'arches': {}, 'folds': [],
              'inputs': []}
    for arch in sorted({r['arch'] for r in rows}):
        cell = [r for r in rows if r['arch'] == arch]
        fns = [f for r in cell for f in r['functions']]
        folds = [dict(op, arch=arch, source=r['source'], function=f['name'])
                 for r in cell for f in r['functions'] for op in f['folds']]
        census['folds'] += folds
        calls = [c for r in cell for c in r['model_calls']]
        per_patch = [sum(c['cpu_ms'] for c in r['model_calls']) for r in cell if r['model_calls']]
        census['arches'][arch] = {
            'inputs': len(cell), 'built': sum(r['ok'] for r in cell),
            'refusals': dict(Counter(r['code'] for r in cell if not r['ok'])),
            'verdicts': dict(Counter((r.get('verdict') or {}).get('state') for r in cell if r['ok'])),
            'unverified_why': dict(Counter((r.get('verdict') or {}).get('unverified_why') for r in cell
                                           if r['ok'] and (r.get('verdict') or {}).get('unverified_why'))),
            'edited_functions': len(fns), 'rows_removed': sum(f['removed'] for f in fns),
            'folds': len(folds), 'model_stall_sum': sum(o.get('model_stall', 0) for o in folds),
            'old_stall_sum': sum(o['old_stall_sum'] for o in folds),
            'model_carriers': sum(o.get('carriers', 0) for o in folds),
            # Stage 3 on: the stall each junction ships, settled by apply-project
            'junctions': sum(len(f.get('junctions') or ()) for f in fns),
            'junction_shipped_sum': sum(j['shipped'] for f in fns for j in f.get('junctions') or ()),
            'junction_reverted': sum(bool(j.get('reverted')) for f in fns for j in f.get('junctions') or ()),
            'junction_unresolved': sum(j.get('need') is None for f in fns for j in f.get('junctions') or ()),
            'keeps': dict(Counter(k for f in fns for k in map(_keep_reason, f['keeps']) if k)),
            'model_outcomes': dict(Counter(c.get('outcome', 'ok') for c in calls)),
            'stall_total': sum(f['stall_total'] for f in fns),
            'model_calls': len(calls), 'rounds': dict(Counter(c['rounds'] for c in calls)),
            'model_cpu_ms_per_patch': _summary(per_patch),
            'walks_cpu_ms_per_patch': _summary([sum(c['cpu_ms'] for c in r['model_calls']
                                                    if c.get('kind') == 'walks')
                                                for r in cell if r['model_calls']]),
            'model_cpu_ms_first_in_process': _summary([c['cpu_ms'] for c in calls if c['first_in_process']]),
            'model_cpu_ms_later': _summary([c['cpu_ms'] for c in calls if not c['first_in_process']]),
            'phase_cpu_ms': {p: round(sum(c['phases'].get(p, {}).get('cpu_ms', 0) for c in calls), 3)
                             for p in sorted({p for c in calls for p in c['phases']})}}
    census['inputs'] = [{k: v for k, v in r.items() if k not in ('tree',)} for r in rows]
    out.write_text(json.dumps(census, indent=1, sort_keys=True) + '\n')
    for arch, cell in census['arches'].items():
        print(arch, json.dumps({k: cell[k] for k in ('inputs', 'built', 'verdicts', 'folds', 'model_stall_sum',
                                                     'model_carriers', 'junction_shipped_sum', 'stall_total',
                                                     'model_cpu_ms_per_patch')}))


def _golden_of(rows) -> dict:
    bare = sorted(f"{r['arch']} {r['source']}" for r in rows if r['ok'] and not r.get('text_sha256'))
    if bare:
        raise CensusError(f'{len(bare)} built inputs have no per-function .text hashes, so they carry no byte '
                          f'evidence (first: {bare[0]}); rerun them with the current corpus test')
    return {'schema': 'inline-sass-text-golden@1', 'tree': rows[0]['tree'],
            **_provenance(rows),
            'inputs': {f"{r['arch']} {r['source']}": {'ok': r['ok'], 'code': r['code'],
                                                       'functions': r.get('text_sha256', {})}
                       for r in sorted(rows, key=lambda r: (r['arch'], r['source']))}}


def golden(directory: Path, write: bool, path: Path) -> int:
    now = _golden_of(_receipts(directory))
    if write:
        path.write_text(json.dumps(now, indent=1, sort_keys=True) + '\n')
        print(f'wrote {path}: {len(now["inputs"])} inputs')
        return 0
    if not path.is_file():
        raise CensusError(f'no golden at {path}; write one with --write or name it as GOLDEN')
    was = json.loads(path.read_text())
    status = 0
    for key in ('nvcc_version', 'bundle_pins_sha256', 'schema_sha256'):
        if was[key] != now[key]:
            print(f'input changed: {key} was {was[key]!r}, is {now[key]!r}')
            status = 1
    for key in sorted(set(was['inputs']) | set(now['inputs'])):
        a, b = was['inputs'].get(key), now['inputs'].get(key)
        if a is None or b is None:
            print(f'{key}: {"new" if a is None else "missing"}')
            status = 1
        elif a['ok'] and not a['functions']:
            print(f'{key}: the golden holds no .text hashes for this built input')
            status = 1
        elif a != b:
            changed = sorted(n for n in set(a['functions']) | set(b['functions'])
                             if a['functions'].get(n) != b['functions'].get(n))
            print(f'{key}: ok {a["ok"]} -> {b["ok"]}, code {a["code"]} -> {b["code"]}, changed {changed}')
            status = 1
    print('golden matches' if status == 0 else 'golden differs')
    return status


def _shipped_by_junction(fn: dict) -> dict:
    """{predecessor origin: the stall a junction ships, plus each carrier NOP's issue cycle}: a fold
    receipt from before Stage 3 holds the model's stall and its carriers, one from after it the stall
    apply-project settled (the 'junctions' facts). A person's predecessor ('new') is left out, as its
    origin names no row."""
    out = {}
    for j in fn.get('junctions') or ():
        if j.get('origin') not in (None, 'new'):
            out[j['origin']] = int(j['shipped'])
    for op in fn.get('folds') or ():
        origin = op.get('predecessor_origin')
        if 'model_stall' in op and origin not in (None, 'new'):
            out[origin] = int(op['model_stall']) + int(op.get('carriers') or 0)
    return out


def compare(base_dir: Path, new_dir: Path) -> int:
    """List every input, function and junction whose outcome changed between two census runs, and say
    which changes are worse: a build that no longer succeeds or no longer reads verified, a function with
    more stall cycles or rows, or a junction that ships more cycles. Exit 1 when any change is worse."""
    base = {(r['arch'], r['source']): r for r in _receipts(base_dir)}
    new = {(r['arch'], r['source']): r for r in _receipts(new_dir)}
    worse = 0
    totals = Counter()

    def say(bad: bool, text: str) -> None:
        nonlocal worse
        worse += bad
        print(('WORSE ' if bad else 'changed ') + text)

    for key in sorted(set(base) | set(new)):
        a, b = base.get(key), new.get(key)
        name = ' '.join(key)
        if a is None or b is None:
            say(b is None, f'{name}: {"missing" if b is None else "new"} input')
            continue
        if a['ok'] != b['ok'] or a['code'] != b['code']:
            say(a['ok'] and not b['ok'], f'{name}: ok {a["ok"]} -> {b["ok"]}, code {a["code"]} -> {b["code"]}')
        va, vb = ((r.get('verdict') or {}).get('state') for r in (a, b))
        if va != vb:
            say(va == 'verified', f'{name}: verdict {va} -> {vb}')
        fa = {f['name']: f for f in a['functions']}
        fb = {f['name']: f for f in b['functions']}
        for fn in sorted(set(fa) & set(fb)):
            x, y = fa[fn], fb[fn]
            totals['functions'] += 1
            totals['stall_before'] += x['stall_total']
            totals['stall_after'] += y['stall_total']
            totals['rows_before'] += x['rows']
            totals['rows_after'] += y['rows']
            if (x['stall_total'], x['rows']) != (y['stall_total'], y['rows']):
                say(y['stall_total'] > x['stall_total'] or y['rows'] > x['rows'],
                    f'{name} {fn}: stall total {x["stall_total"]} -> {y["stall_total"]}, '
                    f'rows {x["rows"]} -> {y["rows"]}')
            ja, jb = _shipped_by_junction(x), _shipped_by_junction(y)
            for origin in sorted(set(ja) | set(jb)):
                totals['junctions'] += 1
                if ja.get(origin) != jb.get(origin):
                    say(origin in ja and origin in jb and jb[origin] > ja[origin],
                        f'{name} {fn} junction after {origin}: {ja.get(origin)} -> {jb.get(origin)} cycles')
            ka = Counter(k for k in map(_keep_reason, x['keeps']) if k)
            kb = Counter(k for k in map(_keep_reason, y['keeps']) if k)
            if ka != kb:
                say(sum(kb.values()) > sum(ka.values()), f'{name} {fn}: keeps {dict(ka)} -> {dict(kb)}')
    print('totals', json.dumps(dict(totals), sort_keys=True))
    print(f'{worse} worse' if worse else 'never worse')
    return int(bool(worse))


def main(argv: list[str]) -> int:
    try:
        return _main(argv)
    except CensusError as e:
        print(f'junction_census: {e}', file=sys.stderr)
        return 2


def _main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == 'run':
        return _run(Path(argv[1]), argv[2:])
    if len(argv) == 3 and argv[0] == 'build':
        build(Path(argv[1]), Path(argv[2]))
        return 0
    if len(argv) in (3, 4) and argv[0] == 'golden' and argv[2] in ('--write', '--check'):
        return golden(Path(argv[1]), argv[2] == '--write', Path(argv[3]) if len(argv) == 4 else GOLDEN)
    if len(argv) == 3 and argv[0] == 'compare':
        return compare(Path(argv[1]), Path(argv[2]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
