#!/usr/bin/env python3
"""One-shot "did I break anything?" aggregator: viewer/*.json validity and tool imports plus a
native assembler smoke, in seconds (no silicon suite or full scans). Exit 0 all green, else the
first failure."""
from __future__ import annotations
import json, os, subprocess, sys


SOLVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The venv has elftools; system python3 does not.
STUDIO_PY = os.path.join(os.path.dirname(SOLVER), 'studio', '.venv', 'bin', 'python3')
VENV_PY = f'{SOLVER}/venv/bin/python3'
PY = next((p for p in (VENV_PY, STUDIO_PY) if os.path.exists(p)), sys.executable)


def _load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _check(label, fn):
    try:
        fn()
    except Exception as e:
        print(f'  FAIL  {label}: {e}')
        return False
    print(f'  OK    {label}')
    return True


def main():
    # Unknown until checked: an empty directory must not pass (the viewer JSON is tracked).
    all_ok = True
    n_json = 0
    for f in sorted(os.listdir(f'{SOLVER}/viewer')):
        if not f.endswith('.json'): continue
        path = f'{SOLVER}/viewer/{f}'
        n_json += 1
        all_ok &= _check(f'json: {f}', lambda p=path: _load_json(p))
    if n_json == 0:
        print(f'  FAIL  json: no *.json under {SOLVER}/viewer — these are '
              f'repo-tracked; a checkout without them is broken, and a sanity '
              f'run that checked zero files is not a green one')
        all_ok = False

    # Tool imports.
    for tool in ['schema_decode.py', 'roundtrip.py', 'sass_assemble.py',
                 'synthlib.py']:
        path = f'{SOLVER}/tools/{tool}'
        r = subprocess.run(
            [PY, '-c', 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())', path],
            capture_output=True, text=True)
        if r.returncode == 0:
            print(f'  OK    tool syntax: {tool}')
        else:
            print(f'  FAIL  tool syntax: {tool}: {r.stderr}')
            all_ok = False

    # The native assembler must load and round-trip a known line.
    smoke = (
        'import sys; sys.path.insert(0, %r); '
        'import sass_assemble as SA; '
        'asm = SA.load(%r); '
        'r = asm.assemble("FFMA R0, R1, R2, R3"); '
        'assert r["sass"].startswith("FFMA R0, R1, R2, R3"), r["sass"]; '
        'print("ok")' % (f'{SOLVER}/tools', f'{SOLVER}/schema.json'))
    r = subprocess.run([PY, '-c', smoke], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip().endswith('ok'):
        print('  OK    native assembler (sass_assemble) round-trips')
    else:
        print(f'  FAIL  native assembler: {r.stderr or r.stdout}')
        all_ok = False

    # Which commit was validated.
    def sha(repo):
        r = subprocess.run(['git', '-C', repo, 'rev-parse', '--short', 'HEAD'],
                           capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else '?'
    print(f'\nsass-isa @ {sha(SOLVER)}')
    if all_ok:
        print('ALL CLEAN')
        return 0
    print('SOMETHING BROKE')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
