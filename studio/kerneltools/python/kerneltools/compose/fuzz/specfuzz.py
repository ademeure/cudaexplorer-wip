"""Mutants of a case's spec and cubins, which the composer must refuse by name (studio/kerneltools/docs/COMPOSE_FUZZ.md).

The composer reads a spec and its cubins before any register reading, so these stages need no scheduler bundle:
the spec's loading (spec.load), each cubin's (source.Source) and each function's tree (Source.tree). A mutant
changes one thing of a case that composed or refused: a value of the spec turned into another type or an
out-of-range number, a key dropped or added, a cubin path aimed at a missing file, a directory, an empty file, a
truncated or corrupted copy, a host ELF or a cubin with several kernels, or a symbol that names nothing, the
kernel or a helper. Each stage must pass or raise ``Refused``; any other exception is a finding.

    python -m kerneltools.compose.fuzz.specfuzz OUT CASE_DIR... [--per N] [--seed S]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import traceback

JUNK = [None, True, -1, 0, 2**32, 2**64, 1.5, "", "x", "0x10", "1e3", " 7", "٣", [], {}, [1, 2], {"a": 1}]


def _paths(x, at=()):
    """Every (path, value) in a JSON tree, the root left out."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield at + (k,), v
            yield from _paths(v, at + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield at + (i,), v
            yield from _paths(v, at + (i,))


def _get(x, path):
    for k in path:
        x = x[k]
    return x


def _set(x, path, value):
    for k in path[:-1]:
        x = x[k]
    if value is _DROP:
        del x[path[-1]]
    else:
        x[path[-1]] = value


_DROP = object()


def spec_mutants(spec: dict, r: random.Random, n: int) -> list:
    """``n`` mutants of ``spec``: (what changed, the mutant)."""
    paths = list(_paths(spec))
    out = []
    while len(out) < n:
        path, old = r.choice(paths)
        x = copy.deepcopy(spec)
        how = r.random()
        if how < 0.6:
            new = r.choice(JUNK)
            _set(x, path, new)
            what = f"{'/'.join(map(str, path))} = {new!r}"
        elif how < 0.8 and isinstance(path[-1], str):
            _set(x, path, _DROP)
            what = f"drop {'/'.join(map(str, path))}"
        elif isinstance(old, dict):     # the copy's own dict: ``old`` is the case's, which every mutant reads
            key = r.choice(["per_warpp", "others", "allow", "steps", "cap", "symbol", "0x7", "-1"])
            _get(x, path)[key] = r.choice(JUNK)
            what = f"{'/'.join(map(str, path))} gains {key!r}"
        elif isinstance(old, list) and old:
            _set(x, path, old + [r.choice(old)])
            what = f"{'/'.join(map(str, path))} repeats an item"
        else:
            continue
        out.append((what, x))
    return out


def file_mutants(cubin: str, other: str, out: str, r: random.Random) -> list:
    """Bad cubins in ``out``, made from ``cubin``, each as (what it is, its path); ``other`` is a good cubin of other
    kernels."""
    data = open(cubin, "rb").read()
    made = []

    def write(name, blob):
        p = os.path.join(out, name)
        with open(p, "wb") as f:
            f.write(blob)
        made.append((name, p))
    made.append(("missing", os.path.join(out, "no-such.cubin")))
    os.makedirs(os.path.join(out, "a-directory.cubin"), exist_ok=True)
    made.append(("a directory", os.path.join(out, "a-directory.cubin")))
    write("empty.cubin", b"")
    for k in (4, 64, len(data) // 2, len(data) - 1):
        write(f"truncated-{k}.cubin", data[:k])
    for k in range(4):
        at = r.randrange(0, min(len(data), 0x40)) if k < 2 else r.randrange(len(data))
        flipped = bytearray(data)
        flipped[at] ^= 1 << r.randrange(8)
        write(f"flipped-{at:x}.cubin", bytes(flipped))
    made.append(("a host ELF", sys.executable if os.path.isfile(sys.executable) else "/bin/true"))
    made.append(("a cubin of other kernels", other))
    return made


def stages(spec_path: str) -> None:
    """The composer's stages that read no scheduler bundle, on the spec at ``spec_path``."""
    from kerneltools.compose import spec as SP
    from kerneltools.compose.source import Source
    s = SP.load(spec_path)
    Source(s.shell, s.arch)
    for f in s.functions.values():
        Source(f["cubin"], s.arch).tree(f["symbol"])


def one(spec: dict, d: str, what: str) -> dict:
    from kerneltools.compose.source import Refused
    path = os.path.join(d, "spec.json")
    with open(path, "w") as f:
        json.dump(spec, f)
    try:
        stages(path)
        return {"what": what, "outcome": "passed"}
    except Refused as e:
        return {"what": what, "outcome": "refused", "msg": str(e)[:300]}
    except Exception as e:   # noqa: BLE001 - anything but a named refusal is a finding
        where = traceback.extract_tb(e.__traceback__)[-1]
        return {"what": what, "outcome": "crash", "sig": f"{type(e).__name__} at {os.path.basename(where.filename)}:"
                f"{where.lineno}:{where.name}", "msg": f"{type(e).__name__}: {e}"[:300]}


def mutants(spec: dict, d: str, r: random.Random, per: int, cubin: str, other: str) -> list:
    """Every mutant of ``spec`` (``per`` of its values, then bad cubins made from ``cubin`` and bad symbols), its
    stages run with the mutant written to ``d``; one row each."""
    rows = [one(x, d, what) for what, x in spec_mutants(spec, r, per)]
    fns = sorted(spec["functions"])
    for what, p in file_mutants(cubin, other, d, r):
        x = copy.deepcopy(spec)
        who = r.choice(["shell"] + fns)
        (x["shell"] if who == "shell" else x["functions"][who])["cubin"] = p
        rows.append(one(x, d, f"{who}'s cubin is {what}"))
    names = ["", "nothing_here", spec["shell"]["kernel"], *sorted(p["placeholder"] for p in spec["programs"].values()),
             *sorted({f["symbol"] for f in spec["functions"].values() if f.get("symbol")})]
    for name in names:
        x = copy.deepcopy(spec)
        x["functions"][r.choice(fns)]["symbol"] = name
        rows.append(one(x, d, f"a symbol {name!r}"))
    return rows


def run(out: str, case_dir: str, per: int, seed: int) -> list:
    """Every mutant of one fuzz case, its stages run in a copy of the case under ``out``."""
    r = random.Random(f"{seed}/{os.path.basename(case_dir.rstrip('/'))}")
    d = os.path.abspath(os.path.join(out, os.path.basename(case_dir.rstrip("/"))))
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(case_dir, d, ignore=shutil.ignore_patterns("*.cu", "*.work", "*.log", "composed*"))
    spec = json.load(open(os.path.join(d, "spec.json")))
    return mutants(spec, d, r, per, os.path.join(d, "u0.cubin"), os.path.join(d, "ref_main.cubin"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kerneltools.compose.fuzz.specfuzz", description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--per", type=int, default=20, help="spec mutants per case")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "specfuzz.jsonl"), "a") as f:
        for case_dir in args.cases:
            for row in run(args.out, case_dir, args.per, args.seed):
                f.write(json.dumps({"case": case_dir, **row}) + "\n")
                if row["outcome"] == "crash":
                    print(f"{case_dir}: {row['what']}: {row['sig']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
