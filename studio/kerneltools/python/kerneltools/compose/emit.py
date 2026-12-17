"""Write a linked composition: the composed cubin through ``cuda-edit compose`` (cudaparsers/EDITING.md section
6e), its manifest (``sass-compose/manifest@1``), which says where every program and function went, and the
programs' listing, the source the generated rows' line info names."""
from __future__ import annotations

import json
import os
import subprocess

from rsi_core import io as _io

from kerneltools.compose import sass as S
from kerneltools.compose.source import Refused

MANIFEST = "sass-compose/manifest@1"


def text(comp) -> bytes:
    """The composed ``.text``: the shell's kept rows, the programs, the walk entries and the copies, NOPs between
    them."""
    words = [comp.nop] * (comp.text_size // S.ROW)
    for start, end in comp.shell_keep:
        words[start // S.ROW:end // S.ROW] = comp.shell_words[start // S.ROW:end // S.ROW]
    for g in [*comp.programs.values(), *comp.walks.values()]:
        words[g.at // S.ROW:g.at // S.ROW + len(g.words)] = g.words
    for unit in comp.units.values():
        words[unit.at // S.ROW:unit.at // S.ROW + len(unit.words)] = unit.words
    return S.to_bytes(words)


def symbol(comp, unit, fn) -> str:
    """The composed symbol of one function of a unit: ``$<kernel>$<unit>.<function>``, the way a whole-program
    link names its local functions."""
    return f"${comp.spec.kernel}${unit.name}.{fn.name}"


def listing_path(cubin: str) -> str:
    """Where ``write`` puts the programs' listing (link.Composition.listing): beside the composed cubin."""
    return os.path.abspath(cubin) + ".programs.txt"


def walk_symbol(comp, unit, part: int) -> str:
    return f"${comp.spec.kernel}$walk.{unit.name}.{part}"


def pieces(comp, listing: str) -> list:
    """Where each range of the composed text came from: the shell's kept rows, the programs (each named like
    the placeholder it replaces, so the shell's call of it still reads right, and each row on its line of
    ``listing``, the programs' listing), the walk entries, and one piece per copied function. A walked unit's
    landings cut its functions into parts, each a piece that continues the one before, and each landing is a new
    piece on its walk's line of the listing."""
    out = [{"at": a, "len": b - a, "from": "shell", "offset": a} for a, b in comp.shell_keep]
    for kind, g in comp.programs.items():
        out.append({"at": g.at, "len": len(g.words) * S.ROW, "from": "new", "symbol": comp.holders[kind][0].symbol,
                    "frame": comp.frames[kind],      # what the program moves R1 down by, its EIATTR_FRAME_SIZE
                    "lines": {"file": listing, "rows": g.lines}})
    for (unit_name, part), g in comp.walks.items():
        unit = next(u for u in comp.units.values() if u.name == unit_name)
        out.append({"at": g.at, "len": len(g.words) * S.ROW, "from": "new", "symbol": walk_symbol(comp, unit, part),
                    "lines": {"file": listing, "rows": g.lines}})
    for unit in comp.units.values():
        src = unit.source
        for fn in src.functions:
            first, end = (fn.offset - unit.start) // S.ROW, (fn.offset + fn.size - unit.start) // S.ROW
            cuts = [first] + [i for i in unit.landings if first < i < end] + [end]
            for a, b in zip(cuts, cuts[1:]):
                part = {"at": unit.pc(a), "len": (b - a) * S.ROW,
                        "from": {"cubin": os.path.abspath(src.path), "kernel": src.kernel},
                        "offset": unit.start + a * S.ROW}
                name = symbol(comp, unit, fn)
                out.append(part | ({"symbol": name, "source_symbol": fn.symbol} if a == first else {"continues": name}))
        for j in range(len(unit.landings)):
            g = comp.walks[(unit.name, unit.part_of(j))]
            out.append({"at": unit.landing_at(j), "len": S.ROW, "from": "new",
                        "lines": {"file": listing, "rows": [g.lines[0]]}})
    return sorted(out, key=lambda p: p["at"])


def walk_manifest(comp, unit) -> dict:
    """What a walked unit holds: its walk predicate, the landings (composed offsets) and each part's entry."""
    return {"every": unit.walk[0], "predicate": comp.upw, "landings": [unit.landing_at(j) for j in
                                                                        range(len(unit.landings))],
            "parts": [{"entry": comp.walks[(unit.name, p)].at, "symbol": walk_symbol(comp, unit, p),
                       "first_landing": first} for p, first in enumerate(unit.parts)]}


def write(comp, out: str, cuda_edit: str, work: str, listing: str | None = None) -> dict:
    """Write ``out`` (the composed cubin), ``<out>.manifest.json`` and the programs' listing beside ``out``; the
    inputs ``cuda-edit compose`` reads go to ``work``. The line table names ``listing`` (default: the one beside
    ``out``), so a build that writes ``out`` somewhere first names the listing where it will be. Returns the
    manifest."""
    work, out = os.path.abspath(work), os.path.abspath(out)   # cuda-edit reads the spec's paths from its own dir
    listing = os.path.abspath(listing) if listing else listing_path(out)
    os.makedirs(work, exist_ok=True)

    def put(name, data):
        path = os.path.join(work, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    shell = comp.shell
    stack = shell.frame + max(comp.frames.values(), default=0)
    spec = {"schema": "cuda-edit/compose@1", "shell": os.path.abspath(comp.spec.shell), "kernel": comp.spec.kernel,
            "text": put("text.bin", text(comp)), "pieces": pieces(comp, listing),
            "stack": {"frame": shell.frame, "min": stack, "max": stack}}
    # nvcc's PTX of each cubin the composition reads, which replaces the copy ptxas embedded without .loc lines
    read = {os.path.abspath(comp.spec.shell)} | {os.path.abspath(u.source.path) for u in comp.units.values()}
    ptx = {c: p for c, p in comp.spec.ptx.items() if c in read}
    if ptx:
        spec["ptx"] = ptx
    if comp.const2:
        spec["constant2"] = put("constant2.bin", bytes(comp.const2))
    if comp.c3_symbols:
        spec["constant3"] = {"path": put("constant3.bin", bytes(comp.const3)),
                             "symbols": [{"name": n, "offset": o, "size": z} for n, o, z in comp.c3_symbols]}
    spec_path = os.path.join(work, "cuda-edit-compose.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=1)
    got = subprocess.run([cuda_edit, "compose", spec_path, out], capture_output=True, text=True, timeout=300)
    if got.returncode != 0:
        raise Refused(f"cuda-edit compose refuses {spec_path}: {(got.stderr or got.stdout).strip()}")
    # the listing replaces the one beside `out` only once cuda-edit has written the cubin its rows point into
    _io.atomic_write_text(listing_path(out), "\n".join(comp.listing) + "\n")
    report = next((json.loads(line.split(" ", 1)[1]) for line in got.stdout.splitlines()
                   if line.startswith("compose@1 ")), None)
    manifest = {
        "schema": MANIFEST,
        "spec": os.path.abspath(comp.spec.path),
        "cubin": os.path.abspath(out),
        "kernel": comp.spec.kernel,
        "arch": comp.arch,
        "stack": stack,
        "listing": listing,
        # each dispatch's search (link.plan_search): every entry's tests and taken branches, and their means
        "programs": {kind: {"at": g.at, "rows": len(g.words), "frame": comp.frames[kind],
                            "symbol": comp.holders[kind][0].symbol, "searches": comp.searches[kind]}
                     for kind, g in comp.programs.items()},
        "units": {u.name: {"cubin": os.path.abspath(u.source.path), "at": u.at, "size": u.span,
                           "from": u.start, "rewritten_rows": len(u.changed),
                           "symbols": [symbol(comp, u, fn) for fn in u.source.functions]}
                           | ({"walk": walk_manifest(comp, u)} if u.landings else {})
                  for u in comp.units.values()},
        # may_read_before_writing: what the contract let through (contract.py), for a run that poisons them
        "functions": {c.name: {"unit": c.unit.name, "function": c.tree.entry.symbol, "entry": c.entry_at,
                               "kinds": sorted(c.kinds), "return": sorted(c.convention),
                               "may_read_before_writing": sorted(c.unset_reads)}
                      for c in comp.copies.values()},
        "cuda_edit": report,
    }
    with open(out + ".manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest
