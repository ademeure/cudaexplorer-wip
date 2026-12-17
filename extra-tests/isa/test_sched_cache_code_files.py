"""A pool sidecar (sched_cache) and a fast-load entry record the code that made them
(artifact_io.code_identity), so a change to any module their build ran misses, while the same bytes
read through another path still hit.

Each reader is a new process that loads one module from a mirror of sass-isa: a tree of links to
the real files in which that one module is a copy, unchanged for the control and changed by one
comment line otherwise. The modules come from the code map the build itself recorded, never from a
list here, so a helper the classifier starts to call is covered without this test naming it.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

#: tools/stall, spelled so the static test graph sees it: a module added there reruns this.
_STALL = Path(__file__).resolve().parents[2] / "sass-isa" / "tools" / "stall"
_ISA = _STALL.parents[1]
_RSI = Path(os.path.realpath(_ISA / "tools" / "rsi_core"))

from rsi_core import identity

_ROW = (5 << 41) | (7 << 46) | (7 << 49)     # stall 5, scoreboards unset

_BUILD = """
import json, os, sys
sys.path[:0] = [sys.argv[2], os.path.dirname(sys.argv[2])]
import artifact_io, sched_cache
chunk = sys.argv[1]
artifact_io.dump_pickle_atomic([{"texts": ["MOV R1, 0x1"], "his": [%d]}], chunk)
open(sched_cache.cache_path(chunk), "wb").close()      # a raw sidecar, so no zstd is needed
status = sched_cache.build_chunk_cache(chunk, None, force=True)[0]
artifact_io.fastload_put("tables-sm_90a", ("probe",), {"v": 1}, sys.argv[3], code=True)
print(json.dumps(status))
""" % _ROW

_READ = """
import importlib, json, os, sys
stall, chunk, base = sys.argv[1:4]
sys.path[:0] = [stall, os.path.dirname(stall)]
if len(sys.argv) > 4:
    importlib.import_module(sys.argv[4])        # from the mirror, before anything imports it
import artifact_io, sched_cache
side = sched_cache.load_kernel_invariants(chunk, 0, learned=None)["source"]
entry = artifact_io.fastload_get("tables-sm_90a", ("probe",), base, code=True)
print(json.dumps([side, entry]))
"""


def _env(tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SASS_RW_", "SCHED_CACHE_"))}
    env.update(RSI_IDENTITY_DIR=str(tmp / "memo"), XDG_CACHE_HOME=str(tmp / "xdg"),
               SASS_SCHED_FASTLOAD="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    return env


def _mirror(root, module_file, changed):
    """A tree of links to sass-isa's files in which module_file is a real copy (with one comment
    line added when ``changed``); returns the tools/stall directory to import through."""
    real = Path(os.path.realpath(module_file))
    top = root / "sass-isa"
    levels = [(_ISA, top), (_ISA / "tools", top / "tools"),
              (_RSI, top / "tools" / "rsi_core") if _RSI in real.parents
              else (_STALL, top / "tools" / "stall")]
    for i, (src, dst) in enumerate(levels):
        dst.mkdir(parents=True, exist_ok=True)
        below = levels[i + 1][1].name if i + 1 < len(levels) else None
        for entry in os.listdir(src):
            here = dst / entry
            if entry in (below, "__pycache__"):
                continue                # a linked __pycache__ would take a reader's bytecode
            if i + 1 == len(levels) and entry == real.name:
                shutil.copyfile(real, here)
                if changed:
                    with open(here, "a") as f:
                        f.write("\n# changed by test_sched_cache_code_files\n")
            else:
                os.symlink(src / entry, here)
    return top / "tools" / "stall"


def _run(code, *args, env):
    # -B, because -I ignores PYTHONDONTWRITEBYTECODE: a process that writes bytecode while the
    # others import would make their code unknown (rsi_core.identity judges the bytecode a
    # module's import ran)
    return subprocess.Popen([sys.executable, "-I", "-B", "-c", code, *map(str, args)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def _out(proc):
    out, err = proc.communicate(timeout=600)
    assert proc.returncode == 0, err[-3000:]
    return json.loads(out.strip().splitlines()[-1])


def test_a_change_to_any_module_the_build_ran_misses(tmp_path):
    env = _env(tmp_path)
    chunk, base = tmp_path / "pool" / "chunk_00000.pkl", tmp_path / "bundle"
    chunk.parent.mkdir()
    assert _out(_run(_BUILD, chunk, _STALL, base, env=env)) == "built"
    maps = list((chunk.parent / "_schedcache_code").glob("*.json"))
    assert len(maps) == 1, maps
    files = json.loads(maps[0].read_text())["files"]
    ran = {name: path for name, path in files.items()
           if Path(path).parent == _STALL or _RSI in Path(os.path.realpath(path)).parents}
    # what the old hand list named is among what the build ran, and so is what it left out
    assert {"sass_rw", "analyze_deps", "mine_floors_strict", "sched_cache", "rsi_core.sass_text",
            "input_identity"} <= set(ran), sorted(ran)

    readers = [("as built", _STALL, None),
               ("an unchanged copy", _mirror(tmp_path / "same", ran["analyze_deps"], False),
                "analyze_deps")]
    for i, name in enumerate(sorted(ran)):
        readers.append((name, _mirror(tmp_path / ("m%d" % i), ran[name], True), name))
    time.sleep(2 * identity.RACY_NS / 1e9)      # a copy this fresh is code no process can name
    procs = [(label, _run(_READ, stall, chunk, base, *([name] if name else []), env=env))
             for label, stall, name in readers]
    got = {label: _out(p) for label, p in procs}
    hit = ["cache", {"v": 1}]
    assert got.pop("as built") == hit
    assert got.pop("an unchanged copy") == hit
    stale = {label: v for label, v in got.items() if v != ["live", None]}
    assert not stale, f"a reader that loaded a changed module got the old code's values: {stale}"
