"""Every environment knob the verifier's deciding code reads has a row in core/rsi_core/env.tsv.

A process that has loaded a module reading a knob without a row records nothing verified
(identity._stale_process_now: "a loaded module reads knobs env.tsv does not declare"). An earlier release added
KG_CUDA_ROOTS_ONLY to rsi_core.toolkit without one. The image's gallery bake compiles through
rsi_core.toolkit and then checks each starter's patch in the same process, so it recorded none of them
verified, and every starter of a fresh install read unverified."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
# the code that decides a verdict (identity._decision_prefixes): every sass-isa tool, the timing law,
# rsi_core and kerneltools.sassedit
DECIDING = ("sass-isa/tools", "sass-isa/timing", "core/rsi_core", "studio/kerneltools/python/kerneltools/sassedit")


def test_a_process_that_compiles_and_then_checks_a_patch_reads_no_undeclared_knob():
    """What the gallery bake's process loads before it records a verdict: the toolkit it compiles with
    and the verifier. RSI_IDWALK_NATIVE=0 walks in Python, so the native libraries need not be built."""
    code = ("import rsi_core.toolkit\n"
            "from kerneltools.sassedit import identity\n"
            "print(sorted(identity.undeclared_reads()))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                         env=dict(os.environ, RSI_IDWALK_NATIVE="0"))
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.splitlines()[-1] == "[]"


@pytest.mark.tree_scan
def test_every_knob_the_deciding_code_reads_has_a_row():
    """Any of these modules may be loaded where a verdict is recorded, so none may read a knob without a
    row. The files are the ones the identity's walk keeps (identity.skip_dir, skip_file)."""
    from kerneltools.sassedit import identity
    from rsi_core import env
    rows = set(env.registry())
    missing = {}
    for top in DECIDING:
        for folder, subfolders, files in os.walk(ROOT / top):
            subfolders[:] = sorted(d for d in subfolders if not identity.skip_dir(d))
            real = os.path.realpath(folder)
            for name in sorted(files):
                if not name.endswith(".py") or identity.skip_file(name, real):
                    continue
                path = Path(folder, name)
                for knob, _line in env.literal_reads(path.read_text(encoding="utf-8", errors="replace")):
                    if knob not in rows:
                        missing.setdefault(knob, set()).add(str(path.relative_to(ROOT)))
    assert not missing, f"knobs the deciding code reads without a row in core/rsi_core/env.tsv: {missing}"
