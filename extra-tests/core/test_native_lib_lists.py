"""scripts/native_libs.py LIBS is the one list of native libraries; the Makefile and the studio image keep their own."""
import ast
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from native_libs import LIBS  # noqa: E402

MAKEFILE = (ROOT / "Makefile").read_text()


def make_list(name):
    """The words a Makefile variable assigns with :=, its continuation lines included."""
    value = re.search(rf"^{name} := ((?:.*\\\n)*.*)$", MAKEFILE, re.M).group(1)
    return value.replace("\\\n", " ").split()


def test_make_native_libs_builds_each_library():
    assert make_list("LIBS") == [lib.target for lib in LIBS]
    for lib in LIBS:
        rule = re.search(rf"^(?:\S+ )*{re.escape(lib.target)}(?: \S+)*:\n\t(.*)$", MAKEFILE, re.M)
        assert rule, f"no Makefile rule builds {lib.target}"
        assert ("-p " + lib.package in rule.group(1)) == bool(lib.package), lib.target


def test_make_native_tests_covers_each_library_workspace():
    words = " ".join(make_list("CARGO_WORKSPACES"))
    words = re.sub(r"\$\(addprefix ([^,]+),([^)]*)\)",
                   lambda m: " ".join(m.group(1) + w for w in m.group(2).split()), words)
    folders = set(words.split())
    assert {lib.folder for lib in LIBS} <= folders
    assert all((ROOT / folder / "Cargo.toml").is_file() for folder in folders)


def test_the_studio_image_builds_each_library():
    tree = ast.parse((ROOT / "studio/cloud/app.py").read_text())
    value = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                 and any(getattr(t, "id", None) == "NATIVE_LIBS" for t in node.targets))
    assert ast.literal_eval(value) == tuple((lib.folder, lib.stem, lib.package) for lib in LIBS)


STAMPS = {
    "sass-isa/native/cfgwalk": "import cfgwalk_native as n; print(n.ref_sha())",
    "sass-isa/native/stallwalk": "import stallwalk_native as n; print(n.LIB.ref_sha())",
    "sass-isa/native/regflow": "from regflow import regflow_native as n; print(n.ref_sha())",
    "sass-isa/native/sassrw": "import runpy; runpy.run_path('sass-isa/tools/stall/sassrw_native.py', run_name='__main__')",
    "sass-isa/native/viewerstore": "import viewerstore as n; print(n.LIB.ref_sha())",
    "sass-isa/native/timing": "import _timing_native as n, resolve; print(n.ref_sha(resolve))",
    "studio/kernelscope/native/tracedec": "from lineinfo_split.sasstrace import _native as n; print(n.py_stamp())",
}


@pytest.mark.parametrize("crate", STAMPS)
def test_each_library_is_stamped_for_the_python_it_was_ported_from(crate):
    """An edit to that Python, for some crates even to a comment, makes the built library refuse to load."""
    got = subprocess.run([sys.executable, "-c", STAMPS[crate]], cwd=ROOT, capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    assert got.stdout.split()[-1] == (ROOT / crate / "REF_SHA").read_text().strip()


def test_every_stamped_crate_is_checked():
    assert {str(p.parent.relative_to(ROOT)) for lib in LIBS for p in (ROOT / lib.folder).glob("REF_SHA")} == set(STAMPS)
