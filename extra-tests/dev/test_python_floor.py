"""scripts/python_floor.py: each package's declared Python floor matches what its code uses.

The real tree must pass, and each kind of finding is shown to fire on a source that has it: a
standard-library name added after the floor, newer grammar, a PEP 701 f-string, and a dependency
on a monorepo distribution with a higher floor. The same sources pass at a floor that has them.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import python_floor as pf

REPO = Path(__file__).resolve().parents[2]


def test_the_repo_keeps_its_declared_floors():
    assert pf.check() == []


def test_every_scanned_project_and_tree_exists():
    for pyproject, trees in pf.PROJECTS.items():
        assert (REPO / pyproject).is_file(), pyproject
        pf.floor_of(REPO / pyproject)
        for tree in trees:
            assert (REPO / tree).is_dir(), tree


# What a 3.10 interpreter lacks, one source per kind; each is fine at 3.12.
FIRES_AT_310 = [
    ("import hashlib\ndef f(fh):\n    return hashlib.file_digest(fh, 'sha256')\n",
     "hashlib.file_digest", (3, 11)),
    ("import asyncio\nasync def f():\n    async with asyncio.timeout(1):\n        pass\n",
     "asyncio.timeout", (3, 11)),
    ("import tomllib\n", "import tomllib", (3, 11)),
    ("from typing import Self\n", "from typing import Self", (3, 11)),
    ("import datetime as dt\nNOW = dt.datetime.now(dt.UTC)\n", "datetime.UTC", (3, 11)),
    ("def f(e):\n    e.add_note('why')\n", ".add_note", (3, 11)),
    ("def f():\n    raise ExceptionGroup('x', [ValueError()])\n", "ExceptionGroup", (3, 11)),
    ("import glob\nX = glob.glob('*', include_hidden=True)\n", "glob(include_hidden=...)",
     (3, 11)),
    ("try:\n    pass\nexcept* ValueError:\n    pass\n", "grammar newer than Python 3.10", None),
]
# What a 3.11 interpreter lacks.
FIRES_AT_311 = [
    ("import itertools\nX = list(itertools.batched([1, 2, 3], 2))\n", "itertools.batched",
     (3, 12)),
    ("from typing import override\n", "from typing import override", (3, 12)),
    ("import shutil\nshutil.rmtree('d', onexc=print)\n", "rmtree(onexc=...)", (3, 12)),
    ('d = {"k": 1}\nX = f"{d["k"]}"\n', "reusing its own quote", (3, 12)),
    ("X = f\"{'\\n'.join(['a', 'b'])}\"\n", "a backslash inside", (3, 12)),
    ("type Alias = int\n", "grammar newer than Python 3.11", None),
    ("a = b = 1\nX = f\"{a + \\\n    b}\"\n", "a backslash line continuation", (3, 12)),
    ("a = b = 1\nX = f\"{a +\n    b}\"\n", "a line break inside a one-line", (3, 12)),
    ("X = f\"{1 # one\n}\"\n", "a comment inside", (3, 12)),
]


@pytest.mark.parametrize("src, what, version", FIRES_AT_310)
def test_a_310_floor_fires_on_what_310_lacks(src, what, version):
    hits = pf.scan_source(src, (3, 10))
    assert any(what in h[1] and h[2] == version for h in hits), hits
    assert pf.scan_source(src, (3, 12)) == []


@pytest.mark.parametrize("src, what, version", FIRES_AT_311)
def test_a_311_floor_fires_on_what_311_lacks(src, what, version):
    hits = pf.scan_source(src, (3, 11))
    assert any(what in h[1] and h[2] == version for h in hits), hits
    assert pf.scan_source(src, (3, 12)) == []


def test_code_inside_the_floor_passes():
    src = textwrap.dedent('''
        import asyncio, hashlib, re
        from typing import Optional
        X = f"{'a'} {1 + 2!r:>4}"
        Y = f'{"b"}'
        Z = f"""{1 +
                 2} {"c"}"""
        W = (f"{X}"
             f"{Y}")
        def f(d: dict) -> Optional[str]:
            match d:
                case {"k": v}:
                    return hashlib.sha256(re.escape(str(v)).encode()).hexdigest()
            return None
        async def g():
            await asyncio.wait_for(asyncio.sleep(0), 1)
    ''')
    assert pf.scan_source(src, (3, 10)) == []


def test_a_guarded_fallback_is_not_a_requirement():
    src = textwrap.dedent('''
        try:
            import tomllib
        except ModuleNotFoundError:
            tomllib = None
        import hashlib
        try:
            digest = hashlib.file_digest
        except AttributeError:
            digest = None
    ''')
    assert pf.scan_source(src, (3, 10)) == []
    # an unguarded use beside the guarded one still fires
    assert [h[1] for h in pf.scan_source(src + "D = hashlib.file_digest\n", (3, 10))] == [
        "hashlib.file_digest"]


def _project(root: Path, rel: str, name: str, floor: str, deps=(), src: str = "") -> None:
    d = root / rel
    (d / name.replace("-", "_")).mkdir(parents=True)
    (d / name.replace("-", "_") / "__init__.py").write_text(src)
    (d / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nrequires-python = ">={floor}"\n'
        f"dependencies = {list(deps)!r}\n".replace("'", '"'))


def test_a_project_that_needs_a_newer_python_than_it_declares_fires(tmp_path):
    _project(tmp_path, "lib", "rsi-lib", "3.11")
    _project(tmp_path, "app", "the-app", "3.10", deps=["rsi-lib", "numpy"],
             src="import hashlib\nH = hashlib.file_digest\n")
    bad = pf.check(tmp_path, {"app/pyproject.toml": ("app/the_app",)})
    assert any("app/the_app/__init__.py:2: hashlib.file_digest needs Python 3.11" in b
               for b in bad), bad
    assert any("app/pyproject.toml: depends on rsi-lib, which needs Python >=3.11" in b
               for b in bad), bad
    (tmp_path / "app" / "pyproject.toml").write_text(
        '[project]\nname = "the-app"\nrequires-python = ">=3.11"\n'
        'dependencies = ["rsi-lib", "numpy"]\n')
    assert pf.check(tmp_path, {"app/pyproject.toml": ("app/the_app",)}) == []


def test_a_floor_this_check_cannot_read_is_refused_by_name(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nrequires-python = "~=3.10"\n')
    with pytest.raises(ValueError, match="not of the form '>=X.Y'"):
        pf.floor_of(tmp_path / "pyproject.toml")


def test_a_missing_source_tree_is_named(tmp_path):
    _project(tmp_path, "app", "the-app", "3.11")
    bad = pf.check(tmp_path, {"app/pyproject.toml": ("app/gone",)})
    assert bad == ["app/pyproject.toml: the source tree app/gone does not exist (update PROJECTS)"]
