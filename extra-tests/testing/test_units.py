"""units.toml is whole and consistent: every unit, test folder, dependency, guide and layer it names exists, and
every folder under extra-tests/ belongs to exactly one unit."""
import re
import tomllib
from pathlib import Path

import pytest

import units as units_toml

ROOT = Path(__file__).resolve().parents[2]
UNITS = units_toml.load(ROOT)
pytestmark = pytest.mark.tree_scan


def test_names_and_paths_are_unique_and_exist():
    names = [u.name for u in UNITS]
    paths = [u.path for u in UNITS]
    assert len(set(names)) == len(names) and len(set(paths)) == len(paths)
    assert [p for p in paths if not (ROOT / p).is_dir()] == []
    assert {u.kind for u in UNITS} <= {"product", "maintainer"}


def test_every_extra_tests_folder_belongs_to_exactly_one_unit():
    folders = sorted(p.name for p in (ROOT / "extra-tests").iterdir() if p.is_dir() and p.name != "__pycache__")
    owners = {f: [u.name for u in UNITS if f"extra-tests/{f}" in u.tests] for f in folders}
    assert {f: o for f, o in owners.items() if len(o) != 1} == {}, "add the folder to one unit's `tests`"
    for u in UNITS:
        for t in u.tests:
            assert t.startswith("extra-tests/"), (u.name, t)


def test_dependencies_tiers_guides_and_cargo_workspaces_exist():
    names = {u.name for u in UNITS}
    for u in UNITS:
        assert set(u.depends) <= names - {u.name}, u.name
        assert set(u.tiers) <= set(units_toml.TIERS), u.name
        assert not u.guide or (ROOT / u.guide).is_file(), (u.name, u.guide)
        assert [ws for ws in u.cargo if not (ROOT / ws / "Cargo.toml").is_file()] == [], u.name
        assert set(u.timing) <= set(u.tiers), u.name


def test_a_pythonpath_names_only_the_unit_its_dependencies_or_a_folder_above_them():
    by = units_toml.by_name(UNITS)
    for u in UNITS:
        allowed = [u.path, *(by[d].path for d in u.depends)]
        for entry in u.pythonpath:
            assert (ROOT / entry).is_dir(), (u.name, entry)
            ok = any(entry == a or entry.startswith(a + "/") or a == "." or a.startswith(entry + "/")
                     for a in allowed)
            assert ok, f"{u.name}: pythonpath {entry} is outside the unit and its dependencies"


def test_the_layers_name_unit_paths_once_each():
    layers = units_toml.document(ROOT)["layer"]
    listed = [p for layer in layers for p in layer["units"]]
    assert len(set(listed)) == len(listed)
    assert set(listed) == {u.path for u in UNITS}


def test_a_file_belongs_to_the_unit_with_the_longest_path_and_a_test_to_its_folders_unit():
    assert units_toml.owner(UNITS, "studio/kernelscope/src/lineinfo_split/__init__.py").name == "kernelscope"
    assert units_toml.owner(UNITS, "torchgraph/tg_opdump/reader.py").name == "opdump"
    assert units_toml.owner(UNITS, "extra-tests/isa/test_ctrl_fields.py").name == "sass-isa"
    assert units_toml.owner(UNITS, "local.py").name == "release"
    assert units_toml.test_owner(UNITS, "core/rsi_core/io.py") is None


def _script_deps(path: Path) -> list:
    block = re.search(r"^# /// script\n(.*?)^# ///$", path.read_text(), re.S | re.M).group(1)
    meta = tomllib.loads("\n".join(line[2:] for line in block.splitlines()))
    return meta["dependencies"]


def test_the_runner_shares_make_tests_dependencies_and_adds_only_its_plugins():
    unit = _script_deps(ROOT / "tests" / "unit.py")
    runner = _script_deps(ROOT / "testing" / "tier.py")
    extras = ("pytest-xdist==", "pytest-timeout==", "psutil==", "playwright==")
    assert [d for d in runner if d not in unit] == [d for d in runner if d.startswith(extras)]
    assert [d for d in runner if d.startswith("playwright==")] == _script_deps(ROOT / "tests" / "editor.py")
    assert set(unit) <= set(runner)
    assert _script_deps(ROOT / "testing" / "affected.py") == runner
