"""make quick's selection on a small git repository: a changed test, a conftest, an import (direct and through
another module), a file named in a test's text, a tree scan of a reached unit, and the sample."""
import subprocess
import textwrap

import pytest

import affected
import depgraph
import sample
import tier
import units as units_toml

UNITS_TOML = """
[[unit]]
path = "pkg"
name = "pkg"
kind = "product"
tests = ["extra-tests/pkg"]
pythonpath = ["."]

[[unit]]
path = "other"
name = "other"
kind = "product"
tests = ["extra-tests/other"]
pythonpath = ["other"]
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    files = {
        "units.toml": UNITS_TOML,
        "tests/unit.py": "IMPORTS = ()\n",
        "pkg/__init__.py": "",
        "pkg/base.py": "X = 1\n",
        "pkg/mid.py": "from . import base\n",
        "pkg/table.json": "{}\n",
        "other/lone.py": "Y = 2\n",
        "extra-tests/pkg/test_direct.py": "from pkg import base\ndef test_a(): assert base.X\n",
        "extra-tests/pkg/test_through.py": "import pkg.mid\ndef test_b(): pass\n",
        "extra-tests/pkg/test_reads.py": "def test_c(): open('pkg/table.json')\n",
        "extra-tests/pkg/test_scan.py": "import pytest\npytestmark = pytest.mark.tree_scan\ndef test_d(): pass\n",
        "extra-tests/other/conftest.py": "",
        "extra-tests/other/test_lone.py": "import lone\ndef test_e(): pass\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t", "commit", "-qm",
                    "init"], check=True)
    for mod in (affected, tier, depgraph, units_toml):
        monkeypatch.setattr(mod, "ROOT", root)
    return root


def chosen(changed):
    return affected.select(changed, units_toml.load(), None)


def test_an_import_reaches_its_importers_directly_and_through_others(repo):
    why = chosen(["pkg/base.py"])
    assert why["extra-tests/pkg/test_direct.py"] == "imports the change (1 hop)"
    assert why["extra-tests/pkg/test_through.py"] == "imports the change (2 hops)"
    assert "extra-tests/other/test_lone.py" not in why
    assert why["extra-tests/pkg/test_scan.py"] == "a tree scan of pkg"     # pkg is reached
    assert affected.select(["pkg/base.py"], units_toml.load(), 1).keys() >= {"extra-tests/pkg/test_direct.py"}
    assert "extra-tests/pkg/test_through.py" not in affected.select(["pkg/base.py"], units_toml.load(), 1)


def test_a_file_a_test_names_reaches_that_test(repo):
    assert chosen(["pkg/table.json"])["extra-tests/pkg/test_reads.py"] == "names pkg/table.json"


def test_a_changed_test_and_a_conftest_select_their_files(repo):
    why = chosen(["extra-tests/other/conftest.py", "extra-tests/pkg/test_reads.py"])
    assert why["extra-tests/other/test_lone.py"] == "under the changed extra-tests/other/conftest.py"
    assert why["extra-tests/pkg/test_reads.py"] == "changed"


def test_the_diff_since_the_merge_base_counts_uncommitted_and_untracked_files(repo):
    (repo / "other/lone.py").write_text("Y = 3\n")
    (repo / "other/new.py").write_text("")
    base = affected.base_ref(None)
    assert affected.changed_files(base) == ["other/lone.py", "other/new.py"]
    assert chosen(affected.changed_files(base)) == {"extra-tests/other/test_lone.py": "imports the change (1 hop)"}


def test_the_import_cache_is_reused_and_refreshed(repo):
    roots = affected.import_roots(units_toml.load())
    first = depgraph.Graph(roots, root=repo)
    assert first.importers["pkg/base.py"] >= {"pkg/mid.py", "extra-tests/pkg/test_direct.py"}
    (repo / "pkg/mid.py").write_text("X = 0\n")          # mid no longer imports base
    again = depgraph.Graph(roots, root=repo)
    assert "pkg/mid.py" not in again.importers["pkg/base.py"]


def test_the_sample_is_stable_for_a_seed_and_keeps_everything_at_100():
    files = [f"extra-tests/x/test_{i}.py" for i in range(200)]
    assert sample.pick(files, 100, "s") == set(files)
    half = sample.pick(files, 50, "seed")
    assert half == sample.pick(files, 50, "seed") and 60 < len(half) < 140
    assert sample.pick(files, 50, "other") != half


def test_a_quick_list_prints_the_selection_and_why(repo, capsys, monkeypatch):
    assert affected.main(["--list", "--no-cargo", "pkg/base.py"]) == 0
    out = capsys.readouterr().out
    assert "3 test file(s) in 1 unit(s)" in out.splitlines()[0]
    assert "extra-tests/pkg/test_through.py  (imports the change (2 hops))" in out


def test_a_deleted_module_still_selects_the_tests_that_import_it(repo):
    """The test imports `lone`, which no file holds after the deletion, and the name `lone.py` is not in its text."""
    (repo / "other/lone.py").unlink()
    assert chosen(["other/lone.py"])["extra-tests/other/test_lone.py"] == "imports the change (1 hop)"
    (repo / "pkg/base.py").unlink()                      # reached through pkg.mid too, as `from . import base`
    why = chosen(["pkg/base.py"])
    assert why["extra-tests/pkg/test_direct.py"] == "imports the change (1 hop)"
    assert why["extra-tests/pkg/test_through.py"] == "imports the change (2 hops)"


def test_a_base_that_does_not_resolve_is_an_error_not_an_empty_quick(repo, capsys):
    with pytest.raises(SystemExit, match="no merge base of HEAD and no-such-ref"):
        affected.main(["--list", "--no-cargo", "--base", "no-such-ref"])
    subprocess.run(["git", "-C", str(repo), "branch", "-qm", "main", "work"], check=True)   # no main, no origin
    with pytest.raises(SystemExit, match="no merge base of HEAD and main, origin/main"):
        affected.base_ref(None)


def test_a_selected_test_that_no_unit_owns_fails_the_quick(repo, capsys):
    stray = repo / "extra-tests/stray/test_stray.py"
    stray.parent.mkdir(parents=True)
    stray.write_text("def test_s(): pass\n")
    assert affected.main(["--list", "--no-cargo", "extra-tests/stray/test_stray.py"]) == 1
    assert "belong to no unit" in capsys.readouterr().out


def test_named_paths_need_no_merge_base(repo, capsys):
    """Explicit paths replace the diff, yet a shallow checkout with no main stopped the quick
    before it read them."""
    subprocess.run(["git", "-C", str(repo), "branch", "-qm", "main", "work"], check=True)   # no main, no origin
    assert affected.main(["--list", "--no-cargo", "pkg/base.py"]) == 0
    assert "3 test file(s) in 1 unit(s)" in capsys.readouterr().out


def test_a_unit_filter_that_leaves_no_test_for_the_callers_own_k_is_an_error(repo, capsys):
    """The change reached tests only outside --units, and the caller's -k then ran
    nothing and exited 0. Without a selection of the caller's, reaching no test stays a pass."""
    assert affected.main(["--no-cargo", "--units", "other", "pkg/base.py", "--", "-k", "test_a"]) == 1
    assert "your selection runs none" in capsys.readouterr().out
    assert affected.main(["--no-cargo", "--units", "other", "pkg/base.py"]) == 0


def test_a_cargo_leg_does_not_answer_the_callers_own_k_that_selects_no_pytest(repo, capsys, monkeypatch):
    """With only Cargo workspaces reached, the empty-selection check was skipped and a green
    Cargo leg made a -k that matched nothing green too."""
    monkeypatch.setattr(affected, "cargo_legs", lambda changed, units: ["pkg"])
    monkeypatch.setattr(units_toml, "owner", lambda units, ws: units[0], raising=False)
    monkeypatch.setattr(tier, "run_legs", lambda *a, **k: None)
    monkeypatch.setattr(tier, "report", lambda *a, **k: 0)
    assert affected.main(["--units", "other", "pkg/base.py", "--", "-kdoesnotexist"]) == 1
    assert "your selection runs none" in capsys.readouterr().out
