"""static_imports: the import closure the file-list completeness tests derive their sets from."""
import sys
from pathlib import Path

import pytest
import static_imports


def _tree(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_a_lazy_import_counts_only_when_asked_for(tmp_path):
    root = _tree(tmp_path, {"a.py": "import b\nclass K:\n    import k\n\ndef f():\n    import c\n",
                            "b.py": "try:\n    import d\nexcept ImportError:\n    d = None\n",
                            "c.py": "", "d.py": "", "k.py": ""})
    assert set(static_imports.import_closure(["a"], [root], lazy=False)) == {"a", "b", "d", "k"}
    assert set(static_imports.import_closure(["a"], [root], lazy=True)) == {"a", "b", "c", "d", "k"}


def test_relative_imports_submodules_and_literal_import_module_names_are_followed(tmp_path):
    root = _tree(tmp_path, {"pkg/__init__.py": "from . import sub\n",
                            "pkg/sub.py": "from .. import top\nfrom .inner import deep\n",
                            "pkg/inner/__init__.py": "", "pkg/inner/deep.py": "",
                            "top.py": "import importlib\nM = importlib.import_module('lit')\n",
                            "lit.py": "import json\n"})
    got = static_imports.import_closure(["pkg"], [root], lazy=False)
    assert set(got) == {"pkg", "pkg.sub", "pkg.inner", "pkg.inner.deep", "top", "lit"}
    assert got["pkg.inner"] == root / "pkg/inner/__init__.py"


def test_a_cut_module_is_neither_returned_nor_followed_and_the_first_root_wins(tmp_path):
    first = _tree(tmp_path / "first", {"a.py": "import gate\nimport b\n", "b.py": ""})
    second = _tree(tmp_path / "second", {"b.py": "import c\n", "gate.py": "import behind\n",
                                         "behind.py": "", "c.py": ""})
    got = static_imports.import_closure(["a"], [first, second], lazy=True, cut=["gate"])
    assert set(got) == {"a", "b"} and got["b"] == first / "b.py"


def test_a_package_wins_over_a_module_of_the_same_name(tmp_path):
    root = _tree(tmp_path, {"pkg.py": "import as_module\n", "pkg/__init__.py": "import as_package\n",
                            "as_module.py": "", "as_package.py": ""})
    assert static_imports.module_file("pkg", [root]) == root / "pkg/__init__.py"
    assert set(static_imports.import_closure(["pkg"], [root], lazy=False)) == {"pkg", "as_package"}


def test_an_entry_runs_its_parent_packages_first(tmp_path):
    root = _tree(tmp_path, {"pkg/__init__.py": "import parent_dep\n", "pkg/entry.py": "",
                            "parent_dep.py": ""})
    assert set(static_imports.import_closure(["pkg.entry"], [root], lazy=False)) == {
        "pkg", "pkg.entry", "parent_dep"}


def test_a_relative_import_module_name_with_a_known_anchor_is_followed(tmp_path):
    root = _tree(tmp_path, {
        "app/__init__.py": "",
        "app/pkg/__init__.py": "import importlib\n"
                               "def load(anchor):\n"
                               "    importlib.import_module('.lit', 'app.pkg')\n"
                               "    importlib.import_module('.named', __name__)\n"
                               "    importlib.import_module('.unknown', anchor)\n",
        "app/pkg/mod.py": "import importlib\nimportlib.import_module('..top', package=__package__)\n",
        "app/pkg/lit.py": "", "app/pkg/named.py": "", "app/pkg/unknown.py": "", "app/top.py": ""})
    got = set(static_imports.import_closure(["app", "app.pkg", "app.pkg.mod"], [root], lazy=True))
    assert got == {"app", "app.pkg", "app.pkg.mod", "app.pkg.lit", "app.pkg.named", "app.top"}


def test_decorators_and_defaults_run_at_import_and_a_body_waits_for_a_call(tmp_path):
    root = _tree(tmp_path, {
        "a.py": "@__import__('by_decorator').wrap\n"
                "def f(value=__import__('by_default'), *, kw=__import__('by_kw_default')):\n"
                "    import by_body\n"
                "g = lambda value=__import__('by_lambda_default'): __import__('by_lambda_body')\n",
        "by_decorator.py": "def wrap(f):\n    return f\n", "by_default.py": "",
        "by_kw_default.py": "", "by_body.py": "", "by_lambda_default.py": "",
        "by_lambda_body.py": ""})
    assert set(static_imports.import_closure(["a"], [root], lazy=False)) == {
        "a", "by_decorator", "by_default", "by_kw_default", "by_lambda_default"}
    assert {"by_body", "by_lambda_body"} <= set(static_imports.import_closure(["a"], [root], lazy=True))


def test_the_files_under_a_directory_hold_its_packages_and_not_a_linked_in_tree(tmp_path):
    root = _tree(tmp_path / "tools", {"tool.py": "import map_io\nimport shared\n",
                                      "map_io/__init__.py": "from . import part\n",
                                      "map_io/part.py": ""})
    _tree(tmp_path / "core", {"shared/__init__.py": ""})
    (root / "shared").symlink_to(tmp_path / "core" / "shared")
    reach = static_imports.import_closure(["tool"], [root], lazy=False)
    assert "shared" in reach                    # reached, but it lives in core/
    assert static_imports.files_under(reach, root) == {"tool.py", "map_io/__init__.py",
                                                        "map_io/part.py"}


def test_a_linked_file_counts_under_its_name_and_a_linked_directory_does_not(tmp_path):
    root = _tree(tmp_path / "tools", {"tool.py": "import local\nimport alias\nimport shared\n",
                                      "impl.py": ""})
    _tree(tmp_path / "outside", {"local.py": "", "shared/__init__.py": ""})
    (root / "local.py").symlink_to(tmp_path / "outside" / "local.py")    # code linked in
    (root / "alias.py").symlink_to(root / "impl.py")                     # a second name
    (root / "shared").symlink_to(tmp_path / "outside" / "shared")        # another tree
    reach = static_imports.import_closure(["tool"], [root], lazy=False)
    assert {"local", "alias", "shared"} <= set(reach)
    assert static_imports.files_under(reach, root) == {"tool.py", "local.py", "alias.py"}


def test_a_keyword_import_module_call_is_followed(tmp_path):
    root = _tree(tmp_path, {"pkg/__init__.py": "import importlib\nimportlib.import_module("
                                               "name='.part', package=__package__)\n",
                            "pkg/part.py": "import actual_dep\n", "actual_dep.py": ""})
    assert set(static_imports.import_closure(["pkg"], [root], lazy=False)) == {
        "pkg", "pkg.part", "actual_dep"}


def test_a_module_loaded_by_name_counts_only_when_asked_for(tmp_path):
    """A person's serve loads sass-isa's isa_atlas through
    _extern.import_from_tools, reuse_ports through it too, stall modules through stall_modules and
    timing/contract.py by its path, so a closure of import statements alone missed their reads."""
    tools = _tree(tmp_path / "tools", {"atlas.py": "", "ports.py": "", "cfg.py": "", "law.py": "",
                                       "vtrace.py": "", "unused.py": ""})
    src = _tree(tmp_path / "src", {"serve.py": (
        "import os\n"
        "def f(tools, exc):\n"
        "    _extern.import_from_tools(tools, 'atlas', exc)\n"
        "    _extern.import_from_tools(tools, module_name='ports', unavailable_exc=exc)\n"
        "    stall_modules('cfg')\n"
        "    return os.path.join(root, 'timing', 'law.py'), ['vtrace.py'], '__init__.py'\n"
        "NOTE = 'unused is named here, never loaded'\n")})
    roots = [src, tools]
    assert set(static_imports.import_closure(["serve"], roots, lazy=True)) == {"serve"}
    assert set(static_imports.import_closure(["serve"], roots, lazy=True, by_name=True)) == {
        "serve", "atlas", "ports", "cfg", "law", "vtrace"}
    # a load inside a function body waits for a call, as an import there does
    assert set(static_imports.import_closure(["serve"], roots, lazy=False, by_name=True)) == {"serve"}


def test_a_file_loaded_by_its_path_is_found_through_its_directories_and_a_shared_stem_refuses(tmp_path):
    """With roots [app, timing] that both hold contract.py, the literal
    "timing/contract.py" took app's, so the timing law's reads were never scanned. A path resolves
    through its directories, and a name two roots answer refuses rather than taking the first."""
    app = _tree(tmp_path / "app", {
        "entry.py": "from pathlib import Path\nLAW = Path(__file__).parent.parent / 'timing/contract.py'\n",
        "bare.py": "LAW = 'contract.py'\n",
        "loader.py": "def f(tools, exc):\n    return _extern.import_from_tools(tools, 'contract', exc)\n",
        "contract.py": "VALUE = 'decoy'\n"})
    timing = _tree(tmp_path / "timing", {"contract.py": "import law_dep\n", "law_dep.py": ""})
    got = static_imports.import_closure(["entry"], [app, timing], lazy=True, by_name=True)
    assert got["contract"] == timing / "contract.py" and "law_dep" in got
    for entry in ("bare", "loader"):
        with pytest.raises(static_imports.Ambiguous, match="contract"):
            static_imports.import_closure([entry], [app, timing], lazy=True, by_name=True)
    # without the decoy, the bare stem has one answer
    (app / "contract.py").unlink()
    assert static_imports.import_closure(["bare"], [app, timing], lazy=True, by_name=True)["contract"] == \
        timing / "contract.py"


def test_deferred_annotations_do_not_run_at_import_but_defaults_do(tmp_path):
    deps = ("note_dep", "default_dep", "return_dep", "var_dep", "eager_dep")
    root = _tree(tmp_path, {
        "postponed.py": "from __future__ import annotations\n"
                        "def f(x: __import__('note_dep'), y=__import__('default_dep'))"
                        " -> __import__('return_dep'):\n    pass\n"
                        "v: __import__('var_dep') = 1\n",
        "eager.py": "def f(x: __import__('eager_dep')):\n    pass\n",
        **{f"{dep}.py": "" for dep in deps}})
    assert set(static_imports.import_closure(["postponed"], [root], lazy=False)) == {
        "postponed", "default_dep"}
    assert {"note_dep", "return_dep", "var_dep"} <= set(
        static_imports.import_closure(["postponed"], [root], lazy=True))
    eager = static_imports.import_closure(["eager"], [root], lazy=False)
    assert ("eager_dep" in eager) == (sys.version_info < (3, 14))   # 3.14 defers them all


def test_within_a_package_the_walk_never_leaves_it(tmp_path):
    root = _tree(tmp_path, {"app/__init__.py": "", "app/eng/__init__.py": "from . import x\n",
                            "app/eng/x.py": "from .. import other\nfrom . import y\n",
                            "app/eng/y.py": "", "app/eng/z.py": "",
                            "app/other.py": "from .eng import z\n"})
    got = static_imports.import_closure(["app.eng"], [root], lazy=False, within="app.eng")
    assert set(got) == {"app.eng", "app.eng.x", "app.eng.y"}
