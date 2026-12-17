"""No test replaces a name of the time module itself, the whole process's.

`<module>.time` is the time module, which every module in the process shares, so replacing `<module>.time.sleep`,
`.time` or `.monotonic` replaced it in every other module too, for as long as the test ran: the threads the test
started, the standard library's own waits (subprocess's) and the test's helpers stopped sleeping, or read the fake
clock, a frozen one too. A test that skips a module's sleeps or moves its clock sets a module_clock.Clock as that
module's own `time` instead (testing/module_clock.py), so that module alone reads the fake. The cloud tests' waits
have seams of their own as well (frontdoor.REFUSAL_PAUSE_S and the rest).

The check reads every tracked test file in the repo, and none may hold such a line."""
import ast
import os
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from module_clock import Clock
from wait import wait_until

ROOT = Path(__file__).resolve().parents[2]

#: the calls that replace or remove a name of their target: setattr and delattr (monkeypatch's and the builtins), and
#: unittest.mock's patch, patch.object and patch.multiple
_PATCHERS = {"setattr", "delattr", "patch", "object", "multiple"}


#: what any line _time_patches finds needs in its file's text: the word ``time``, which every way to reach the module
#: names, however it is spread over lines or strings (``import time``, ``from frontdoor import \`` then ``time``, any
#: module's ``.time``, "time.sleep", "time." "sleep"). Narrower patterns each missed a form.
#: A file without the word is not parsed: parsing every test file of the tree took 20 s, the 1,300 or so that hold
#: the word 12 s on a loaded machine (1.6 s more than a narrower pattern)
_NAMES_TIME = re.compile(r"\btime\b")


def _time_patches(path: Path) -> list[int]:
    """The lines of the test file ``path`` that replace a name of the time module itself: a patcher's call (_PATCHERS,
    or a name the file imports one as) whose target, its first argument or its ``target=``, is the time module, or
    names a name of it by string ("time.sleep", "frontdoor.time.time"; patch.multiple's "time" or "frontdoor.time");
    or an assignment to, or ``del`` of, a name of the time module. The time module is any name the file imports it
    as (``import time as t``, ``from frontdoor import time``), any module's ``time`` (``frontdoor.time``), or a name
    the file keeps either in. It reads the file's syntax, not its lines, so a call split over lines counts too, and a
    read of the clock never does. One walk of the syntax tree gathers what the rules
    read, which are then applied in order: the imports, the names kept, then the patches."""
    text = path.read_text(encoding="utf-8")
    if not _NAMES_TIME.search(text):
        return []
    imports, assigns, writes, calls = [], [], [], []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif isinstance(node, ast.Call):
            calls.append(node)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            writes.append(node)
            if isinstance(node, ast.Assign):
                assigns.append(node)
    patchers = _PATCHERS | {a.asname for node in imports if isinstance(node, ast.ImportFrom)
                            for a in node.names if a.name in _PATCHERS and a.asname}
    names = {a.asname or a.name for node in imports for a in node.names if a.name == "time"}

    def is_time(node) -> bool:
        return (isinstance(node, ast.Name) and node.id in names
                or isinstance(node, ast.Attribute) and node.attr == "time")
    names |= {t.id for node in assigns if is_time(node.value) for t in node.targets if isinstance(t, ast.Name)}
    lines = set()
    for node in calls:
        callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        target = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "target"), None)
        by_name = r"(\w+\.)*time" if callee == "multiple" else r"(\w+\.)*time\.\w+"
        if callee in patchers and target is not None and (
                is_time(target) or isinstance(target, ast.Constant) and isinstance(target.value, str)
                and re.fullmatch(by_name, target.value)):
            lines.add(node.lineno)
    for node in writes:
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
        if any(isinstance(t, ast.Attribute) and is_time(t.value) for t in targets):
            lines.add(node.lineno)
    return sorted(lines)


def _test_files() -> list[str]:
    """The tracked test files: each test_*.py and conftest.py, and every .py under a tests/ folder (the helpers there).
    A contributor's git-ignored scratch is not part of the tree."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR",
                        "GIT_OBJECT_DIRECTORY")}
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.py"], capture_output=True, check=True,
                            env=env).stdout
    return [f for f in (os.fsdecode(r) for r in listed.split(b"\0") if r)
            if re.search(r"(^|/)(test_[^/]*|conftest)\.py$|(^|/)tests/", f)]


@pytest.mark.tree_scan
def test_no_test_replaces_a_name_of_the_time_module():
    """No test or fixture replaces time.sleep, time.time, time.monotonic or any other name of the time module
    (_time_patches), in any tracked test file of the repo."""
    found = [f"{f}:{n}" for f in _test_files() for n in _time_patches(ROOT / f)]
    assert not found, f"replacing a name of the time module (set a module_clock.Clock as the module's `time`): {found}"


def test_a_clock_moves_only_the_module_it_is_set_on_and_only_the_names_given(monkeypatch):
    """A Clock set as one module's `time` answers the names given, and every other name, and every other module, gets
    the real time module's. A name the time module lacks is refused."""
    moved, other = SimpleNamespace(time=time), SimpleNamespace(time=time)
    monkeypatch.setattr(moved, "time", Clock(time=lambda: 5.0))
    assert moved.time.time() == 5.0 and moved.time.monotonic is time.monotonic and moved.time.sleep is time.sleep
    assert other.time.time() > 5.0 and time.time() > 5.0
    with pytest.raises(TypeError, match="tme"):
        Clock(tme=lambda: 5.0)
    calls = 0

    def ready():
        nonlocal calls
        calls += 1
        return "ok" if calls >= 2 else None

    assert wait_until(ready, timeout_s=1.0, poll_s=0.001) == "ok"
    with pytest.raises(TimeoutError, match="custom reason"):
        wait_until(lambda: False, timeout_s=0.01, poll_s=0.002, msg="custom reason")
    with pytest.raises(TimeoutError, match="lazy reason"):
        wait_until(lambda: False, timeout_s=0.01, poll_s=0.002, msg=lambda: "lazy reason")


def test_the_check_finds_each_way_to_replace_a_name_of_the_time_module_and_no_read_of_it(tmp_path):
    """The check once read one line at a time, so a patch whose target sat on the next line, or one of the
    time module imported under another name, passed it; so did a target given by keyword, a patch called by
    another name, an assignment, patch.multiple, the module kept in a name first, the module imported from another
    module, a file whose only mention of it is a string Python joins, and an import continued with a backslash.
    Setting a Clock as a module's `time`, or reading the clock, is no such patch."""
    src = tmp_path / "test_x.py"
    src.write_text("\n".join([
        "import time as clock",                                                         # 1
        "from unittest.mock import patch as mock_patch",
        "def test_x(monkeypatch):",
        "    monkeypatch.setattr(",                                                     # 4: split over lines
        "        frontdoor.time, 'time', lambda: 0)",
        "    monkeypatch.setattr(clock, 'monotonic', lambda: 0)",                       # 6: an aliased module
        "    monkeypatch.setattr('time.sleep', lambda s: None)",                        # 7: by string
        "    with unittest.mock.patch('frontdoor.time.time', lambda: 0):",              # 8
        "        unittest.mock.patch.object(frontdoor.time, 'sleep', lambda s: None)",  # 9
        "    monkeypatch.setattr(target=clock, name='time', value=lambda: 0)",          # 10: a keyword target
        "    with mock_patch(target='time.sleep', new=lambda s: None):",                # 11: a renamed patch
        "        frontdoor.time.monotonic = lambda: 0",                                 # 12: an assignment
        "    with unittest.mock.patch.multiple('time', time=lambda: 0):",               # 13
        "        saved = frontdoor.time",
        "    monkeypatch.setattr(saved, 'time', lambda: 0)",                            # 15: a kept module
        "    del frontdoor.time.sleep",                                                 # 16
        "    monkeypatch.setattr(frontdoor, 'time', Clock(time=lambda: 0))",            # none of these
        "    monkeypatch.setattr('frontdoor.time', Clock(time=lambda: 0))",
        "    monkeypatch.setattr(target=frontdoor, name='time', value=Clock(time=lambda: 0))",
        "    real = getattr(frontdoor.time, 'time'), helper(frontdoor.time), clock.sleep(0.1), Clock(time=clock.time)",
        "    from frontdoor import time as door_clock",
        "    monkeypatch.setattr(door_clock, 'time', lambda: 0)",                       # 22: imported from a module
    ]) + "\n", encoding="utf-8")
    assert _time_patches(src) == [4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 22]
    joined = tmp_path / "test_y.py"         # its only mention of the module is a string Python joins
    joined.write_text("def test_y():\n    with mock.patch('time.' 'sleep', lambda s: None):\n        pass\n",
                      encoding="utf-8")
    assert _time_patches(joined) == [2]
    continued = tmp_path / "test_z.py"      # the module's only import is continued with a backslash
    continued.write_text("from lineinfo_split.operation_budget import \\\n    time as budget_clock\n"
                         "def test_z(monkeypatch):\n    monkeypatch.setattr(budget_clock, 'sleep', lambda s: None)\n",
                         encoding="utf-8")
    assert _time_patches(continued) == [4]
