"""The starting kernels' bake made ahead of an update's switch (serve/starting_bake.py Bake.make_ahead): the key names
the release's folder alike however it is spelled (starting_kernels.release_spellings), a front leaves a bake made
ahead for another release alone while that release is there (_made_ahead), a new bake made ahead removes the older
ones of its release (_drop_ahead), and a front that cannot take one says which parts of the key differed, never a
value (_say_unmatched)."""
import json
import os
import time
from types import SimpleNamespace

from lineinfo_split import starting_kernels as sk
from lineinfo_split.serve import starting_bake as sb


def _release(tmp_path, name="r1"):
    """A self-host release folder (it holds repo/) and KG_HOME/current, a link to it."""
    real = tmp_path / "releases" / name
    (real / "repo").mkdir(parents=True)
    current = tmp_path / "current"
    if current.is_symlink():
        current.unlink()
    current.symlink_to(real)
    return str(real.resolve()), str(current)


def _env(real, spelled):
    return {"LINEINFO_SPLIT_RELEASE_PCH": f"{real}/pch", "KSCOPE_RELEASE_SHA": "a" * 40,
            "PYTHONPATH": f"{spelled}/repo/core:{spelled}/pylink", "SITE": "//host/share/x", "URL": "http://x/y"}


def test_the_key_names_the_release_alike_through_its_link_and_its_real_folder(tmp_path):
    real, current = _release(tmp_path)
    assert sk.release_spellings(_env(real, current)) == sorted({real, current}, key=len, reverse=True)
    through_link = {"env": {"PYTHONPATH": f"{current}/repo/core"}, "pch": f"{real}/pch"}
    by_real_path = {"env": {"PYTHONPATH": f"{real}/repo/core"}, "pch": f"{real}/pch"}
    spellings = sk.release_spellings(_env(real, current))
    assert sk._release_neutral(through_link, spellings) == sk._release_neutral(by_real_path, spellings)
    # a longer folder's name that starts with the release's is not the release
    assert sk._release_neutral({"p": f"{real}-other/x"}, spellings) == {"p": f"{real}-other/x"}


def test_an_unstamped_release_or_one_outside_a_self_host_install_has_no_spellings(tmp_path):
    real, current = _release(tmp_path)
    assert sk.release_spellings({**_env(real, current), "KSCOPE_RELEASE_SHA": ""}) == []
    assert sk.release_spellings({"PYTHONPATH": f"{current}/repo/core"}) == []
    (tmp_path / "releases/r1/repo").rmdir()
    assert sk.release_spellings(_env(real, current)) == []


def _ahead_folder(root, name, release, ahead=True):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / sb.BAKE_INPUTS).write_text(json.dumps(
        {"ahead": ahead, "env": {"LINEINFO_SPLIT_RELEASE_PCH": f"{release}/pch"}}))
    return folder


def test_a_front_leaves_a_bake_made_ahead_for_another_release_only_while_that_release_is_there(tmp_path):
    own, _ = _release(tmp_path, "r1")
    other, _ = _release(tmp_path, "r2")
    root = tmp_path / ".starting"
    for_other = _ahead_folder(root, "sm_90a-1", other)
    for_own = _ahead_folder(root, "sm_90a-2", own)
    not_ahead = _ahead_folder(root, "sm_90a-3", other, ahead=False)
    assert sb._made_ahead(str(for_other), time.time(), own) is True
    assert sb._made_ahead(str(for_own), time.time(), own) is False
    assert sb._made_ahead(str(not_ahead), time.time(), own) is False
    os.rename(other, other + "-gone")
    assert sb._made_ahead(str(for_other), time.time(), own) is False


def test_a_folder_without_inputs_is_left_only_while_a_bake_ahead_may_still_write_them(tmp_path):
    folder = tmp_path / "sm_90a-4"
    folder.mkdir()
    since = time.time() - 10
    assert sb._made_ahead(str(folder), since, None) is True          # changed since the start, with no record
    (folder / sk.BAKE_RECORD).write_text("{}")
    assert sb._made_ahead(str(folder), since, None) is True          # a record of the last minute
    old = time.time() - sb.AHEAD_RECORD_S - 5
    os.utime(folder, (old, old))
    assert sb._made_ahead(str(folder), old - 1, None) is False       # an older record: a front's own bake
    assert sb._made_ahead(str(folder), time.time(), None) is False   # from before this front's start


def test_a_new_bake_made_ahead_removes_the_older_ones_of_its_release_only(tmp_path):
    release, _ = _release(tmp_path, "r1")
    other, _ = _release(tmp_path, "r2")
    root = tmp_path / ".starting"
    older = _ahead_folder(root, "sm_90a-1", release)
    kept = _ahead_folder(root, "sm_90a-2", release)
    first_older = _ahead_folder(root / sb.FIRST_DIR, "sm_90a-1", release)
    another = _ahead_folder(root, "sm_90a-3", other)
    front = _ahead_folder(root, "sm_90a-4", release, ahead=False)
    sb.Bake._drop_ahead(SimpleNamespace(root=str(root)), release, keep=(str(kept),))
    assert not older.exists() and not first_older.exists()
    assert kept.exists() and another.exists() and front.exists() and (root / sb.FIRST_DIR).is_dir()


def test_a_front_that_cannot_take_a_bake_made_ahead_names_the_parts_that_differ_never_a_value(tmp_path, capsys):
    release, _ = _release(tmp_path, "r1")
    root = tmp_path / ".starting"
    folder = root / "sm_90a-1"
    folder.mkdir(parents=True)
    env = {"LINEINFO_SPLIT_RELEASE_PCH": f"{release}/pch", "SECRET_VALUE_NAME": "x"}
    made = {"nvcc": "nvcc 13.5", "tools": "t1", "env": {"FLAGS": "-O3 hidden-value", "SAME": "1"}}
    assert sb._keep_inputs(str(folder), "sm_90a", {}, env, made, ahead=True) is True
    theirs = {"nvcc": "nvcc 13.5", "tools": "t2", "env": {"FLAGS": "-O2 other-value", "SAME": "1"}}
    sb._say_unmatched(str(root), "sm_90a", theirs, release)
    said = capsys.readouterr().err
    assert "(sm_90a-1) is not this front's" in said and "tools, env FLAGS differ" in said
    assert "nvcc" not in said and "SAME" not in said and "value" not in said
    sb._say_unmatched(str(root), "sm_90a", theirs, release + "-another")   # another release's: none of its business
    assert capsys.readouterr().err == ""
