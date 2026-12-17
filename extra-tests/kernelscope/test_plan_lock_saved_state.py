"""A plan's GPU lock (``allowed_arches``) belongs to the working copy, so a profile of a saved state of the current
build, or of the SASS patch active on it, is held to it, and only an earlier state is not. A state is current when its
content id is the working copy's, so either form of its id (v_X or a kernel's instance v_X.<tag>) counts. A capture
that named the current build's own version id once skipped the lock and reached a GPU that the same request without
that id is refused. Heads or a patch stack that cannot be read keep the lock."""
from lineinfo_split import patch_stack, versions
from lineinfo_split.serve import look_measure

CUR, PATCHED, OLD = "v_" + "a" * 24, "v_" + "b" * 24, "v_" + "c" * 24


class Cfg:
    data_dir = "unused"
    workdir = "unused"


def _state(vid):
    return look_measure.LookSubject(vid, {}, {}, "", "")


def test_a_plans_lock_holds_for_a_saved_state_of_the_current_build(monkeypatch):
    monkeypatch.setattr(versions, "alias_version_id", lambda _data, alias: CUR if alias == "k.json" else None)
    monkeypatch.setattr(patch_stack, "working_state",
                        lambda *_a: {"version": CUR, "patch": 2, "patch_version": PATCHED, "state": PATCHED})
    assert not look_measure.earlier(Cfg, "k", None)
    for current in (CUR, PATCHED, versions.instance_id(CUR, "k__ref")):
        assert not look_measure.earlier(Cfg, "k", _state(current)), current
    assert look_measure.earlier(Cfg, "k", _state(OLD))


def test_a_stack_that_cannot_be_read_keeps_the_lock(monkeypatch):
    def broken(*_a):
        raise patch_stack.PatchesCorrupt("unreadable")
    monkeypatch.setattr(patch_stack, "working_state", broken)
    assert not look_measure.earlier(Cfg, "k", _state(OLD))
