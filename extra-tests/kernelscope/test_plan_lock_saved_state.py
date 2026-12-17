"""A plan's GPU lock (``allowed_arches``) belongs to the working copy, so a profile of a saved state of the current
build is held to it, and only an earlier version's state is not. A capture that named the current build's own version
id once skipped the lock and reached a GPU that the same request without that id is refused."""
from lineinfo_split import versions
from lineinfo_split.serve import look_measure


class Cfg:
    data_dir = "unused"


def test_a_plans_lock_holds_for_a_saved_state_of_the_current_build(monkeypatch):
    monkeypatch.setattr(versions, "alias_version_id", lambda _data, alias: "v_cur" if alias == "k.json" else None)
    state = lambda vid: look_measure.LookSubject(vid, {}, {}, "", "")  # noqa: E731
    assert not look_measure.earlier(Cfg, "k", None)
    assert not look_measure.earlier(Cfg, "k", state("v_cur"))
    assert look_measure.earlier(Cfg, "k", state("v_old"))
