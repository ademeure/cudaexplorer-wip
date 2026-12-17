"""A reset to "original" (serve/reset_ops.py) of a tutorial whose plan sets [defines]: raw_sass, whose plan says
-7 and 7 give int4. With the original bookmark gone, reset took the newest build of the shipped
source and inline SASS as the original, whatever defines it was compiled with, so an int4 build was bookmarked as
the original; and the rebuild fallback compiled before it put the shipped plan back, so it built the person's
edited plan. Both are judged here against the real tutorial files, with the versions and ops stood in."""
import contextlib
import types

import pytest

from lineinfo_split import tutorial
from lineinfo_split.serve import checkout_ops, history_ops, reset_ops, source_stamps
from lineinfo_split.tutorial_bundle import sha256_hex

RAW = reset_ops._tutorial_dir("raw_sass")
pytestmark = pytest.mark.skipif(RAW is None, reason="the raw_sass tutorial is not shipped in this tree")


def _int4(plan: str) -> str:
    return plan.replace("CLIP_LO = -127", "CLIP_LO = -7").replace("CLIP_HI = 127", "CLIP_HI = 7")


def _build(vid: str, lo: str, hi: str, sha: str) -> dict:
    return {"id": vid, "lineage": {"kind": "source-build"}, "hashes": {"source_sha256": sha},
            "build": {"defines": [f"CLIP_LO={lo}", f"CLIP_HI={hi}", "WORD_BY_HAND=1"]}}


def _apply(vid: str, base: str) -> dict:
    return {"id": vid, "lineage": {"kind": "inline-sass", "base_version_id": base}}


def test_an_int4_build_of_the_shipped_source_is_not_the_original(monkeypatch, tmp_path):
    assert "CLIP_LO = -127" in (RAW / "quantize_int8.toml").read_text()
    sha = sha256_hex((RAW / "raw_sass.cu").read_text(encoding="utf-8").encode("utf-8"))
    newest_first = [_apply("v_int4_sass", "v_int4"), _build("v_int4", "-7", "7", sha),
                    _apply("v_int8_sass", "v_int8"), _build("v_int8", "-127", "127", sha)]
    monkeypatch.setattr(history_ops, "_target_versions", lambda data_dir, name: newest_first)
    monkeypatch.setattr(reset_ops, "_held", lambda data_dir, v: True)
    cfg = types.SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path))
    assert reset_ops._shipped_states(cfg, "raw_sass", reset_ops._Shipped(RAW)) == ["v_int8_sass"]


def test_a_build_with_one_define_more_than_the_shipped_plans_is_not_the_original(monkeypatch, tmp_path):
    """The match took every shipped define with its value and let others through."""
    sha = sha256_hex((RAW / "raw_sass.cu").read_text(encoding="utf-8").encode("utf-8"))
    extra = _build("v_ndebug", "-127", "127", sha)
    extra["build"]["defines"].append("NDEBUG")
    monkeypatch.setattr(history_ops, "_target_versions", lambda data_dir, name: [
        _apply("v_ndebug_sass", "v_ndebug"), extra, _apply("v_int8_sass", "v_int8"),
        _build("v_int8", "-127", "127", sha)])
    monkeypatch.setattr(reset_ops, "_held", lambda data_dir, v: True)
    cfg = types.SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path))
    assert reset_ops._shipped_states(cfg, "raw_sass", reset_ops._Shipped(RAW)) == ["v_int8_sass"]


def test_an_original_bookmark_that_an_older_reset_put_on_an_int4_build_is_not_taken(monkeypatch, tmp_path):
    """An install the old matching already hit keeps an int4 build bookmarked as the
    original, and _resolve took a held bookmark without the defines check."""
    from lineinfo_split.serve import bookmarks
    sha = sha256_hex((RAW / "raw_sass.cu").read_text(encoding="utf-8").encode("utf-8"))
    monkeypatch.setattr(history_ops, "_target_versions", lambda data_dir, name: [
        _apply("v_int4_sass", "v_int4"), _build("v_int4", "-7", "7", sha),
        _apply("v_int8_sass", "v_int8"), _build("v_int8", "-127", "127", sha)])
    monkeypatch.setattr(reset_ops, "_held", lambda data_dir, v: True)
    marked = []
    monkeypatch.setattr(bookmarks, "original_of", lambda data_dir, name: "v_int4_sass")
    monkeypatch.setattr(bookmarks, "set_original", lambda data_dir, name, st: marked.append(st))
    cfg = types.SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path), actor=None)
    state, label, shipped = reset_ops._resolve(cfg, "raw_sass", "raw_sass", "original")
    assert state == "v_int8_sass" and marked == ["v_int8_sass"] and shipped.dir == RAW


@pytest.fixture
def rebuild(monkeypatch, tmp_path):
    """_rebuild_shipped against stand-in ops that keep a working state, a plan file and a plan ledger
    (serve/plan_versions.py): a recompile or a patch makes a new state, a plan save is recorded against the state in
    force, and is judged only on a state with a cubin (``cubin``), else lands unjudged (plan_files.py); a checkout
    goes back to a state and puts back its newest plan row. The person's plan is the int4 one, saved on v_here.
    ``ops`` lists (op, the plan text the op saw); ``fail`` names an op that refuses (``fail_at``: its nth call)."""
    shipped = (RAW / "quantize_int8.toml").read_text(encoding="utf-8")
    state = types.SimpleNamespace(plan=_int4(shipped), ops=[], fail=None, fail_at=1, shipped=shipped, ws="v_here",
                                  cubin={"v_here"}, ledger=[("v_here", _int4(shipped))], n=0)

    def op(name):
        def run(cfg, body):
            state.ops.append((name, state.plan))
            if name == state.fail and sum(1 for o, _ in state.ops if o == name) == state.fail_at:
                return 409, {"ok": False, "error": f"{name} refused"}
            if name == "plan":
                state.plan = body["source"]
                state.ledger.append((state.ws, body["source"]))
                if state.ws not in state.cubin:
                    return 200, {"ok": True, "broken": True, "eval": "no cubin to read the signature from"}
            if name in ("recompile", "inline_sass"):
                state.n += 1
                state.ws = f"v_{state.n}"
                state.cubin.add(state.ws)
            return 200, {"ok": True}
        return run

    def checkout(cfg, body, **k):
        state.ops.append(("checkout", state.plan))
        state.ws = body["version_id"]
        rows = [text for st, text in state.ledger if st == state.ws]
        if rows:
            state.plan = rows[-1]
        return 200, {"ok": True}
    monkeypatch.setattr(tutorial, "_op", op)
    monkeypatch.setattr(reset_ops, "_plan_file", lambda cfg, name, fn: (state.plan, "toml")
                        if state.plan is not None else None)
    monkeypatch.setattr(reset_ops, "_build_differs", lambda cfg, name, want: False)
    monkeypatch.setattr(reset_ops, "kept_verify", lambda data_dir, name: None)
    monkeypatch.setattr(checkout_ops, "working_state", lambda cfg, name: {"state": state.ws})
    monkeypatch.setattr(checkout_ops, "expect_now", lambda cfg, name, ws=None: None)
    monkeypatch.setattr(checkout_ops, "_op_checkout", checkout)
    monkeypatch.setattr(source_stamps, "lock", lambda cfg, name: contextlib.nullcontext())
    monkeypatch.setattr(source_stamps, "saved_here", lambda path: False)
    monkeypatch.setattr(source_stamps, "written_here", lambda path: False)
    monkeypatch.setattr(source_stamps, "stamps_here", lambda: None)
    monkeypatch.setattr(source_stamps, "unless_saved", lambda name, mine: contextlib.nullcontext(
        types.SimpleNamespace(saved=None)))
    import lineinfo_split.inline_sass_bg as bg
    monkeypatch.setattr(bg, "wait_version_snapshot", lambda *a, **k: True)
    state.cfg = types.SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path))
    return state


def test_the_rebuilt_original_compiles_last_with_the_shipped_plan(rebuild):
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 200 and out["ok"]
    compiled = [plan for name, plan in rebuild.ops if name == "recompile"]
    assert compiled[-1] == rebuild.shipped and rebuild.plan == rebuild.shipped


def test_a_kernel_with_no_cubin_is_built_before_its_shipped_plan_is_judged(rebuild):
    """With no cubin the shipped plan was saved unjudged before any compile, the reset
    answered 409 "nothing changed", and the shipped plan stayed on disk."""
    rebuild.cubin.clear()
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 200 and out["ok"] and rebuild.plan == rebuild.shipped
    assert [name for name, _ in rebuild.ops].count("recompile") == 2


def test_the_shipped_plan_is_never_recorded_against_the_state_the_reset_leaves(rebuild):
    """The shipped plan was saved while the person's state was current, so it became
    that state's newest plan row, and going back to it brought the shipped plan instead of the person's."""
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 200
    assert [text for st, text in rebuild.ledger if st == "v_here"] == [_int4(rebuild.shipped)]


@pytest.mark.parametrize("fail_at", [1, 2])
def test_a_failed_rebuild_puts_the_persons_plan_back(rebuild, fail_at):
    rebuild.fail, rebuild.fail_at = "recompile", fail_at
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 409 and not out["ok"] and out["nothing_changed"]
    assert rebuild.plan == _int4(rebuild.shipped) and rebuild.ws == "v_here"


def test_a_failed_rebuild_says_a_shipped_plan_it_cannot_take_away_stays(rebuild):
    """A kernel with no plan before the reset has none to put back, so the reset must not say nothing changed."""
    rebuild.plan, rebuild.ledger = None, []
    rebuild.fail, rebuild.fail_at = "recompile", 2
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 409 and out["nothing_changed"] is False and "stays" in out["error"]


def test_a_save_between_the_two_compiles_stops_the_reset_instead_of_being_written_over(rebuild, monkeypatch):
    """The second compile had no unless_saved guard, so a watch sync's save that landed while
    the shipped plan was written was overwritten with the shipped source."""
    guards = []

    @contextlib.contextmanager
    def unless_saved(name, mine):
        guard = types.SimpleNamespace(saved=None)
        guards.append(guard)
        yield guard
        if rebuild.ops[-1][0] == "recompile":               # the build inside found the save: it refused
            guard.saved = (409, {"ok": False, "code": "saved_during_build"})
    monkeypatch.setattr(source_stamps, "unless_saved", unless_saved)
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert guards and code == 409 and out["code"] == source_stamps.CODE and out["nothing_changed"] is False


def test_the_state_the_reset_leaves_is_starred_before_its_first_step(rebuild, monkeypatch):
    """A process that died between the compiles left the first build active with the shipped
    plan, and the before-reset star, written only after success, was the one way back."""
    from lineinfo_split.serve import bookmarks
    order = []
    monkeypatch.setattr(bookmarks, "star_before_reset",
                        lambda data_dir, actor, name, state: order.append(("star", state, len(rebuild.ops))))
    rebuild.fail, rebuild.fail_at = "recompile", 2

    real = tutorial._op

    def dying(name):
        run = real(name)
        def go(cfg, body):
            if name == "recompile" and [o for o, _ in rebuild.ops].count("recompile") == 1:
                raise SystemExit("the serve died")
            return run(cfg, body)
        return go
    monkeypatch.setattr(tutorial, "_op", dying)
    with pytest.raises(SystemExit):
        reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"}, actor="ann")
    assert order == [("star", "v_here", 0)]


def test_a_failed_rebuild_with_no_state_before_never_says_nothing_changed(rebuild):
    """With no state to go back to, the first build stayed and the reply said "Nothing
    changed"."""
    rebuild.fail, rebuild.fail_at = "recompile", 2
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, None)
    assert code == 409 and out["nothing_changed"] is False and "stays on the build" in out["error"]


def test_a_build_with_a_leftover_plans_define_is_not_taken_for_the_original(rebuild, monkeypatch):
    """A main plan of a function the source no longer has adds its define to every build, so
    the rebuilt "original" had NDEBUG=1 too, was bookmarked, and the next reset refused it and rebuilt again."""
    from lineinfo_split.serve import import_ops
    monkeypatch.setattr(import_ops, "index_row", lambda data_dir, name: {"build_request": {
        "defines": ["CLIP_LO=-127", "CLIP_HI=127", "WORD_BY_HAND=1", "NDEBUG=1"]}})
    code, out = reset_ops._rebuild_shipped(rebuild.cfg, "raw_sass", RAW, {"state": "v_here"})
    assert code == 409 and out["code"] == "original_defines_differ" and "NDEBUG=1" in out["error"]


@pytest.mark.parametrize("filled", [0, 63, 64])
def test_a_reproduced_state_keeps_its_own_plan_row_over_the_shipped_plans_save(tmp_path, filled):
    """When the person changed only the plan, the first compile reproduces their own build (ids come from content),
    and the shipped plan's save became that build's newest plan row; a full ledger (64 rows) drops its oldest row on
    that save, so the save is found by its row, not by a count."""
    from lineinfo_split.serve import plan_versions
    (tmp_path / "raw_sass").mkdir()
    cfg = types.SimpleNamespace(workdir=str(tmp_path), data_dir=str(tmp_path))
    row = lambda text, state, t: {"sha": plan_versions._sha(text), "for": state, "base": None, "text": text,
                                  "why": "saved", "t": t}
    for i in range(filled):
        plan_versions._append(cfg.workdir, "raw_sass", {"quantize_int8": row(f"older {i}", f"v_{i}", i)})
    plan_versions._append(cfg.workdir, "raw_sass", {"quantize_int8": row("theirs", "v_b", 100)})
    before = plan_versions.ledger(cfg.workdir, "raw_sass")
    plan_versions._append(cfg.workdir, "raw_sass", {"quantize_int8": row("shipped", "v_b", 101)})   # the reset's save
    reset_ops._keep_own_plan_rows(cfg, "raw_sass", before, {"quantize_int8": "shipped"}, keep_out={"v_final"})
    rows = plan_versions.ledger(cfg.workdir, "raw_sass")["quantize_int8"]
    assert plan_versions.plan_of(rows, "v_b")["text"] == "theirs"


def test_the_rebuilt_originals_state_keeps_the_shipped_plan_as_its_newest_row(tmp_path):
    """A person who stood on the original and changed only plan fields that are no defines reproduces the original's
    own state in the first compile; the second compile makes it again, so it is the original, and a later checkout
    of it from history must bring the shipped plan, not the person's."""
    from lineinfo_split.serve import plan_versions
    (tmp_path / "raw_sass").mkdir()
    cfg = types.SimpleNamespace(workdir=str(tmp_path), data_dir=str(tmp_path))
    row = lambda text, t: {"sha": plan_versions._sha(text), "for": "v_orig", "base": None, "text": text,
                           "why": "saved", "t": t}
    plan_versions._append(cfg.workdir, "raw_sass", {"quantize_int8": row("theirs: grid 64", 1)})
    before = plan_versions.ledger(cfg.workdir, "raw_sass")
    plan_versions._append(cfg.workdir, "raw_sass", {"quantize_int8": row("shipped", 2)})
    reset_ops._keep_own_plan_rows(cfg, "raw_sass", before, {"quantize_int8": "shipped"}, keep_out={"v_orig"})
    rows = plan_versions.ledger(cfg.workdir, "raw_sass")["quantize_int8"]
    assert plan_versions.plan_of(rows, "v_orig")["text"] == "shipped"
