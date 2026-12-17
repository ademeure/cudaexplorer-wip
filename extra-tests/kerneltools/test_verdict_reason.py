"""A verdict that is not verified always says why, in its header and its line, and the starters' image
bake refuses a gallery whose patches end unverified because of the tools."""
import importlib.util
from pathlib import Path
import types

import pytest

from kerneltools.sassedit import verdict
from lineinfo_split.serve import cubin_ref
from lineinfo_split.serve import verdict as serve_verdict

ROOT = Path(__file__).resolve().parents[2]
# what a gallery bake once kept for each starter's patch (apply.py: "verdict store: %s" % e)
BAKE_WHY = ("verdict store: no verifier identity: a loaded module reads knobs env.tsv does not declare: "
            "KG_CUDA_ROOTS_ONLY: nothing recorded")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv(verdict.ENV, str(tmp_path / "verdicts"))
    return tmp_path / "verdicts"


def test_bytes_nobody_recorded_say_so(store):
    v = verdict.lookup(b"a cubin nobody here checked")
    assert v["state"] == "unverified" and "why" not in v
    assert verdict.header(v).endswith("; reason=" + verdict.NO_RECORD)
    assert verdict.describe(v) == verdict.BECAUSE + verdict.NO_RECORD


def test_the_writers_kept_reason_reaches_the_header_and_the_line(store):
    """Starters with no verified record, only the bake's reason, which the header dropped."""
    data = b"a starter's patched cubin"
    verdict.record_why(data, BAKE_WHY)
    v = verdict.lookup(data)
    assert verdict.header(v) == "unverified; sha256=%s; reason=%s" % (verdict.sha256(data), BAKE_WHY)
    assert verdict.describe(v) == verdict.BECAUSE + BAKE_WHY


def test_a_store_reason_stays_the_lookups_own(store):
    v = dict(verdict.lookup(b"bytes verified under other tools"), why="recorded-under-another-identity(env)")
    assert verdict.header(v).endswith("; why=recorded-under-another-identity(env)")
    assert "reason=" not in verdict.header(v)
    assert verdict.describe(v) == "unverified (verified under other tools or settings)"
    full = dict(v, why="the session's verification store is full")
    assert verdict.describe(full) == "unverified (the session's verification store is full)"


def test_a_long_reason_is_cut_and_a_header_stays_printable_ascii(store):
    data = b"bytes with a long reason"
    verdict.record_why(data, "a reason — " + "x" * 1000)
    h = verdict.header(verdict.lookup(data))
    assert all(" " <= c <= "~" for c in h)
    assert len(verdict.describe(verdict.lookup(data))) == len(verdict.BECAUSE) + verdict.REASON_MAX


def test_the_serve_still_tells_a_store_that_holds_nothing(store):
    """KernelScope's readers of the line: an empty store lets the kernel's own store decide
    (serve/verdict.py _missing), and an inline build it holds nothing about is floor-checked
    (cubin_ref._store_holds_nothing); a store reason keeps either from reading so."""
    v = verdict.lookup(b"nothing recorded")
    plain = {**v, "line": verdict.describe(v), "header": verdict.header(v)}
    assert serve_verdict._missing(plain) and cubin_ref._store_holds_nothing(plain)
    other = dict(v, why="recorded-under-another-identity(env)")
    other = {**other, "line": verdict.describe(other), "header": verdict.header(other)}
    assert not serve_verdict._missing(other) and not cubin_ref._store_holds_nothing(other)
    assert other["line"] == serve_verdict.OTHER_TOOLS_LINE
    failed = {"state": "unverified", "line": "unverified (verdict store: disk full)", "header": "unverified"}
    assert not serve_verdict._missing(failed) and not cubin_ref._store_holds_nothing(failed)
    # a full store holds nothing about the bytes: the kernel's own store still decides, as before the
    # line said why
    full = dict(v, why="the session's verification store is full")
    full = {**full, "line": verdict.describe(full), "header": verdict.header(full)}
    assert serve_verdict._missing(full) and not cubin_ref._store_holds_nothing(full)
    assert serve_verdict.plain_unverified_line("unverified")      # an older serve's line


def test_the_page_tells_a_plain_line_as_the_serve_does():
    js = (ROOT / "studio/kernelscope/webui/outputpane_insass.js").read_text()
    assert 'String(line).startsWith("unverified, because ")' in js
    assert verdict.BECAUSE == "unverified, because "


def test_a_failed_store_says_so_in_every_fallback_header(store, monkeypatch):
    """Where the store or libidwalk fails, the header says so, not NO_RECORD or nothing."""
    import kerneltools.sassedit as se
    from kernelbox import remote_run
    from kernelbox.climb import build

    def broken(data_or_sha):
        raise OSError("disk full")
    monkeypatch.setattr(se, "cubin_verdict", broken)
    assert "; why=verdict store: disk full" in serve_verdict.cubin_verdict(b"bytes")["header"]
    assert "; why=verdict store: disk full" in remote_run.schedule_verdict(b"bytes")["header"]
    built = types.SimpleNamespace(cubin=b"bytes", sha256=verdict.sha256(b"bytes"), verdict=None)
    build.judge(built, "", None)
    assert built.verdict["header"].endswith("; why=verdict store: disk full")
    assert verdict.NO_RECORD not in built.verdict["header"]


# ---- the image's gallery bake (scripts/install_examples.py) ----

CUBIN = ROOT / "studio/kernelbox/python/kernelbox/stress/noise_sm_120a.cubin"


def _install_examples():
    spec = importlib.util.spec_from_file_location("install_examples", ROOT / "scripts/install_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VID = "v_" + "a" * 24


@pytest.fixture
def gallery(tmp_path, monkeypatch, store):
    """One starter, demo, whose active inline SASS patch p1 is CUBIN (its version's lineage as a real bake writes
    it), in a store faked down to what the bake's check reads. ``gallery.expected`` lists the starters the
    manifest patches on the arch, ``gallery.patches`` each one's patch records, and ``gallery.kernel()`` is a
    context in which the verdict store is demo's own, as in the studio."""
    from lineinfo_split import items, patch_stack, product_cache, starting_kernels, versions
    work = tmp_path / "work"
    (work / "demo" / product_cache.DIRNAME).mkdir(parents=True)
    lineage = {"kind": "inline-sass", "cubin_derived": True}
    doc = {"kernel": "demo", "meta": {"id": VID, "label": "demo p1", "lineage": lineage}}
    monkeypatch.setattr(items, "list_items", lambda data, kind: [doc] if kind == versions.KIND else [])
    monkeypatch.setattr(versions, "resource_path", lambda data, desc, key: str(CUBIN))
    g = types.SimpleNamespace(expected=["demo"], patches={"demo": {"stack": [1], "patches": {"1": {"id": 1}}}},
                              versions={"demo": VID})
    monkeypatch.setattr(starting_kernels, "patched_starters", lambda arch: list(g.expected))
    monkeypatch.setattr(patch_stack, "_load_patches", lambda work, name: g.patches.get(name, {}))
    monkeypatch.setattr(patch_stack, "working_state", lambda data, work, name: (
        {"patch": 1, "patch_version": g.versions.get(name)} if name in g.patches else {"patch": 0}))
    data = str(tmp_path / "data")
    g.kernel = lambda: product_cache.scope(data, str(work), "demo")
    g.judge = lambda: _install_examples().starters_unverified_by_tools(data, str(work), "sm_120a")
    return g


def test_a_deferred_check_that_loses_its_identity_says_so_and_stops_the_image(gallery, monkeypatch):
    """The apply staged its verdict under an identity, the deferred check passed, and its
    record then found none. The bytes kept the apply's "still running", which the bake's scan of reasons for
    NO_IDENTITY passed over, and a person read only that the check may still run."""
    from kerneltools.sassedit import apply
    data = CUBIN.read_bytes()
    staged = {"sha256": verdict.sha256(data), "arch": "sm_120a", "identity": {"trees": "then"}}
    monkeypatch.setattr(verdict, "current_identity", lambda arch, capture=False: None)
    with gallery.kernel():
        verdict.record_write(data, tool="apply-project")
        verdict.record_why(data, verdict.DEFERRED_WHY)          # what the apply kept
        _, [(kernel, label, why)] = gallery.judge()                 # caught even so, naming the wait
        assert why.startswith(verdict.DEFERRED_WHY) and "VERIFY_JOIN_S, 120 s" in why
        state, why = apply._settle_staged_verdict(staged, data)
        assert state == "unverified" and verdict.NO_IDENTITY in why
        v = verdict.lookup(data)
        assert verdict.describe(v) == verdict.BECAUSE + why and verdict.header(v).endswith("; reason=" + why)
    assert gallery.judge() == (1, [("demo", "demo p1", why)])


def test_a_refusal_that_a_later_record_overtook_does_not_stop_the_image(gallery):
    """The bake judges each starter's final state, so a refusal kept before the same bytes
    were recorded verified no longer counts."""
    data = CUBIN.read_bytes()
    with gallery.kernel():
        verdict.record_why(data, BAKE_WHY)
        assert gallery.judge() == (1, [("demo", "demo p1", BAKE_WHY)])
        verdict.record_compiled(data, arch="sm_120a")
        assert verdict.lookup(data)["state"] == "verified"
    assert gallery.judge() == (1, [])


@pytest.mark.parametrize("own", [
    lambda data: verdict.record_write(data, kinds=["raw_words"], tool="apply-project"),
    lambda data: verdict.record_why(data, "rows outside nvidia_mimicry's fill (mode exact)", "schedule"),
    lambda data: verdict.record_why(data, "a check was relaxed: inline SASS force", "relaxed"),
])
def test_a_starter_unverified_for_its_own_reason_passes(gallery, own):
    with gallery.kernel():
        own(CUBIN.read_bytes())
    assert gallery.judge() == (1, [])


def test_a_patch_with_no_record_at_all_stops_the_image(gallery):
    """A starter's patch always leaves the apply's record, so none means the records went missing."""
    assert gallery.judge() == (1, [("demo", "demo p1", verdict.NO_RECORD)])


def test_a_starter_whose_patch_left_no_version_stops_the_image(gallery):
    """The guard enumerated versions only, so a starter whose patch was never frozen into
    one (a snapshot that failed, leaving only a version_warning) was invisible while another starter's
    patch version passed. It now starts from the starters the manifest patches on the arch."""
    with gallery.kernel():
        verdict.record_compiled(CUBIN.read_bytes(), arch="sm_120a")     # demo's patch is fine
    assert gallery.judge() == (1, [])
    gallery.expected.append("other")                                     # built, but no patch is active
    assert gallery.judge() == (1, [("other", "no patch", "it ends with no SASS patch: its build failed or "
                                    "applied none (the messages above say why)")])
    gallery.patches["other"] = {"stack": [1], "patches": {"1": {
        "id": 1, "version_warning": "immutable inline-sass snapshot failed: OSError: disk full"}}}
    assert gallery.judge()[1] == [("other", "p1", "its patch's version was not frozen: immutable inline-sass "
                                   "snapshot failed: OSError: disk full")]
    gallery.patches["other"]["patches"]["1"].pop("version_warning")
    gallery.versions["other"] = "v_" + "b" * 24
    assert gallery.judge()[1] == [("other", "p1", "its active patch has no version in the store")]


def test_a_redump_that_cannot_be_read_again_keeps_its_reason(store, tmp_path):
    """Verify-applied's checks passed, then the redump's manifest could not be reopened;
    nothing was recorded and the bytes kept the apply's "still running"."""
    from kerneltools.sassedit import apply
    data = CUBIN.read_bytes()
    verdict.record_why(data, verdict.DEFERRED_WHY)
    staged = {"sha256": verdict.sha256(data), "arch": "sm_120a", "identity": {"trees": "then"}}
    state, why = apply._verdict_after_checks(staged, tmp_path / "no-redump", data)
    assert state == "unverified" and why.startswith("verdict store: nothing recorded, because the redump could "
                                                    "not be read again (FileNotFoundError")
    v = verdict.lookup(data)
    assert verdict.describe(v) == verdict.BECAUSE + why and verdict.tools_reason(v) == why


@pytest.mark.parametrize("why, own", [
    ("--force", True),
    ("--sched-force-unproven", True),
    ("--set-regcount mykernel=32 is not a raise over the input", True),
    ("sass_reschedule's output is never recorded verified (only a compile or a KernelBox apply-project edit "
     "is); its own schedule check is in `schedule`", True),
    ("mykernel declares 32 registers, fewer than every verified parent of its words (or their records keep "
     "no register count)", False),
    ("the output was not built by apply-project", False),
    ("no oracle gate and redump both on these bytes (--oracle-gate)", False),
])
def test_each_deliberate_reason_is_on_its_side(store, why, own):
    """An edit's own flag or tool is the bytes' own reason, as
    the writer keeps it (apply._why_hint); a judgement call stops the image."""
    from kerneltools.sassedit import apply
    data = b"bytes kept with: " + why.encode()
    verdict.record_why(data, why, apply._why_hint(why))
    assert (verdict.tools_reason(verdict.lookup(data)) is None) == own
    verdict.record_why(data, why)                   # kept with no hint, as an older writer or service.py does
    assert (verdict.tools_reason(verdict.lookup(data)) is None) == own


def test_a_full_store_says_it_is_full(store):
    """The store-full reason, not the generic unreadable record."""
    store.mkdir(parents=True, exist_ok=True)
    (store / ".full").write_text("")
    assert verdict.tools_reason(verdict.lookup(b"bytes")) == "the session's verification store is full"


def test_a_tools_failure_wins_over_kinds_carried_from_an_input(store):
    """Kinds carried from an input yield to a verified record of these bytes,
    so a record the tools failed to write cost the verdict; kinds of the bytes' own record block it anyway."""
    lost = "verdict store: the verifier changed since the schedule was judged: nothing recorded"
    source, edited, raw = b"an input with raw words", b"bytes edited from it", b"bytes with raw words"
    verdict.record_write(source, kinds=["raw_words"], tool="apply")
    verdict.record_write(edited, inputs=[source], tool="apply-project")
    verdict.record_why(edited, lost)
    v = verdict.lookup(edited)
    assert v["kinds"] == ["raw_words"] and verdict.tools_reason(v) == lost
    verdict.record_write(raw, kinds=["raw_words"], tool="apply-project")
    verdict.record_why(raw, lost)
    assert verdict.tools_reason(verdict.lookup(raw)) is None
