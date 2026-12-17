"""A public serve holds each GPU call to its kind's limit (KSCOPE_PUBLIC_GPU_CALL_MAX_S), never above KernelBox's own
deadline, and a call stopped there reads as a short note with the limit on hover. The older KSCOPE_PUBLIC_NCU_MAX_S
still holds a profile where the new setting names none. A private serve, and a visitor's page on their own KernelBox,
sends no deadline. A malformed setting, ktime mode or mark never raises."""
import pytest

from lineinfo_split import public_gpu as pg
from rsi_core.mcp import KboxMcpError

RUN_LIMIT = {"kind": "run", "limit_s": 10.0}


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    monkeypatch.delenv(pg.LIMIT_ENV, raising=False)
    monkeypatch.delenv(pg.OLD_PROFILE_ENV, raising=False)
    monkeypatch.setattr(pg, "_warned", {})
    # KernelBox's capabilities as no boundary has cached them: its default deadline, 120 s
    from lineinfo_split import mcp_bench
    monkeypatch.setattr(mcp_bench, "_cached_caps", lambda: {})
    monkeypatch.setattr(pg._mcp, "relayed", lambda: False)
    monkeypatch.setattr(pg, "_kind_default", [None])


def test_the_setting_names_one_limit_for_every_kind_then_named_kinds():
    got, named = pg._parse("20,sweep=30,run=10")
    assert got["call"] == got["profile"] == got["hang"] == 20.0 and (got["sweep"], got["run"]) == (30.0, 10.0)
    assert named == {"sweep", "run"}
    assert pg._parse("profile=45") == (dict(pg.DEFAULT_LIMITS, profile=45.0), {"profile"})
    # the setting is not clipped here: limit_s holds every kind under KernelBox's own deadline
    assert pg._parse("999")[0]["sweep"] == 999.0
    for bad in ("twenty", "20,nope=3", "0.5", "nan", "inf", "20,run=x"):
        assert pg._parse(bad) is None, bad


def test_a_bad_setting_keeps_the_defaults_and_says_so_once(monkeypatch, capsys):
    monkeypatch.setenv(pg.LIMIT_ENV, "twenty")
    monkeypatch.setattr(pg, "_warned", {})
    assert pg.limits() == pg.DEFAULT_LIMITS and pg.limits() == pg.DEFAULT_LIMITS
    assert capsys.readouterr().err.count(pg.LIMIT_ENV) == 1


def test_the_old_profile_setting_still_holds_a_profile(public, monkeypatch, capsys):
    """KSCOPE_PUBLIC_NCU_MAX_S, the name before LIMIT_ENV, still sets the profile's limit, so a deployment that set it
    keeps it."""
    monkeypatch.setenv(pg.OLD_PROFILE_ENV, "12")
    assert pg.limits() == dict(pg.DEFAULT_LIMITS, profile=12.0)
    assert pg.limit_s("profile") == 12.0 and pg.limit_s("run") == 10.0
    # the new setting wins only where it names the profile; a bare number for every kind does not name it
    monkeypatch.setenv(pg.LIMIT_ENV, "25")
    assert pg.limits()["profile"] == 12.0 and pg.limits()["run"] == 25.0
    monkeypatch.setenv(pg.LIMIT_ENV, "25,profile=18")
    assert pg.limits()["profile"] == 18.0
    # only lower: a bare number holds every kind, so a leftover larger old value cannot raise the profile above it
    monkeypatch.setenv(pg.LIMIT_ENV, "5")
    monkeypatch.setenv(pg.OLD_PROFILE_ENV, "90")
    assert pg.limits() == {k: 5.0 for k in pg.DEFAULT_LIMITS} and pg.limit_s("profile") == 5.0
    # a setting that names other kinds only leaves the profile to the old value, as before
    monkeypatch.setenv(pg.LIMIT_ENV, "sweep=30")
    assert pg.limits()["profile"] == 90.0
    # a bad old value sets nothing and is said once
    monkeypatch.delenv(pg.LIMIT_ENV)
    monkeypatch.setenv(pg.OLD_PROFILE_ENV, "0.5")
    assert pg.limits() == pg.DEFAULT_LIMITS and pg.limits() == pg.DEFAULT_LIMITS
    assert capsys.readouterr().err.count(pg.OLD_PROFILE_ENV) == 1


def test_no_limit_goes_above_kernelboxs_own_deadline(public, monkeypatch):
    """KernelBox refuses a deadline above its own from a caller who is not its admin, so a setting of 200 s must not
    send 200 s where KernelBox holds a call 120 s."""
    from lineinfo_split import mcp_bench
    monkeypatch.setenv(pg.LIMIT_ENV, "200,run=10")
    caps = {}
    monkeypatch.setattr(mcp_bench, "_cached_caps", lambda: caps)
    assert pg.limit_s("sweep") == 120.0 and pg.limit_s("run") == 10.0     # KernelBox's default, its own unknown
    caps["config.gpu_task_timeout_s"] = 300.0
    assert pg.limit_s("sweep") == 200.0
    caps["config.gpu_task_timeout_s"] = 8
    assert pg.limit_s("run") == 8.0 and pg.call_limit([{}]) == {"kind": "run", "limit_s": 8.0}


def test_only_a_public_serve_sends_a_deadline(public, monkeypatch):
    args = {}
    assert pg.held(args) == RUN_LIMIT and args["gpu_task_timeout_s"] == 10.0
    # a run, Perf or Power press is told apart by its items
    assert pg.call_limit([{"benchmark": {"iters": 5}}])["kind"] == "perf"
    assert pg.call_limit([{"benchmark": {"phased": True}}])["kind"] == "power"
    pg.set_kind("profile")
    assert pg.call_limit() == {"kind": "profile", "limit_s": 20.0}
    # a visitor's page that runs on their own KernelBox, then a private serve
    monkeypatch.setattr(pg._mcp, "relayed", lambda: True)
    assert pg.limit_s("run") is None and pg.held({}) is None
    monkeypatch.setattr(pg._mcp, "relayed", lambda: False)
    monkeypatch.setenv("KSCOPE_PUBLIC", "0")
    args = {}
    assert pg.held(args) is None and args == {}
    # a typo refuses the serve rather than leaving it open
    monkeypatch.setenv("KSCOPE_PUBLIC", "yes")
    with pytest.raises(ValueError, match="KSCOPE_PUBLIC"):
        pg.public_switch()


def test_a_malformed_ktime_mode_is_plain_ktime():
    assert pg.kind_of_op("ktime", {"capture_mode": "hang"}) == "hang"
    assert pg.kind_of_op("ktime", {"capture_mode": "probe"}) == "ktime_probe"
    # the mode validator refuses these in words later, so naming the kind must not raise first
    assert pg.kind_of_op("ktime", {"capture_mode": []}) == "ktime"
    assert pg.kind_of_op("ktime", None) == "ktime"
    assert pg.kind_of_op("profile", {}) == "profile" and pg.kind_of_op("run", {}) is None


def test_a_call_stopped_at_its_limit_reads_as_a_note():
    error = KboxMcpError("run", "Evaluation timed out after 10.0 s")
    cut = pg.marked(error, RUN_LIMIT)
    assert cut.code == pg.CUT_CODE and cut.__cause__ is error and pg.marked(cut, RUN_LIMIT) is cut
    fields = pg.cut_in(str(cut))
    assert (fields["short"], fields["limit_kind"], fields["limit_s"]) == (pg.CUT_SHORT, "run", 10.0)
    assert "at most 10 s" in fields["limit_words"] and "Nothing here says the kernel faulted" in fields["limit_words"]
    # a placement wait, a person's own limit and any other failure are not this limit's cut
    for text in ("Evaluation timed out after 10 s waiting for placement",
                 "person_gpu_call_limit: Evaluation timed out after 60 s", "no GPU is free"):
        other = KboxMcpError("run", text)
        assert pg.marked(other, RUN_LIMIT) is other, text
    assert pg.marked(error, None) is error
    # a mark whose number is not one reads as no mark, and raises nothing
    assert pg.cut_in("public_gpu_limit [run 1.2.3 s]: stopped") is None
    assert pg.cut_in(None) is None
