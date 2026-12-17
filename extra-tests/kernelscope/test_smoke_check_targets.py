"""smoke_check has no machine default: a missing target is refused
before any request, naming the flag and the environment variable."""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "studio", "kernelscope", "scripts", "smoke_check.py")
ENVS = ("KSCOPE_URL", "KSCOPE_VIEWER_URL", "KSCOPE_SMOKE_KERNEL",
        "KSCOPE_SMOKE_FUNCTION")


def _smoke():
    spec = importlib.util.spec_from_file_location("_smoke_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def no_env(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)


def test_no_target_is_refused_before_any_request(no_env, monkeypatch, capsys):
    c = _smoke()
    calls = []
    monkeypatch.setattr(c, "_request", lambda *a, **k: calls.append(a))
    assert c.main([]) == c.EXIT_USAGE
    err = capsys.readouterr().err
    for flag, env, _ in c._TARGETS:
        assert f"pass {flag} or set {env}" in err
    assert calls == []


def test_no_host_address_in_the_source():
    # The whole text, comments included: a scan of string literals only would let a machine's address sit in a
    # comment. Loopback is the one address an example may name.
    import re
    src = open(SCRIPT).read()
    assert set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", src)) <= {"127.0.0.1"}


def test_one_missing_target_is_named(no_env, monkeypatch, capsys):
    c = _smoke()
    monkeypatch.setenv("KSCOPE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("KSCOPE_VIEWER_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("KSCOPE_SMOKE_KERNEL", "k")
    assert c.main([]) == c.EXIT_USAGE
    err = capsys.readouterr().err
    assert "pass --function or set KSCOPE_SMOKE_FUNCTION" in err
    assert "--url" not in err


def test_explicit_targets_reach_the_checks(no_env, monkeypatch, capsys):
    c = _smoke()
    seen = []
    monkeypatch.setattr(c, "_CHECKS", [
        ("probe", "probe", lambda: seen.append(
            (c._SERVE_URL, c._VIEWER_URL, c._KERNEL, c._FUNCTION)) or "ok")])
    rc = c.main(["--url", "http://s:1/", "--viewer-url", "http://v:2",
                 "--kernel", "k", "--function", "f"])
    assert rc == 0
    assert seen == [("http://s:1", "http://v:2", "k", "f")]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
