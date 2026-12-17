"""scripts/secret_lint.py, the caller of the kg-check binary's secret judge, against stand-in binaries: an empty,
cut or garbled answer, a failing binary's output, a hung binary, a path with a line separator in it, a replaced
binary and a lone surrogate each end in a refusal or in the binary's records as they were written, never in a pass
or in text the binary wrote on a failure. The real judge is proven by
`--selftest`.

A failing assertion names its case by a label: the texts here are credential-shaped."""
import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "gh" + "p_" + "A1" * 18          # assembled, so this file holds no token-shaped string


@pytest.fixture
def sl(monkeypatch):
    monkeypatch.delenv("KG_CHECK_BIN", raising=False)
    spec = importlib.util.spec_from_file_location("secret_lint_under_test", ROOT / "scripts" / "secret_lint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stand_in(sl, monkeypatch, tmp_path, out=b"", err=b"", rc=0, sleep=0, child=False):
    """A binary that keeps its pid in tmp_path/pid and its stdin in tmp_path/in, waits `sleep` s (or, with `child`,
    for a sleeping child that holds its pipes, whose pid it keeps in tmp_path/child), writes `out` and `err` and
    exits `rc`; the caller's stamp check is passed over, as for a binary that already passed it."""
    (tmp_path / "out").write_bytes(out)
    (tmp_path / "err").write_bytes(err)
    wait = f"sleep 300 &\necho $! > {tmp_path}/child\nwait\n" if child else f"sleep {sleep}\n"
    exe = tmp_path / "stand-in"
    exe.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\ncat > {tmp_path}/in\n{wait}cat {tmp_path}/out\n"
                   f"cat {tmp_path}/err >&2\nexit {rc}\n")
    exe.chmod(0o700)
    monkeypatch.setattr(sl, "binary", lambda: str(exe))


CALLS = {"findings": lambda m: m.findings("x"), "redact": lambda m: m.redact("abc"),
         "safe_path": lambda m: m.safe_path("a/b"), "scan": lambda m: m.scan("/nowhere"),
         "scan_history": lambda m: m.scan_history("/nowhere"), "unnamed_token": lambda m: m._JUDGE.unnamed_token("x")}


@pytest.mark.parametrize("call", sorted(CALLS))
@pytest.mark.parametrize("answer", [b"", b"end", b"end 1\n", b"x\0", b"x\0end 1", b"x\0end 2\n", b"x\0end 1 2 3\n",
                                    b"\xff\0end 1\n"])
def test_an_empty_cut_or_garbled_answer_refuses(sl, monkeypatch, tmp_path, call, answer):
    stand_in(sl, monkeypatch, tmp_path, out=answer)
    with pytest.raises(SystemExit) as e:
        CALLS[call](sl)
    assert "make kg-check" in str(e.value.code), "the refusal names the fix"


def test_a_cut_text_cannot_pass_redact(sl, monkeypatch, tmp_path):
    """The end mark binds the length of the text the binary judged, so a cut one refuses."""
    stand_in(sl, monkeypatch, tmp_path, out=b"end 0 2\n")
    with pytest.raises(SystemExit):
        sl.redact("abc")
    stand_in(sl, monkeypatch, tmp_path, out=b"0 4\0end 1 3\n")       # a span past the end
    with pytest.raises(SystemExit):
        sl.redact("abc")


def test_redact_cuts_the_callers_own_text_and_sends_a_lone_surrogate_as_one_character(sl, monkeypatch, tmp_path):
    text = "a\ud800bcd"
    stand_in(sl, monkeypatch, tmp_path, out=b"1 3\0end 1 5\n")
    got = sl.redact(text)
    assert got == "a<redacted>cd", "the caller cuts its own str at the binary's spans"
    assert (tmp_path / "in").read_bytes() == b"a" + chr(0xF0000).encode() + b"bcd", "one stand-in character"


def test_a_stand_in_never_meets_a_character_the_text_holds(sl, monkeypatch, tmp_path):
    """U+D800 and a U+F0000 the text already holds must not become one character. The stand-ins come from the
    first block the text holds no character of: here the second, since the text holds U+F0000."""
    value = ("Q2z3W4m5R6" + "\ud800\U000f0000") * 2
    stand_in(sl, monkeypatch, tmp_path, out=b"end 0\n")
    sl.findings("curl -u admin:" + value)
    sent = (tmp_path / "in").read_bytes().decode()
    second = sent == "curl -u admin:" + value.replace("\ud800", chr(0xF0800))     # a bool, so a failure prints no text
    assert second, "the second block stands in"
    assert len(set(sent)) == len(set("curl -u admin:" + value)), "every distinct character stays distinct"


def test_a_text_that_holds_every_block_refuses(sl, monkeypatch, tmp_path):
    stand_in(sl, monkeypatch, tmp_path, out=b"end 0\n")
    text = "\ud800" + "".join(chr(b) for b in sl.STANDIN_BLOCKS)
    with pytest.raises(SystemExit) as e:
        sl.findings(text)
    assert e.value.code == sl.NO_STANDIN and not (tmp_path / "in").exists(), "refused before the binary ran"


def test_safe_path_gives_a_lone_surrogate_back(sl, monkeypatch, tmp_path):
    """a path from os.fsdecode comes back naming the same file, as the earlier Python safe_path did."""
    standin = chr(0xF0000 + 0xDCFF - 0xD800)
    stand_in(sl, monkeypatch, tmp_path, out=("a" + standin + "b").encode() + b"\0end 3\n")
    assert sl.safe_path("a\udcffb") == "a\udcffb", "the stand-in is turned back"
    assert (tmp_path / "in").read_bytes() == ("a" + standin + "b").encode(), "the binary saw the stand-in"


@pytest.mark.parametrize("rc", [1, 2, 3, 4, 5, 7, 101])     # 3 to 5 are scan refusals only: on a text call, a failure
def test_a_failing_binarys_stderr_is_never_printed(sl, monkeypatch, tmp_path, rc):
    stand_in(sl, monkeypatch, tmp_path, err=TOKEN.encode() + b"\n", rc=rc)
    with pytest.raises(SystemExit) as e:
        sl.redact("text " + TOKEN)
    message = str(e.value.code)
    leaked, fix = TOKEN in message, "make kg-check" in message      # bools, so a failure prints no message
    assert not leaked and fix, "the status and the fix only"


@pytest.mark.parametrize("call", ["scan", "scan_history"])     # a tree and a history scan
@pytest.mark.parametrize("rc", [3, 4, 5])
def test_a_refusal_is_told_by_its_exit_status_alone_in_the_callers_own_words(sl, monkeypatch, tmp_path, rc, call):
    """a refusal's words on stderr were relayed when they matched a pattern, whose free
    fields a broken binary could fill. Now the status names the kind, and the caller says its own words for it."""
    stand_in(sl, monkeypatch, tmp_path, err=b"secret_lint: git log exited " + TOKEN.encode() + b"\n", rc=rc)
    with pytest.raises(SystemExit) as e:
        CALLS[call](sl)
    own, leaked = e.value.code == sl.REFUSED[rc][1], TOKEN in str(e.value.code)
    assert own and not leaked, "the caller's own words for the kind, and nothing the binary wrote"


def test_a_missing_kg_check_py_is_named(sl, monkeypatch, tmp_path):
    """The refusal for a secret_lint.py with no kg_check.py beside it keeps its words."""
    monkeypatch.setattr(sl, "HERE", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        sl.findings("x")
    assert "there is no kg_check.py beside" in str(e.value.code)


def test_a_malformed_finding_line_refuses_without_printing_it(sl, monkeypatch, tmp_path):
    stand_in(sl, monkeypatch, tmp_path, out=b"one\t" + TOKEN.encode() + b"\0end 1\n")
    with pytest.raises(SystemExit) as e:
        sl.findings("x")
    leaked, named = TOKEN in str(e.value.code), "malformed" in str(e.value.code)
    assert not leaked and named, "the parse error prints none of the answer"


def _gone(pid: int) -> bool:
    """Whether pid has ended (gone, or a zombie its new parent has yet to reap), within five seconds."""
    for _ in range(50):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return True
        if state in ("Z", "X"):
            return True
        time.sleep(0.1)
    return False


def test_a_hung_binary_is_stopped_and_reaped_and_the_call_refuses(sl, monkeypatch, tmp_path):
    """On the caller's own time limit the binary is killed and reaped, and the call ends at once even though a child
    of the stand-in still holds its pipes (the real binary's git children die with it: scan.rs's
    a_git_child_dies_with_the_thread_that_started_it)."""
    stand_in(sl, monkeypatch, tmp_path, out=b"end 0 3\n", child=True)
    monkeypatch.setattr(sl, "TEXT_SECONDS", 1)
    t = time.monotonic()
    try:
        with pytest.raises(SystemExit) as e:
            sl.redact("abc")
        assert time.monotonic() - t < 20 and "no answer in 1 s" in str(e.value.code), "the limit stops it"
        assert _gone(int((tmp_path / "pid").read_text())), "the stand-in is gone"
    finally:
        try:
            os.kill(int((tmp_path / "child").read_text()), signal.SIGKILL)     # the test's own sleeping child
        except (OSError, ValueError):
            pass


def test_records_split_at_their_nul_only(sl, monkeypatch, tmp_path):
    """A path may hold U+2028, a form feed or a newline, which str.splitlines would split; main printed one line."""
    lines = ["note copy.txt:1: GitHub token", "a\x0cb.txt:1: GitHub token", "c\nd.txt:1: GitHub token"]
    stand_in(sl, monkeypatch, tmp_path, out=b"".join(x.encode() + b"\0" for x in lines) + b"end 3\n")
    assert sl.scan("/nowhere") == lines, "each record is one finding"
    stand_in(sl, monkeypatch, tmp_path, out=b"a\nb\0end 3\n")
    assert sl.safe_path("x") == "a\nb", "safe_path keeps a newline of its path"


# ── the real binary() path: kg_check's stamp check, asked at every call ──────────────────────────────────────────
def _kg_check():
    spec = importlib.util.spec_from_file_location("kg_check_for_the_test", ROOT / "scripts" / "kg_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stamped(tmp_path, source: str, secrets: str) -> Path:
    """A stand-in for KG_CHECK_BIN: `source` answers `kg-check source`, `secrets` answers the judge's calls."""
    exe = tmp_path / "kg-check-stand-in"
    exe.write_text(f'#!/bin/sh\nif [ "$1" = source ]; then\n{source}\nfi\ncat > /dev/null\n{secrets}\n')
    exe.chmod(0o700)
    return exe


def test_a_binary_replaced_after_a_good_call_is_refused_at_the_next(sl, monkeypatch, tmp_path, capsys):
    """A replaced binary must not answer unasked. secret_lint asks
    the stamp at every call, so the replacement, though it answers a clean frame, is refused."""
    digest = _kg_check().source_digest()
    exe = _stamped(tmp_path, f"echo {digest}; exit 0", "printf 'end 0\\n'")
    monkeypatch.setenv("KG_CHECK_BIN", str(exe))
    assert sl.findings("x") == [], "the stamped stand-in answers"
    _stamped(tmp_path, "echo " + "0" * 64 + "; exit 0", "printf 'end 0\\n'")
    with pytest.raises(SystemExit) as e:
        sl.findings("x")
    assert e.value.code == 1 and "is stale" in capsys.readouterr().err, "the replacement is refused"


@pytest.mark.parametrize("source", ["printf '%s\\n' \"$T\"; printf '%s\\n' \"$T\" >&2; exit 0",
                                    "printf '%s\\n' \"$T\"; printf '%s\\n' \"$T\" >&2; exit 3",
                                    "printf '%s\\n' \"$H\"; exit 0"])
def test_the_stamp_check_prints_nothing_the_binary_wrote(sl, monkeypatch, tmp_path, capsys, source):
    """A failed or mismatched `source` answer must print neither the binary's stderr or stdout nor a stated
    identity of 64 hex characters, which could be a credential's sha256. Through the real binary()
    path, a stand-in that writes a made-up token on both streams, or the token's sha256, is refused in fixed words,
    in the mismatch branch and in the non-zero branch."""
    exe = _stamped(tmp_path, source, "printf 'end 0\\n'")
    digest = hashlib.sha256(TOKEN.encode()).hexdigest()
    monkeypatch.setenv("KG_CHECK_BIN", str(exe))
    monkeypatch.setenv("T", TOKEN)
    monkeypatch.setenv("H", digest)
    with pytest.raises(SystemExit) as e:
        sl.findings("x")
    out = capsys.readouterr()
    leaked = any(v in s for v in (TOKEN, digest) for s in (out.err, out.out, str(e.value.code)))
    one, fix = e.value.code == 1, "make kg-check" in out.err
    assert one and not leaked and fix, "fixed words only"
