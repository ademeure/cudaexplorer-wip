"""The repository lints (scripts/kg_check.py LINTS), as tests: each one's self-test, then the tree.

The secret lint needs the kg-check binary (`make kg-check`), so its tests skip without a current build. The
privacy scan reads the private word file when there is one (.local/private-words), so a contributor who keeps
one gets the same check here as from `make lint`.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable

LINTS = [
    ("secret_lint_selftest", [PY, "scripts/secret_lint.py", "--selftest"]),
    ("secret_lint", [PY, "scripts/secret_lint.py"]),
    ("privacy_scan", [PY, "scripts/privacy_scan.py"]),
    ("workflow_lint_selftest", [PY, "scripts/workflow_lint.py", "--selftest"]),
    ("workflow_lint", [PY, "scripts/workflow_lint.py"]),
    ("vendor_manifest_selftest", [PY, "scripts/vendor_manifest_lint.py", "--selftest"]),
    ("vendor_manifest", [PY, "scripts/vendor_manifest_lint.py"]),
    ("tracked_ignored_selftest", [PY, "scripts/tracked_ignored_check.py", "--selftest"]),
    ("tracked_ignored", [PY, "scripts/tracked_ignored_check.py"]),
    ("atomic_writer_selftest", [PY, "scripts/atomic_writer_lint.py", "--selftest"]),
    ("atomic_writer", [PY, "scripts/atomic_writer_lint.py"]),
    ("mp_lint_selftest", [PY, "scripts/mp_start_method_lint.py", "--selftest"]),
    ("mp_lint", [PY, "scripts/mp_start_method_lint.py"]),
    ("tree_scan_selftest", [PY, "scripts/tree_scan_lint.py", "--selftest"]),
    ("tree_scan", [PY, "scripts/tree_scan_lint.py"]),
    ("python_floor", [PY, "scripts/python_floor.py"]),
    ("docs_check", [PY, "scripts/docs.py", "check"]),
]


def judge_is_built() -> bool:
    """Whether the kg-check binary the secret lint runs is built from the crate's sources now."""
    r = subprocess.run([PY, "scripts/kg_check.py", "--check"], cwd=ROOT, capture_output=True)
    return r.returncode == 0


@pytest.mark.tree_scan
@pytest.mark.parametrize("name, argv", [pytest.param(n, a, id=n) for n, a in LINTS])
def test_lint(name, argv):
    if name.startswith("secret_lint") and not judge_is_built():
        pytest.skip("the secret lint needs a current kg-check binary: make kg-check")
    # no person's git config or excludes either (tracked_ignored reads git's ignore rules)
    env = {k: v for k, v in os.environ.items() if k != "XDG_CONFIG_HOME"}
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=600,
                       env=dict(env, GIT_CONFIG_GLOBAL=os.devnull))
    assert r.returncode == 0, f"{' '.join(argv[1:])} exited {r.returncode}\n{(r.stdout + r.stderr)[-6000:]}"


def test_privacy_scan_finds_each_kind_and_never_prints_the_value(tmp_path):
    """A planted home path, address and private word are each a finding, printed by kind and count alone."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan
    words = tmp_path / "words"
    words.write_text("machine zorkbox\nperson Quuxley\nlogin qx9user\n")
    words.chmod(0o600)
    patterns = privacy_scan.patterns_for(privacy_scan.read_words(words))
    # assembled, so that this file holds no value the scan of the tree would find
    text = ("ssh zorkbox2 && cd /" + "home/qx9user/x\nwritten by Quuxley, mail q.x" + "@corp.io\n"
            "Copyright 2026 Quuxley\nplaceholders: /home/user, a@example.com, git@github.com:org/repo.git\n")
    assert privacy_scan.hits(text, patterns) == {"home path": 1, "e-mail address": 1, "machine name": 1,
                                                 PERSON_KIND: 1, "login name": 1}
    words.chmod(0o644)
    with pytest.raises(PermissionError):
        privacy_scan.read_words(words)


PERSON_KIND = "person's name"


def test_privacy_scan_finds_modal_ids_and_board_uuids_in_files_and_archives(tmp_path):
    """A Modal call or container id and a whole GPU UUID are findings, in a file and in an archive's member, while a
    made-up UUID is not."""
    import io
    import lzma
    import tarfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan
    patterns = privacy_scan.patterns_for({})
    # assembled, so that this file holds no value the scan of the tree would find
    call, box = "fc-" + "01ABCDEFGHJKMNPQRSTVWXYZ01", "ta-" + "01ABCDEFGHJKMNPQRSTVWXYZ02"
    board, fake = "GPU-" + "9f3e2a1b-77c4-4a2e-9d0f-3b5c6d7e8f90", "GPU-1234abcd-0000-0000-0000-000000000000"
    text = f'{{"modal_function_call_id": "{call}", "container": {{"id": "{box}"}}, "uuid": "{board}", "x": "{fake}"}}'
    assert privacy_scan.hits(text, patterns) == {"Modal object id": 2, "GPU UUID": 1}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        ti = tarfile.TarInfo("a/doc.json")
        ti.size = len(text)
        tf.addfile(ti, io.BytesIO(text.encode()))
    assert list(privacy_scan.archive_texts(io.BytesIO(lzma.compress(buf.getvalue())))) == [text]


def test_privacy_scan_refuses_an_archive_it_cannot_read_whole(monkeypatch):
    """An archive that does not unpack, and one past the scan's limits, are findings rather than clean archives."""
    import io
    import lzma
    import tarfile
    import pytest
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan

    def archive(*sizes):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for i, n in enumerate(sizes):
                ti = tarfile.TarInfo(f"m{i}.txt")
                ti.size = n
                tf.addfile(ti, io.BytesIO(b"x" * n))
        return lzma.compress(buf.getvalue())

    def refused(data):
        with pytest.raises(privacy_scan.ArchiveRefused) as e:
            list(privacy_scan.archive_texts(io.BytesIO(data)))
        return str(e.value)

    good = archive(10, 20)
    assert len(list(privacy_scan.archive_texts(io.BytesIO(good)))) == 2
    assert refused(good[: len(good) // 2]) == privacy_scan.UNREADABLE          # cut short
    assert refused(b"not an archive") == privacy_scan.UNREADABLE
    monkeypatch.setattr(privacy_scan, "ARCHIVE_MEMBER_MAX", 15)
    assert refused(good) == privacy_scan.TOO_LARGE                               # its 20-byte member
    monkeypatch.setattr(privacy_scan, "ARCHIVE_MEMBER_MAX", 64)
    monkeypatch.setattr(privacy_scan, "ARCHIVE_TOTAL_MAX", 25)
    assert refused(good) == privacy_scan.TOO_LARGE                               # 30 bytes in all
    monkeypatch.setattr(privacy_scan, "ARCHIVE_TOTAL_MAX", 1 << 20)
    monkeypatch.setattr(privacy_scan, "ARCHIVE_MEMBERS_MAX", 1)
    assert refused(good) == privacy_scan.TOO_LARGE                               # two members


def test_privacy_scan_finds_reviewer_credits_and_tracker_numbers_but_not_cycle_counts():
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan
    patterns = privacy_scan.patterns_for({})
    # assembled, so that this file holds no value the scan of the tree would find
    text = ("# a drain must not remove it (Co" + "dex r2)\n# Op" + "us review: a flag\n"
            "msg = 'cannot be proven safe (" + "#5908)'\n// Iss" + "ue 6465: a floor\n"
            "peer done 2090, issue 1600 cycles; the #1 rule; colour #1234ab; `codex exec` reads it\n")
    assert privacy_scan.hits(text, patterns) == {"reviewer attribution": 2, "tracker number": 2}


def test_privacy_scan_reads_every_xz_stream_of_an_archive_and_refuses_a_cut_or_padded_one():
    """An archive compressed as several XZ streams is read whole (tarfile's "r|xz" stopped after the first, so a
    later member went unread); a cut last stream and bytes after the last stream that begin none are findings, even
    when tar's end marker was read before them."""
    import io
    import lzma
    import tarfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in ("one", "two"):
            ti = tarfile.TarInfo(name)
            ti.size = 3
            tf.addfile(ti, io.BytesIO(b"abc"))
    raw = buf.getvalue()
    split = lzma.compress(raw[:1024]) + lzma.compress(raw[1024:])
    assert len(list(privacy_scan.archive_texts(io.BytesIO(split)))) == 2
    good = lzma.compress(raw)
    assert len(list(privacy_scan.archive_texts(io.BytesIO(good + b"\0" * 8)))) == 2      # XZ stream padding
    for bad in (good[:-20], good + b"not xz at all"):
        with pytest.raises(privacy_scan.ArchiveRefused):
            list(privacy_scan.archive_texts(io.BytesIO(bad)))


def test_privacy_scan_finds_review_rounds_named_without_a_reviewer_and_not_other_rounds():
    sys.path.insert(0, str(ROOT / "scripts"))
    import privacy_scan
    pattern = privacy_scan.patterns_for({})["reviewer attribution"]
    # assembled, so that this file holds no value the scan of the tree would find
    co, op, rd = "Co" + "dex", "Op" + "us", "Ro" + "und"
    for text in (f"{rd} 2 ({co} A9): x", f"{rd} two, finding 8: x", f"({co} second-{rd.lower()} review finding 12)",
                 f"({rd.lower()}-two review, finding 7)", f"{rd} 2 of the reviews", f"({op}, {rd.lower()} 2)",
                 f"the third-{rd.lower()} fix", f"a comment ({rd.lower()} two)"):
        assert pattern.search(text), text
    for text in ("a round trip", "round-robin", "round to nearest", "two rounds of", "the laws (round 3)",
                 "benchmark (round 0)", "`codex exec` reads it"):
        assert not pattern.search(text), text
