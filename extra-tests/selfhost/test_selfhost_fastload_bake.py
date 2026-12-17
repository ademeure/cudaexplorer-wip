"""A release's fast-load bake (kernelgod.py bake_fastload and `cudaexplorer bake-fastload`, installer.py bake_fastload):
it runs the release's selfhost/fastload_bake.py with the release's own Python and child_env, at the lowest
priority, only in a scope capped at FASTLOAD_BAKE_MEMORY, under `timeout` inside that scope at FASTLOAD_BAKE_S, and
says one line, how long it took or why it failed. A bake that fails, hangs or cannot start never stops an install or
an update; only `cudaexplorer update --bake-only` stops on one. The release's Python here is a shell standing in for
it, so the bake is a shell script and no scheduler runs, and systemd-run and systemctl are stand-ins too: the scope's
runs what follows its `--` in place, and systemctl notes what it was asked."""
import os
import re
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "studio/cloud/selfhost"), str(HERE.parents[1] / "studio/cloud")]
import installer  # noqa: E402
import kernelgod  # noqa: E402

FAILED = "cudaexplorer: fast-load bake FAILED (paid at run time instead): "


@pytest.fixture()
def kg(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    (tmp_path / "kg").mkdir()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "systemd-run").write_text(f'#!/bin/sh\necho "run $*" >> {tmp_path / "said"}\n'
                                      'while [ "$1" != -- ]; do shift; done\nshift\nexec "$@"\n')
    (bin_ / "systemctl").write_text(f'#!/bin/sh\necho "ctl $*" >> {tmp_path / "said"}\n')
    for f in (bin_ / "systemd-run", bin_ / "systemctl"):
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    # memory_cap's own probe runs `true` in a scope, which the stand-in does
    monkeypatch.setattr(kernelgod, "lowest_priority", lambda: [])
    return tmp_path / "kg"


def release(kg: Path, bake: "str | None", name: str = "r1") -> Path:
    """KG_HOME/releases/NAME, whose Python is a stand-in that runs its script with sh, and whose bake script is
    ``bake`` (shell; None for a release without one)."""
    root = kg / "releases" / name
    (root / "venv/bin").mkdir(parents=True)
    (root / "venv/bin/python").write_text('#!/bin/sh\nexec /bin/sh "$@"\n')
    (root / "venv/bin/python").chmod(0o755)
    (root / "sched").mkdir()
    if bake is not None:
        script = root / kernelgod.FASTLOAD_BAKE_SCRIPT
        script.parent.mkdir(parents=True)
        script.write_text(bake)
    return root


def test_a_bake_runs_the_releases_script_with_its_environment_and_says_how_long(kg, tmp_path, capsys):
    seen = tmp_path / "seen"
    root = release(kg, f'printf "%s\\n" "$0" "$@" "$SASS_SCHED_DATA" "$KG_REPO" > {seen}\n'
                       'echo "fastload_bake: sm_90a\'s tables in 0.1 s"\n')
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is True
    out = capsys.readouterr().out
    assert re.fullmatch(r"cudaexplorer: fast-load bake: \d+\.\d s \(sm_90a\)\n", out), out
    assert seen.read_text().splitlines() == [str(root / kernelgod.FASTLOAD_BAKE_SCRIPT), installer.CPU_ARCH,
                                             str(root / "sched"), str(root / "repo")]
    # its own lines go to its log, after a line that names the bake
    log = (kg / "logs" / kernelgod.FASTLOAD_BAKE_LOG).read_text().splitlines()
    assert log[0].startswith(f"--- the fast-load bake of {root} for sm_90a")
    assert log[1:] == ["fastload_bake: sm_90a's tables in 0.1 s"]


def test_a_gpu_install_bakes_for_its_arch(kg, tmp_path, capsys):
    seen = tmp_path / "seen"
    root = release(kg, f'echo "$1" > {seen}\n')
    assert kernelgod.bake_fastload(root, {"cpu_only": False, "arch": "sm_120a"}) is True
    assert seen.read_text() == "sm_120a\n" and "(sm_120a)" in capsys.readouterr().out


def test_where_visitors_build_a_second_bake_fills_the_guests_folder_and_leaves_it_read_only(
        kg, tmp_path, monkeypatch, capsys):
    """Where the preview's visitors build (previews_build), a finished bake goes on to the guests' scheduler folder
    (kernelgod.py:bake_guest_sched): the same script in a scope of its own, for every arch a guest may build inline
    SASS for and the box's own, with SASS_SCHED_FASTLOAD_DIR naming <release>/guest_sched. Then its lock files are
    removed, so that a later bake of the folder can make its own (a read-only one would stop it), its other files are
    made 0444, the answer stores among them, which this release's guests read, and the folder 0555, which tells the
    guest serve that it is complete (KernelScope's serve/guest_sched.py)."""
    from lineinfo_split.serve import guest_sched
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    seen = tmp_path / "seen"
    root = release(kg, f'echo "$* into ${{SASS_SCHED_FASTLOAD_DIR:-the bundle}}" >> {seen}\n'
                       'if [ -n "$SASS_SCHED_FASTLOAD_DIR" ]; then cd "$SASS_SCHED_FASTLOAD_DIR"\n'
                       'echo built > t.pkl; echo "[]" > rowrw-a.jsonl; : > .rowrw-ev.lock; : > .sweep.lock; fi\n')
    folder, guests = root / guest_sched.FOLDER, " ".join(guest_sched.GUEST_ARCHES)
    try:
        assert kernelgod.bake_fastload(root, {"cpu_only": False, "arch": "sm_80"}) is True
        assert seen.read_text().splitlines() == ["sm_80 into the bundle", f"{guests} sm_80 into {folder}"]
        assert stat.S_IMODE(folder.stat().st_mode) == 0o555
        assert sorted(p.name for p in folder.iterdir()) == ["rowrw-a.jsonl", "t.pkl"]
        assert {stat.S_IMODE(p.stat().st_mode) for p in folder.iterdir()} == {0o444}
        out = capsys.readouterr().out.splitlines()
        assert re.fullmatch(r"cudaexplorer: fast-load bake: \d+\.\d s \(sm_80\)", out[0]), out
        assert re.fullmatch(r"cudaexplorer: guests' scheduler bake: \d+\.\d s \(" + guests.replace(" ", ", ")
                            + r", sm_80\)", out[1]), out
        log = (kg / "logs" / kernelgod.FASTLOAD_BAKE_LOG).read_text()
        assert f"--- the fast-load bake of {root} for {guests} sm_80 into {folder}, " in log, log
    finally:
        folder.chmod(0o755)                     # so that tmp_path can be removed


def test_both_self_host_bakes_run_warm_on_the_python_scheduler(tmp_path, monkeypatch):
    """fastload_bake.py runs each warm.py step with SASS_SCHED_RS=0, both the release's own bake and the guests'
    (into a folder of its own), because a self-host install reaches the scheduler only through the loader, which
    hands out Python's, and leaves the caller's environment as it was."""
    import fastload_bake
    seen = tmp_path / "seen"
    warm = tmp_path / "warm.py"
    warm.write_text(f"import os\nopen({str(seen)!r}, 'a').write(repr(os.environ.get('SASS_SCHED_RS')) + '\\n')\n")
    monkeypatch.setattr(fastload_bake, "WARM", str(warm))
    monkeypatch.setattr(fastload_bake, "fleet_archs", lambda: [])
    monkeypatch.delenv("SASS_SCHED_RS", raising=False)
    monkeypatch.delenv("SASS_SCHED_FASTLOAD_DIR", raising=False)
    assert fastload_bake.main(["sm_90a"]) == 0
    assert seen.read_text().splitlines() == ["'0'"] * 3
    seen.unlink()
    monkeypatch.setenv("SASS_SCHED_FASTLOAD_DIR", str(tmp_path / "guest_sched"))
    assert fastload_bake.main(["sm_90a"]) == 0
    assert seen.read_text().splitlines() == ["'0'"] * 3
    assert "SASS_SCHED_RS" not in os.environ


def test_a_failed_release_bake_still_leaves_the_guests_their_folder(kg, monkeypatch, capsys):
    """The guests' folder bakes on its own, so a release bake that fails still goes on to the guests' bake, and the
    command still reports the release's own bake as failed."""
    from lineinfo_split.serve import guest_sched
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    root = release(kg, 'if [ -z "$SASS_SCHED_FASTLOAD_DIR" ]; then\n'
                       'echo "fastload_bake: sm_90a\'s tables FAILED: warm.py sm_90a exited 1"; exit 1; fi\n'
                       'echo built > "$SASS_SCHED_FASTLOAD_DIR/t.pkl"\n')
    folder = root / guest_sched.FOLDER
    try:
        assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith(FAILED + "fastload_bake: sm_90a's tables FAILED"), out
        assert out[1].startswith("cudaexplorer: guests' scheduler bake: "), out
        assert stat.S_IMODE(folder.stat().st_mode) == 0o555
    finally:
        folder.chmod(0o755)                     # so that tmp_path can be removed


def test_a_failed_guests_bake_leaves_the_folder_writable_and_the_release_baked(kg, monkeypatch, capsys):
    """A guests' bake that fails leaves its folder writable, so the guest serve reads the bundle's own _fastload, as
    it did before the folder existed, and refuses a guest's inline SASS for another arch at once. It says why, and the
    release's own bake still counts as finished, because the release serves people without the folder."""
    from lineinfo_split.serve import guest_sched
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    root = release(kg, 'if [ -n "$SASS_SCHED_FASTLOAD_DIR" ]; then\n'
                       'echo "fastload_bake: the check FAILED"; exit 1; fi\n')
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is True
    assert stat.S_IMODE((root / guest_sched.FOLDER).stat().st_mode) == 0o755
    out = capsys.readouterr().out
    assert ("cudaexplorer: guests' scheduler bake FAILED (a guest's inline SASS for another arch is refused): "
            "fastload_bake: the check FAILED (exit 1; its lines are in ") in out, out


def test_the_guests_bake_gets_only_what_the_releases_own_bake_left_of_its_bound(kg, tmp_path, monkeypatch, capsys):
    """Both bakes together stay within FASTLOAD_BAKE_S, the one bound that every caller of `cudaexplorer bake-fastload`
    allows for it, an older release's installer that runs this release's command and an operator's update scripts
    included: the guests' bake runs under `timeout` at what the release's own bake left, and does not run at all when
    that is under a second, which says so and leaves the folder writable."""
    from lineinfo_split.serve import guest_sched
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    root = release(kg, 'if [ -z "$SASS_SCHED_FASTLOAD_DIR" ]; then sleep 1; fi\n')
    monkeypatch.setattr(kernelgod, "FASTLOAD_BAKE_S", 5)
    try:
        assert kernelgod.bake_fastload(root, {"cpu_only": True}) is True
    finally:
        (root / guest_sched.FOLDER).chmod(0o755)
    scopes = [line for line in (tmp_path / "said").read_text().splitlines()
              if "--unit=kernelgod-fastload-bake-" in line]
    own, guests = (int(re.search(r" timeout -k \d+ (\d+) ", line).group(1)) for line in scopes)
    assert own == 5 and 1 <= guests <= 3, scopes          # the own bake took at least its second of sleep
    assert "cudaexplorer: guests' scheduler bake: " in capsys.readouterr().out

    monkeypatch.setattr(kernelgod, "FASTLOAD_BAKE_S", 1)
    monkeypatch.setattr(kernelgod, "run_fastload_bake", lambda *a, **k: time.sleep(1.1))
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is True
    assert stat.S_IMODE((root / guest_sched.FOLDER).stat().st_mode) == 0o755
    assert ("cudaexplorer: guests' scheduler bake FAILED (a guest's inline SASS for another arch is refused): the "
            "release's own bake left 0 s of its 1 s\n") in capsys.readouterr().out


def test_a_failed_bake_says_its_last_line_and_raises_nothing(kg, capsys):
    root = release(kg, 'echo "a traceback"\n'
                       'echo "fastload_bake: sm_90a\'s tables FAILED: warm.py sm_90a exited 1 after 0.2 s"\nexit 1\n')
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    out = capsys.readouterr().out
    assert out.startswith(FAILED + "fastload_bake: sm_90a's tables FAILED: warm.py sm_90a exited 1 after 0.2 s "
                          "(exit 1; its lines are in ") and out.count("\n") == 1, out


def test_a_killed_bake_says_its_signal(kg, capsys):
    root = release(kg, 'echo "fastload_bake: building"\nkill -9 $$\n')
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    out = capsys.readouterr().out
    assert out.startswith(FAILED + f"it was killed by signal 9, as its scope's MemoryMax="
                          f"{kernelgod.FASTLOAD_BAKE_MEMORY} kills (its lines are in ") and "building" in out, out


def _gone(pid: int, within: float = 5.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def _pids(path: Path, within: float = 10.0) -> list:
    """The two pids a bake script below writes, once it has written both."""
    end = time.monotonic() + within
    while time.monotonic() < end:
        if path.exists() and len(path.read_text().split()) == 2:
            return [int(p) for p in path.read_text().split()]
        time.sleep(0.05)
    raise AssertionError(f"the bake wrote no pids to {path} within {within} s")


LONG_BAKE = "sleep 600 &\necho $! > {pids}\necho $$ >> {pids}\nwhile :; do sleep 0.1; done\n"


def test_a_bake_past_its_bound_is_stopped_by_the_timeout_in_its_scope_with_everything_it_started(
        kg, tmp_path, monkeypatch, capsys):
    pids = tmp_path / "pids"
    root = release(kg, LONG_BAKE.format(pids=pids))
    monkeypatch.setattr(kernelgod, "FASTLOAD_BAKE_S", 0.5)
    t0 = time.monotonic()
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    assert time.monotonic() - t0 < 10
    assert capsys.readouterr().out.startswith(FAILED + "it did not finish within 0.5 s, so it was stopped")
    assert all(_gone(pid) for pid in _pids(pids))


def test_a_sigterm_to_the_bake_command_stops_its_scope_and_says_so(kg, tmp_path):
    """A SIGTERM or SIGHUP to `cudaexplorer bake-fastload` (the release's own CLI, which the installer and an update
    run) stops the bake's scope before the command ends, so no bake is left writing into a release; the command says
    the FAILED line and exits installer.BAKE_FAILED."""
    pids = tmp_path / "pids"
    root = release(kg, LONG_BAKE.format(pids=pids))
    cli = subprocess.Popen([sys.executable, str(HERE.parents[1] / "studio/cloud/selfhost/kernelgod.py"), "bake-fastload", "--root",
                            str(root), "--arch", installer.CPU_ARCH, "--cpu-only"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
    try:
        started = _pids(pids)
        cli.send_signal(signal.SIGTERM)
        out, _ = cli.communicate(timeout=60)
    finally:
        if cli.poll() is None:
            cli.kill()
    assert cli.returncode == installer.BAKE_FAILED, out
    assert FAILED + "SystemExit: this process was stopped by SIGTERM" in out, out
    assert all(_gone(pid) for pid in started)
    assert "ctl --user kill --signal=SIGKILL kernelgod-fastload-bake-" in (tmp_path / "said").read_text()


def test_a_bake_that_cannot_run_says_why_and_raises_nothing(kg, monkeypatch, capsys):
    root = release(kg, None)
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    assert capsys.readouterr().out == FAILED + f"the release has no {kernelgod.FASTLOAD_BAKE_SCRIPT}\n"
    root = release(kg, "exit 0\n", name="r2")
    # a GPU install.json from before the arch was recorded names none
    assert kernelgod.bake_fastload(root, {"cpu_only": False}) is False
    assert "names no arch" in capsys.readouterr().out

    def refused(root, cfg, *, ports):
        raise SystemExit(kernelgod.EX_CONFIG)          # what child_env does for a retired serve mode
    monkeypatch.setattr(kernelgod, "child_env", refused)
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    assert capsys.readouterr().out == FAILED + f"SystemExit: {kernelgod.EX_CONFIG}\n"
    monkeypatch.setattr(kernelgod, "child_env", lambda root, cfg, *, ports: 1 / 0)
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    assert capsys.readouterr().out.startswith(FAILED + "ZeroDivisionError")


def test_a_box_without_a_scope_does_not_bake_uncapped(kg, tmp_path, monkeypatch, capsys):
    seen = tmp_path / "seen"
    root = release(kg, f"echo ran > {seen}\n")
    monkeypatch.setattr(kernelgod, "memory_cap", lambda limit: [])
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is False
    assert capsys.readouterr().out == FAILED + (
        "`systemd-run --user` cannot make a scope here, so the bake would have no memory cap and did not run; the "
        "first schedules after a start build their tables as they run. Once a systemd user manager runs for you (a "
        "login session, or `sudo loginctl enable-linger <you>`), `cudaexplorer bake-fastload` runs it\n")
    assert not seen.exists()


def test_the_command_takes_the_installers_choices_and_exits_by_whether_the_bake_finished(
        kg, tmp_path, monkeypatch, capsys):
    seen = tmp_path / "seen"
    root = release(kg, f'echo "$1" > {seen}\nexit 3\n')
    a = SimpleNamespace(root=str(root), arch="sm_100a", cpu_only=False, guests=None)
    assert kernelgod.cmd_bake_fastload(a) == installer.BAKE_FAILED
    assert seen.read_text() == "sm_100a\n" and FAILED in capsys.readouterr().out
    root = release(kg, "exit 0\n", name="r2")
    assert kernelgod.cmd_bake_fastload(SimpleNamespace(root=str(root), arch="sm_100a", cpu_only=False,
                                                       guests=None)) == 0
    assert "guests' scheduler bake" not in capsys.readouterr().out     # install.json lets no visitor build
    # the installer's own choice to let visitors build, which its install.json does not hold yet
    try:
        assert kernelgod.cmd_bake_fastload(SimpleNamespace(root=str(root), arch="sm_100a", cpu_only=False,
                                                           guests=True)) == 0
        assert "cudaexplorer: guests' scheduler bake: " in capsys.readouterr().out
    finally:
        (root / installer.GUEST_SCHED).chmod(0o755)                    # so that tmp_path can be removed
    # the parser knows the command and its flags
    parsed = []
    monkeypatch.setattr(kernelgod, "cmd_bake_fastload", lambda a: parsed.append(a) or 0)
    assert kernelgod.main(["bake-fastload", "--root", str(root), "--arch", "sm_100a", "--gpu"]) == 0
    assert kernelgod.main(["bake-fastload", "--root", str(root), "--arch", "sm_100a", "--gpu", "--guests"]) == 0
    assert kernelgod.main(["bake-fastload", "--root", str(root), "--arch", "sm_100a", "--gpu", "--no-guests"]) == 0
    assert (parsed[0].root, parsed[0].arch, parsed[0].cpu_only) == (str(root), "sm_100a", False)
    assert [p.guests for p in parsed] == [None, True, False]


def test_an_older_updates_bake_of_a_release_not_yet_current_makes_no_guests_folder(kg, monkeypatch, capsys):
    """An update run by a release from before the guests' folder runs the new release's
    `cudaexplorer bake-fastload` naming neither --guests nor --no-guests. After the countdown it checks the release it
    kept by a tree stamp that leaves out only sched/_fastload, so a folder would count as a change, and the update
    would build the release again and fail to remove the read-only folder. With neither flag, a release that is not
    the current one gets its own bake and no folder, and the command says why. The current release, and one named
    with --guests, get the folder where visitors build, as before."""
    from lineinfo_split.serve import guest_sched
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    bake = 'if [ -n "$SASS_SCHED_FASTLOAD_DIR" ]; then echo built > "$SASS_SCHED_FASTLOAD_DIR/t.pkl"; fi\n'
    old, new = release(kg, bake, "r0"), release(kg, bake, "r1")
    (kg / "current").symlink_to(old)
    args = dict(arch="sm_80", cpu_only=False, guests=None)
    assert kernelgod.cmd_bake_fastload(SimpleNamespace(root=str(new), **args)) == 0
    out = capsys.readouterr().out.splitlines()
    assert not (new / guest_sched.FOLDER).exists(), out
    assert len(out) == 2 and re.fullmatch(r"cudaexplorer: fast-load bake: \d+\.\d s \(sm_80\)", out[0]), out
    assert out[1].startswith("cudaexplorer: guests' scheduler bake: not run for r1, which is not the current release, "
                             "since neither --guests nor --no-guests was named"), out
    try:
        assert kernelgod.cmd_bake_fastload(SimpleNamespace(root=str(old), **args)) == 0    # current, by its path
        assert kernelgod.cmd_bake_fastload(SimpleNamespace(root=str(new), **dict(args, guests=True))) == 0
        assert {stat.S_IMODE((r / guest_sched.FOLDER).stat().st_mode) for r in (old, new)} == {0o555}
        out = capsys.readouterr().out
        assert out.count("cudaexplorer: guests' scheduler bake: ") == 2 and "not run" not in out, out
    finally:
        for r in (old, new):                                         # so that tmp_path can be removed
            if (r / guest_sched.FOLDER).is_dir():
                (r / guest_sched.FOLDER).chmod(0o755)


def test_an_update_names_the_guests_flags_only_to_a_release_whose_command_lists_them(kg):
    """An update tells the new release's `cudaexplorer bake-fastload` whether to make the guests' folder only when that
    command's --help lists --guests and --no-guests (bake_takes_guests), because a release from before the folder, a
    revert of it say, refuses a flag it does not know, and its bake would fail. A command that lists them, as this
    checkout's does, is told; one that lists neither, fails, or is missing is not."""
    help_ = subprocess.run([sys.executable, str(HERE.parents[1] / "studio/cloud/selfhost/kernelgod.py"), "bake-fastload", "--help"],
                           capture_output=True, text=True, timeout=60)
    assert help_.returncode == 0 and "--guests" in help_.stdout and "--no-guests" in help_.stdout, help_
    cli = "repo/studio/cloud/selfhost/kernelgod.py"                  # run with sh by the stand-in Python
    lists, older, broken = (release(kg, "exit 0\n", name) for name in ("r1", "r2", "r3"))
    (lists / cli).write_text('echo "usage: cudaexplorer bake-fastload [-h] [--root ROOT] [--guests] [--no-guests]"\n')
    (older / cli).write_text('echo "usage: cudaexplorer bake-fastload [-h] [--root ROOT] [--arch ARCH]"\n')
    (broken / cli).write_text('echo "--no-guests"; exit 1\n')
    assert kernelgod.bake_takes_guests(lists) is True
    assert not kernelgod.bake_takes_guests(older) and not kernelgod.bake_takes_guests(broken)
    assert not kernelgod.bake_takes_guests(release(kg, "exit 0\n", "r4"))       # no CLI at all


def test_a_bake_runs_in_a_named_capped_scope_under_its_own_timeout_at_the_lowest_priority(
        kg, tmp_path, monkeypatch):
    monkeypatch.setattr(kernelgod, "lowest_priority", lambda: ["nice", "-n", "19"])
    root = release(kg, "exit 0\n")
    assert kernelgod.bake_fastload(root, {"cpu_only": True}) is True
    probe, run, ctl = (tmp_path / "said").read_text().splitlines()
    assert probe.endswith("-- true")                     # memory_cap's own try of a scope
    unit = run.split("--unit=")[1].split()[0]
    assert unit.startswith("kernelgod-fastload-bake-") and f"MemoryMax={kernelgod.FASTLOAD_BAKE_MEMORY}" in run
    assert "MemorySwapMax=0" in run
    assert run.split()[run.split().index("--") + 1:][:7] == [
        "timeout", "-k", str(kernelgod.BAKE_KILL_S), str(kernelgod.FASTLOAD_BAKE_S), "nice", "-n", "19"]
    assert ctl == f"ctl --user kill --signal=SIGKILL {unit}.scope"


def test_the_bakes_cap_is_installers_own_constant_which_a_release_window_reads():
    """A release window script may check the box's memory against
    installer.py's one FASTLOAD_BAKE_MEMORY line, so the CLI must cap the bake's scope with that very constant, not
    a copy of its own."""
    assert kernelgod.FASTLOAD_BAKE_MEMORY is installer.FASTLOAD_BAKE_MEMORY


def test_lowest_priority_names_only_programs_the_box_has(monkeypatch):
    monkeypatch.setattr(kernelgod.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "nice" else None)
    assert kernelgod.lowest_priority() == ["/usr/bin/nice", "-n", "19"]
    monkeypatch.setattr(kernelgod.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert kernelgod.lowest_priority() == ["/usr/bin/nice", "-n", "19", "/usr/bin/ionice", "-c3"]


# --- the installer's call, which a hot update makes too (kernelgod.py bake_release) -------------

def _raises(exc):
    """A stand-in for installer.kernelgod that raises ``exc``."""
    def cli(*args, **kwargs):
        raise exc
    return cli


@pytest.mark.parametrize("cli, finished, said", [
    (lambda *a, **k: SimpleNamespace(returncode=0), True, None),
    # the command said its own FAILED line
    (lambda *a, **k: SimpleNamespace(returncode=installer.BAKE_FAILED), False, None),
    (lambda *a, **k: SimpleNamespace(returncode=1), False, "`cudaexplorer bake-fastload` exited 1"),
    (_raises(installer.Refused("cudaexplorer bake-fastload did not finish within 780 s, so it was stopped")), False,
     "cudaexplorer bake-fastload did not finish within 780 s, so it was stopped"),
    (_raises(FileNotFoundError(2, "No such file or directory")), False, "[Errno 2] No such file or directory"),
])
def test_the_installers_bake_never_stops_the_install(tmp_path, monkeypatch, capsys, cli, finished, said):
    calls = []
    monkeypatch.setattr(installer, "kernelgod", lambda *a, **k: calls.append((a, k)) or cli(*a, **k))
    rel = tmp_path / "releases/r1"
    assert installer.bake_fastload(rel, {"KG_HOME": str(tmp_path)}, False, "sm_100a") is finished
    assert calls == [((rel, "bake-fastload", "--root", str(rel), "--arch", "sm_100a", "--gpu"),
                      {"env": {"KG_HOME": str(tmp_path)}, "check": False,
                       "timeout": installer.FASTLOAD_BAKE_S + 180, "stream": True})]
    out = capsys.readouterr().out
    assert out == ("" if said is None else f"cudaexplorer: fast-load bake FAILED (paid at run time instead): {said}\n")
