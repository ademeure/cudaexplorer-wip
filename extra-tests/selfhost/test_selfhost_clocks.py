"""The self-host install's --lock-clocks (studio/kernelbox/docs/FIXED_CLOCKS.md): it checks the
values against every GPU's supported clocks, prints a root unit with them as literals for the
admin to install, and never runs anything as root itself. No GPU: nvidia-smi is a fake."""
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SELFHOST = Path(__file__).resolve().parents[2] / "studio/cloud/selfhost"

import installer  # noqa: E402

GPU0, GPU1 = "GPU-aaaa", "GPU-bbbb"
ONE = "".join(f"{GPU0}, {m}, {g}\n" for m, g in
              ((14001, 3105), (14001, 2550), (14001, 2400), (14001, 180), (405, 600), (405, 180)))
SMALLER = "".join(f"{GPU1}, {m}, {g}\n" for m, g in ((1215, 1800), (1215, 600)))


def _smi(monkeypatch, text, gpus=None):
    calls = []
    listed = gpus if gpus is not None else sorted({ln.split(",")[0] for ln in text.splitlines()})

    def run(cmd, **kw):
        calls.append(cmd)
        if "--query-gpu=uuid" in cmd:
            return SimpleNamespace(returncode=0, stdout="".join(u + "\n" for u in listed), stderr="")
        return SimpleNamespace(returncode=0, stdout=text, stderr="")
    monkeypatch.setattr(installer.subprocess, "run", run)
    return calls


def test_parse_lock_takes_sm_and_an_optional_memory_clock():
    assert installer.parse_lock("2550") == {"sm_mhz": 2550}
    assert installer.parse_lock(" 2550 , 14001 ") == {"sm_mhz": 2550, "memory_mhz": 14001}
    for bad in ("", "fast", "2550,", "1,2,3", "-5", "2550;rm", "2550.0"):
        with pytest.raises(installer.Refused, match="not SM"):
            installer.parse_lock(bad)


def test_a_saved_choice_is_parsed_again_so_install_json_cannot_shape_the_unit():
    assert installer.parse_lock({"sm_mhz": 2550, "memory_mhz": 14001}) == \
        {"sm_mhz": 2550, "memory_mhz": 14001}
    for bad in ({"sm_mhz": 2550.0}, {"sm_mhz": "2550; reboot"}, {"sm_mhz": -1}):
        with pytest.raises(installer.Refused):
            installer.parse_lock(bad)


def test_values_are_checked_against_what_the_board_supports(monkeypatch):
    _smi(monkeypatch, ONE)
    boards = installer.supported_clocks("/usr/bin/nvidia-smi")
    assert boards == {GPU0: {14001: [180, 2400, 2550, 3105], 405: [180, 600]}}
    installer.check_lock({"sm_mhz": 2550, "memory_mhz": 14001}, boards)
    installer.check_lock({"sm_mhz": 2400}, boards)
    # SM-only: the steps at the top memory clock, not one that exists only at a lower one
    with pytest.raises(installer.Refused, match="SM 600 MHz is not a clock"):
        installer.check_lock({"sm_mhz": 600}, boards)
    # a value between steps: the driver would round it, and the declaration would never match
    with pytest.raises(installer.Refused, match="SM 2500 MHz is not a clock .*nearest are 2400, 2550"):
        installer.check_lock({"sm_mhz": 2500}, boards)
    with pytest.raises(installer.Refused, match="memory 9000 MHz is not a clock this GPU supports"):
        installer.check_lock({"sm_mhz": 2550, "memory_mhz": 9000}, boards)
    with pytest.raises(installer.Refused, match="SM 3200 MHz is not a clock .*nearest are 3105 MHz"):
        installer.check_lock({"sm_mhz": 3200, "memory_mhz": 14001}, boards)
    with pytest.raises(installer.Refused, match="at memory 405 MHz; the nearest are 600 MHz"):
        installer.check_lock({"sm_mhz": 2550, "memory_mhz": 405}, boards)


def test_every_gpu_must_support_the_values_one_unit_gives_them_all(monkeypatch):
    _smi(monkeypatch, ONE + SMALLER)
    boards = installer.supported_clocks("/usr/bin/nvidia-smi")
    assert set(boards) == {GPU0, GPU1}
    with pytest.raises(installer.Refused, match=f"not a clock this GPU supports on {GPU1}"):
        installer.check_lock({"sm_mhz": 2400, "memory_mhz": 14001}, boards)
    with pytest.raises(installer.Refused, match=f"SM 2550 MHz is not a clock this GPU supports on {GPU1}"):
        installer.check_lock({"sm_mhz": 2550}, boards)


def test_a_gpu_with_no_supported_clocks_refuses_rather_than_dropping_out(monkeypatch):
    _smi(monkeypatch, ONE + f"{GPU1}, N/A, N/A\n", gpus=[GPU0, GPU1])
    with pytest.raises(installer.Refused, match=f"no supported clocks for {GPU1}"):
        installer.supported_clocks("/usr/bin/nvidia-smi")


def test_the_root_unit_holds_literal_values_and_runs_before_the_users_manager():
    unit = installer.clocks_unit("/usr/bin/nvidia-smi", {"sm_mhz": 2550, "memory_mhz": 14001})
    lines = unit.splitlines()
    # before every user's manager, so each self-host instance's serve starts on fixed clocks
    assert "Before=user.slice" in lines
    assert "TimeoutStartSec=60" in lines and "RuntimeDirectory=kernelgod" in lines
    starts = [ln for ln in lines if ln.startswith("ExecStart=")]
    assert starts == [
        "ExecStart=-/usr/bin/nvidia-smi --persistence-mode=1",
        # both domains reset first, so a lock an earlier unit set never outlives its values
        "ExecStart=-/usr/bin/nvidia-smi --reset-gpu-clocks",
        "ExecStart=-/usr/bin/nvidia-smi --reset-memory-clocks",
        "ExecStart=/usr/bin/nvidia-smi --lock-gpu-clocks=2550,2550",
        "ExecStart=/usr/bin/nvidia-smi --lock-memory-clocks=14001,14001",
        # last, so it exists only when every lock took; KernelBox's clock_lock.DECLARATION
        "ExecStart=" + installer._declare_applied(
            "/usr/bin/nvidia-smi", [("sm_mhz", "clocks.current.sm", 2550),
                                    ("memory_mhz", "clocks.current.memory", 14001)])]
    # resets run after a stop and after a start that failed halfway
    assert "ExecStopPost=-/usr/bin/nvidia-smi --reset-gpu-clocks" in lines
    assert "ExecStopPost=-/usr/bin/nvidia-smi --reset-memory-clocks" in lines
    assert not [ln for ln in lines if ln.startswith("ExecStop=")]
    assert "install.json" not in unit and "EnvironmentFile" not in unit and "%" not in unit
    sm_only = installer.clocks_unit("/usr/bin/nvidia-smi", {"sm_mhz": 2550})
    assert "lock-memory-clocks" not in sm_only and "clocks.current.memory" not in sm_only
    # dropping the memory value still resets a memory lock the earlier unit set
    assert "ExecStopPost=-/usr/bin/nvidia-smi --reset-memory-clocks" in sm_only.splitlines()


def _clock_lock():
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "clock_lock", root / "studio/kernelbox/python/kernelbox/clock_lock.py")
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)                               # stdlib only
    return cl


def _rows(*mhz):
    """nvidia-smi's answer to --query-gpu=index,count,FIELD for one GPU per value."""
    return "".join(f"{i}, {len(mhz)}, {v}\n" for i, v in enumerate(mhz))


R5070 = {"sm_mhz": 2497, "memory_mhz": 14001}


@pytest.mark.parametrize("sm, mem, lock, declared", [
    # an RTX 5070 asked for 2497,14001 applies a step below on both domains
    ([_rows(2490)], [_rows(13801)], R5070,
     {"sm_mhz": {"min": 2490, "max": 2490}, "memory_mhz": {"min": 13801, "max": 13801}}),
    ([_rows(2490, 2475)], None, {"sm_mhz": 2497}, {"sm_mhz": {"min": 2475, "max": 2490}}),
    # a clock still moving after the lock is read again until it settles
    ([_rows(210), _rows(2490)], [_rows(405), _rows(13801)], R5070,
     {"sm_mhz": {"min": 2490, "max": 2490}, "memory_mhz": {"min": 13801, "max": 13801}}),
    # never near the request (a lock that did not take), N/A, no row for a GPU, a failed query
    ([_rows(210)], None, {"sm_mhz": 2497}, None),
    ([_rows("[N/A]")], None, {"sm_mhz": 2497}, None),
    (["0, 2, 2490\n"], None, {"sm_mhz": 2497}, None),
    (["0, 3, 2490\n2, 3, 2490\n"], None, {"sm_mhz": 2497}, None),
    ([(_rows(2490), 9)], None, {"sm_mhz": 2497}, None),
    ([_rows(0)], None, {"sm_mhz": 2497}, None),
])
def test_the_declaration_holds_what_the_board_applied(tmp_path, monkeypatch, sm, mem, lock,
                                                      declared):
    """The unit's last start line, run as systemd runs it ($$ is its escape for $), against an
    nvidia-smi that answers the read-back queries in turn (an answer, or (answer, exit status));
    KernelBox's own reader reads the result."""
    import shlex
    import subprocess
    answers = tmp_path / "answers"
    answers.mkdir()
    for field, seq in (("clocks.current.sm", sm), ("clocks.current.memory", mem or [])):
        for i, a in enumerate(seq):
            text, rc = a if isinstance(a, tuple) else (a, 0)
            for name in (f"{field}.{i}", f"{field}.last"):
                (answers / name).write_text(text)
                (answers / (name + ".rc")).write_text(str(rc))
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\n"
                   f"d={answers}; f=${{1#--query-gpu=index,count,}}\n"
                   'n=$(cat "$d/$f.n" 2>/dev/null || echo 0); echo $((n + 1)) > "$d/$f.n"\n'
                   'a="$d/$f.$n"; [ -f "$a" ] || a="$d/$f.last"\n'
                   'cat "$a"; exit "$(cat "$a.rc")"\n')
    smi.chmod(0o755)
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o755)
    monkeypatch.setattr(installer, "CLOCKS_DECLARATION", str(run_dir / "clocks"))
    monkeypatch.setattr(installer, "SETTLE_TRIES", 2)          # one second's wait at most
    unit = installer.clocks_unit(str(smi), lock)
    assert "%" not in unit
    last = [ln for ln in unit.splitlines() if ln.startswith("ExecStart=")][-1]
    argv = shlex.split(last[len("ExecStart="):].replace("$$", "$"))
    done = subprocess.run(argv, capture_output=True, text=True, timeout=30, umask=0o022)  # UMask=
    cl = _clock_lock()
    monkeypatch.setattr(cl, "ROOT_UID", os.getuid())
    if declared is None:
        assert done.returncode != 0 and not (run_dir / "clocks").exists()
        assert done.stderr.startswith("cudaexplorer-clocks: "), done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert cl.declared(str(run_dir / "clocks")) == (declared, None)


def test_the_declaration_is_where_kernelbox_reads_it():
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "clock_lock", root / "studio/kernelbox/python/kernelbox/clock_lock.py")
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)                               # stdlib only
    assert cl.DECLARATION == installer.CLOCKS_DECLARATION


def _root_smi(odd=None):
    """root_smi on /, /usr, /usr/bin and /usr/bin/nvidia-smi as a driver install leaves them,
    except ``odd`` (path -> (uid, mode), or None for missing). The patch lasts only for the call,
    because installer.os is the os module itself."""
    files = {"/": (0, stat.S_IFDIR | 0o755), "/usr": (0, stat.S_IFDIR | 0o755),
             "/usr/bin": (0, stat.S_IFDIR | 0o755), "/usr/bin/nvidia-smi": (0, stat.S_IFREG | 0o755),
             **(odd or {})}

    def lstat(q):
        if files.get(q) is None:
            raise FileNotFoundError(q)
        return SimpleNamespace(st_uid=files[q][0], st_mode=files[q][1])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(installer.os, "lstat", lstat)
        return installer.root_smi()


def test_the_unit_runs_only_the_drivers_own_nvidia_smi(monkeypatch):
    assert _root_smi() == "/usr/bin/nvidia-smi"
    # whatever nvidia-smi a user put first on PATH, the unit names only this path
    monkeypatch.setattr(installer.shutil, "which", lambda n: "/opt/nvidia/bin/nvidia-smi")
    assert _root_smi() == "/usr/bin/nvidia-smi"


@pytest.mark.parametrize("odd, why", [
    ({"/usr/bin/nvidia-smi": None}, "/usr/bin/nvidia-smi is missing"),
    ({"/usr/bin/nvidia-smi": (0, stat.S_IFLNK | 0o777)}, "/usr/bin/nvidia-smi is a symlink"),
    ({"/usr/bin": (0, stat.S_IFLNK | 0o777)}, "/usr/bin is a symlink"),
    ({"/usr/bin/nvidia-smi": (1000, stat.S_IFREG | 0o755)}, "/usr/bin/nvidia-smi is not owned by root"),
    ({"/usr": (0, stat.S_IFDIR | 0o775)}, "/usr is writable by a group or other users"),
    ({"/usr/bin/nvidia-smi": (0, stat.S_IFDIR | 0o755)}, "is not a regular file"),
])
def test_any_other_layout_refuses_with_the_reason(odd, why):
    with pytest.raises(installer.Refused, match=f"runs only the NVIDIA driver's /usr/bin/nvidia-smi, but .*{why}"):
        _root_smi(odd)


def test_the_root_step_is_printed_text_never_a_file_a_user_could_change_first(tmp_path):
    lines = installer.clocks_steps({"sm_mhz": 2550, "memory_mhz": 14001}, None, "/usr/bin/nvidia-smi")
    text = "\n".join(lines)
    assert "SM 2550 MHz, memory 14001 MHz" in text
    assert f"sudo tee /etc/systemd/system/{installer.CLOCKS_UNIT} > /dev/null <<'EOF'" in text
    assert "ExecStart=/usr/bin/nvidia-smi --lock-gpu-clocks=2550,2550" in lines
    # restart, so new values replace an active unit's old ones
    after = text.split("\nEOF\n")[1]
    assert f"sudo systemctl restart {installer.CLOCKS_UNIT}" in after and "--now" not in after
    assert not list(tmp_path.iterdir())
    off = "\n".join(installer.clocks_steps(None, {"sm_mhz": 2550}))
    assert f"sudo systemctl disable --now {installer.CLOCKS_UNIT}" in off
    assert installer.clocks_steps(None, None) == []


def test_a_saved_lock_that_cannot_be_installed_names_the_flag_that_drops_it(monkeypatch, tmp_path):
    """A rerun takes the saved choice again, so the refusal names --no-lock-clocks."""
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "install.json").write_text('{"lock_clocks": {"sm_mhz": 2550}}')
    monkeypatch.setattr(installer, "config_dir", lambda: cfg)
    monkeypatch.setattr(installer, "home_dir", lambda h: tmp_path / "home")
    monkeypatch.setattr(installer, "launcher_path", lambda: tmp_path / "kg")
    for name in ("claim_home", "check_launcher", "check_box", "check_kernel"):
        monkeypatch.setattr(installer, name, lambda *a, **k: None)

    def gone():
        raise installer.Refused("--lock-clocks runs only the NVIDIA driver's /usr/bin/nvidia-smi, "
                                "but /usr/bin/nvidia-smi is missing")
    monkeypatch.setattr(installer, "root_smi", gone)
    bundle = ["--bundle", "host/repo@sha256:" + "0" * 64]
    with pytest.raises(installer.Refused) as got:
        installer.main(bundle)
    assert got.value.code == (
        "cudaexplorer: --lock-clocks runs only the NVIDIA driver's /usr/bin/nvidia-smi, but "
        "/usr/bin/nvidia-smi is missing. To install without fixed clocks, rerun with "
        "--no-lock-clocks, or lock them by hand (studio/kernelbox/docs/FIXED_CLOCKS.md)")
    # the saved lock on a --cpu-only rerun, and a saved value that no longer parses
    for saved, argv in (('{"lock_clocks": {"sm_mhz": 2550}}', ["--cpu-only"]), ('{"lock_clocks": "abc"}', [])):
        (cfg / "install.json").write_text(saved)
        with pytest.raises(installer.Refused, match="rerun with --no-lock-clocks"):
            installer.main(bundle + argv)


def test_uninstall_says_how_to_remove_the_root_unit(tmp_path, capsys):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "install.json").write_text('{"lock_clocks": {"sm_mhz": 2550}}')
    assert installer.uninstall(tmp_path / "nothing-here", cfg, purge=False) == 0
    out = capsys.readouterr().out
    assert f"sudo systemctl disable --now {installer.CLOCKS_UNIT}" in out
