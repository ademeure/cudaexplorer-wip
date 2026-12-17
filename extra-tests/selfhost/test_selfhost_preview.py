"""The install's preview setting (installer.py --preview, kernelgod.py preview_snapshot and preview-build): a
"link" preview needs a door that keeps people, the supervisor shows KG_HOME/preview only while it matches the
release `current` names, at the door's start and again at each reload, says in one line why it shows none, and
`cudaexplorer preview-build` runs the builder from the current release with its toolchain. docs/self-hosting.md
says what an operator does."""
import contextlib
import hashlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "studio/cloud/selfhost"), str(HERE.parents[1] / "studio/cloud"), str(HERE)]
import build_bundle  # noqa: E402
import door_invites  # noqa: E402
import door_people  # noqa: E402
import door_preview  # noqa: E402
import frontdoor  # noqa: E402
import installer  # noqa: E402
import kernelgod  # noqa: E402
import preview_build  # noqa: E402
from door_helpers import KEY, OWNER, PASSWORD, SHELL, Hooks, commit, git, post, write_snapshot  # noqa: E402

GPU_NAME = "NVIDIA RTX TEST 6000"
SHELL_START = SHELL[:SHELL.index(b">", SHELL.index(b"<html"))]
STARTING = '[[kernel]]\nname = "demo_saxpy_fma"\nsource = "starting/saxpy"\ndefault = true\n'


@pytest.fixture()
def kg(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    # nvidia-smi is never run here (kernelgod.py read_gpu_name): each test that needs a name says it
    monkeypatch.setattr(kernelgod, "read_gpu_name", lambda: pytest.fail("nvidia-smi was asked"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    (tmp_path / "kg").mkdir()
    return tmp_path / "kg"


def release(kg: Path, name: str, page: bytes) -> Path:
    """KG_HOME/releases/NAME with the files the inputs hash reads that matter here (the starting list and a page
    file), made `current`."""
    root = kg / "releases" / name
    (root / "repo" / door_preview.STARTING).parent.mkdir(parents=True)
    (root / "repo" / door_preview.STARTING).write_text(STARTING)
    (root / "repo" / door_preview.WEBUI).mkdir(parents=True)
    (root / "repo" / door_preview.WEBUI / "index.html").write_bytes(page)
    current = kg / "current"
    if current.is_symlink():
        current.unlink()
    current.symlink_to(root)
    return root


def snapshot_for(kg: Path, root: Path, arch: str = door_preview.DEFAULT_ARCH) -> None:
    write_snapshot(kg / kernelgod.PREVIEW_DIR, inputs=door_preview.inputs_hash(root / "repo", arch))


def own_snapshot(kg: Path, root: Path) -> str:
    """The snapshot a release brings, in KG_HOME/previews/<its inputs hash>, as a release loop places it; its
    hash."""
    inputs = door_preview.inputs_hash(root / "repo")
    write_snapshot(kg / kernelgod.PREVIEWS_DIR / inputs, inputs=inputs)
    return inputs


def test_an_uninstall_removes_the_preview_snapshot():
    """The snapshot is the install's own, rebuilt from its release: an uninstall removes it, or a later install
    refuses a home that is no longer marked but not empty. So it removes the ones releases
    brought too."""
    assert kernelgod.PREVIEW_DIR in installer.HOME_PARTS and kernelgod.PREVIEWS_DIR in installer.HOME_PARTS


def choose_preview(flag, old, page_only, retention, registration="open"):
    """installer.preview_choice where anyone may register, the default (installer.registration_choice)."""
    return installer.preview_choice(flag, old, page_only, retention, registration)


def test_a_link_preview_needs_a_door_that_keeps_people_and_a_rerun_keeps_the_choice():
    choose = choose_preview
    assert choose(None, {}, False, "shared") == "off"                      # the default
    assert choose("link", {}, False, "personal") == "link"
    assert choose("link", {}, True, "shared") == "link"                    # page-only keeps people too
    assert choose("public", {}, False, "shared") == "public"
    assert choose(None, {"preview": "link"}, False, "personal") == "link"  # a rerun keeps it
    assert choose("off", {"preview": "link"}, False, "personal") == "off"
    with pytest.raises(installer.Refused, match="preview_link_needs_people: .* keeps no people"):
        choose("link", {}, False, "shared")
    with pytest.raises(installer.Refused, match="preview_link_needs_people"):
        choose(None, {"preview": "link"}, False, "shared")                # nor through a rerun that drops people
    with pytest.raises(installer.Refused, match="preview_unknown"):
        choose(None, {"preview": "open"}, True, "personal")


def test_preview_builds_need_a_personal_studio_with_a_preview_and_a_rerun_keeps_the_choice():
    choose = installer.preview_builds_choice
    assert choose(None, {}, "public", "personal") is False                        # the default
    assert choose("on", {}, "link", "personal") is True
    assert choose(None, {"preview_builds": True}, "public", "personal") is True     # a rerun keeps it
    assert choose("off", {"preview_builds": True}, "public", "personal") is False
    with pytest.raises(installer.Refused, match="preview_builds_need_personal"):
        choose("on", {}, "public", "shared")
    with pytest.raises(installer.Refused, match="preview_builds_need_preview"):
        choose(None, {"preview_builds": True}, "off", "personal")                 # nor through a rerun


def test_a_public_preview_hands_the_isa_viewer_its_public_setting(kg, tmp_path):
    # under --preview public the ISA viewer shows no corpus-audit headline and no stale-artifact warning
    for preview, public in (("public", True), ("link", False), ("off", False)):
        cfg = {"cpu_only": True, "retention": "personal", "page_only": True, "preview": preview}
        sup = kernelgod.Supervisor(tmp_path / "current", kg / "data/kscope", kg / "logs",
                                   {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}, cfg)
        viewer = next(c for c in sup.children if c.name == "viewer")
        assert (viewer.env.get("VIEWER_PUBLIC") == "1") == public, preview


def test_with_preview_builds_on_the_door_lets_visitors_build_and_the_serve_starts_its_guest_serve(kg, tmp_path):
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    cfg = {"cpu_only": True, "retention": "personal", "page_only": True, "preview": "public", "preview_builds": True}
    snap, said = kernelgod.preview_snapshot(kg / "current", cfg)
    assert snap.takes_builds() and said.endswith(", where a visitor may compile one file"), said
    assert not kernelgod.preview_snapshot(kg / "current", {**cfg, "preview_builds": False})[0].takes_builds()
    # the serve's people front starts the guest serve only where the install lets visitors build
    sup = kernelgod.Supervisor(tmp_path / "current", kg / "data/kscope", kg / "logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}, cfg)
    serve = next(c for c in sup.children if c.name == "serve")
    assert "--preview-builds" in serve.argv and serve.argv[serve.argv.index("--retention") + 1] == "personal"
    for off in ({"preview_builds": False}, {"preview": "off"}, {"retention": "shared"}):
        sup = kernelgod.Supervisor(tmp_path / "current", kg / "data/kscope", kg / "logs",
                                   {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}, {**cfg, **off})
        assert "--preview-builds" not in next(c for c in sup.children if c.name == "serve").argv, off


def test_the_door_shows_the_snapshot_only_while_it_matches_the_release_and_says_why_not(kg):
    root = release(kg, "r1", b"page one")
    current = kg / "current"
    assert kernelgod.preview_snapshot(current, {}) == (None, "off")
    snap, said = kernelgod.preview_snapshot(current, {"preview": "link"})
    assert snap is None and said.startswith("link, but none is shown: the preview snapshot's preview.json cannot")
    assert said.endswith("`cudaexplorer preview-build` builds one for this release") and "\n" not in said
    snapshot_for(kg, root)
    snap, said = kernelgod.preview_snapshot(current, {"preview": "link"})
    # a personal install (the default) whose guests have no KernelBox: a person who registers gets no GPU
    assert snap is not None and said == "link, on the kernel demo_saxpy_fma, no GPU for a person"
    # a release whose page differs is never shown the older snapshot
    release(kg, "r2", b"page two")
    snap, said = kernelgod.preview_snapshot(current, {"preview": "public", "page_only": True})
    assert snap is None and "built from other page inputs than this release's" in said
    (kg / kernelgod.PREVIEW_DIR / door_preview.MANIFEST).write_text("{")
    assert kernelgod.preview_snapshot(current, {"preview": "public", "page_only": True})[0] is None
    assert kernelgod.preview_snapshot(current, {"preview": "open"}) == (
        None, "none is shown: install.json's preview is 'open', not off, public or link")


def test_a_reload_takes_the_preview_away_when_the_new_release_does_not_match_it(kg, monkeypatch):
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    sup, handler = _supervisor(kg, {"cpu_only": True, "preview": "link"})
    records = []
    sup.rewrite_record = lambda: records.append(sup.preview_said)
    sup.show_preview()
    assert handler.preview is not None and handler.preview_mode == "link"
    release(kg, "r2", b"page two")                   # `cudaexplorer update` switched `current`, then asked for a reload
    sup.reload()
    assert handler.preview is None
    assert records and "built from other page inputs" in records[-1]
    snapshot_for(kg, kg / "releases/r2")               # `cudaexplorer preview-build` for the new release
    sup.reload()
    assert handler.preview is not None and records[-1] == "link, on the kernel demo_saxpy_fma, no GPU for a person"


def test_a_release_brings_its_own_snapshot_so_a_switch_and_a_rollback_each_show_their_releases(kg):
    """KG_HOME/previews/<the release's inputs hash> is read first. A release loop places the new release's
    there before the update switches, so the reload after the switch shows the new page at once, and a rollback finds
    the old release's still there. KG_HOME/preview, built for the first release, is read only for that one."""
    r1 = release(kg, "r1", b"page one")
    snapshot_for(kg, r1)                                # `cudaexplorer preview-build`, before releases brought theirs
    r2 = release(kg, "r2", b"page two")
    h2 = own_snapshot(kg, r2)                           # placed while r1 still runs: r1 never reads it
    sup, handler = _supervisor(kg, {"cpu_only": True, "preview": "link"})
    records = []
    sup.rewrite_record = lambda: records.append(sup.preview_said)
    (kg / "current").unlink()
    (kg / "current").symlink_to(r1)
    sup.show_preview()
    assert handler.preview is not None and handler.preview.inputs == door_preview.inputs_hash(r1 / "repo")
    (kg / "current").unlink()
    (kg / "current").symlink_to(r2)                     # `cudaexplorer update` switched, then asked for a reload
    sup.reload()
    assert handler.preview is not None and handler.preview.inputs == h2
    assert records[-1] == "link, on the kernel demo_saxpy_fma, no GPU for a person"
    (kg / "current").unlink()
    (kg / "current").symlink_to(r1)                     # `cudaexplorer rollback`
    sup.reload()
    assert handler.preview is not None and handler.preview.inputs == door_preview.inputs_hash(r1 / "repo")
    # a third release with no snapshot of its own shows none, closed, and says why
    release(kg, "r3", b"page three")
    sup.reload()
    assert handler.preview is None and "built from other page inputs than this release's" in records[-1]


def test_a_release_s_own_snapshot_that_is_broken_shows_no_preview(kg):
    """Fails closed, as KG_HOME/preview does: a folder named for the release whose snapshot does not load (a copy cut
    short) shows nothing, and the line says why."""
    root = release(kg, "r1", b"page one")
    inputs = door_preview.inputs_hash(root / "repo")
    (kg / kernelgod.PREVIEWS_DIR / inputs).mkdir(parents=True)
    snap, said = kernelgod.preview_snapshot(kg / "current", {"preview": "link"})
    assert snap is None and said.startswith("link, but none is shown: the preview snapshot's preview.json cannot")


@pytest.mark.parametrize("error", [ValueError, TypeError, OSError])
def test_a_release_whose_page_inputs_cannot_be_hashed_shows_no_preview(kg, monkeypatch, error):
    """The hash once sat outside the try, so a release it could not hash stopped the supervisor itself;
    a garbled starting list raises TypeError."""
    release(kg, "r1", b"page one")
    def cannot(repo, arch):
        raise error("the starting list names 0 default kernels")
    monkeypatch.setattr(door_preview, "inputs_hash", cannot)
    snap, said = kernelgod.preview_snapshot(kg / "current", {"preview": "link"})
    assert snap is None and said.startswith("link, but none is shown: the starting list names 0 default kernels")


def _supervisor(kg, cfg):
    """A supervisor with no children, whose door is a handler class to read what it was given."""
    handler = type("Door", (frontdoor.Door,), {})
    sup = object.__new__(kernelgod.Supervisor)
    sup.stopping, sup.door, sup.ports, sup.root = threading.Event(), SimpleNamespace(RequestHandlerClass=handler), \
        {}, kg / "current"
    sup.people, sup.cfg = None, cfg
    sup.person_tokens = kernelgod.config_dir() / installer.PERSON_TOKENS
    sup.serve_up, sup.viewer_up, sup.reloads, sup.children = threading.Event(), threading.Event(), 0, []
    sup.reload_mu = threading.Lock()
    sup.configure, sup.rewrite_record = (lambda: None), (lambda: None)
    return sup, handler


SHARED_GPU = {"cpu_only": False, "retention": "shared", "preview": "public", "arch": "sm_120a"}


@pytest.mark.parametrize("cfg, gets", [
    ({"cpu_only": True}, False),
    ({"cpu_only": False, "retention": "shared"}, True),                              # signed-in people share the GPU
    ({"cpu_only": False, "retention": "personal", "personal_kbox": "shared"}, True),  # guests: the own KernelBox
    ({"cpu_only": False, "retention": "personal", "personal_kbox": "own"}, True),     # as older installers wrote it
    ({"cpu_only": False, "retention": "personal"}, False),                           # guests get no KernelBox
    ({"cpu_only": True, "retention": "personal", "personal_kbox": "shared"}, False),
])
def test_the_preview_names_a_gpu_only_where_a_person_who_registers_gets_one(cfg, gets):
    assert (installer.guests_gpu(cfg) == installer.GUESTS_OFF_GPU) == (not gets and not cfg["cpu_only"])
    assert kernelgod.preview_gpu(cfg, GPU_NAME) == (GPU_NAME if gets else None)


def stand_in_smi(tmp_path, monkeypatch, script: str) -> Path:
    """An nvidia-smi that runs ``script``, alone on PATH: no test here ever finds the box's real one. The script
    finds sleep on a PATH of its own."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    smi = bin_ / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\nPATH=/usr/bin:/bin\n{script}\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_))
    monkeypatch.setattr(kernelgod, "GPU_NAME_S", 0.5)
    return smi


def test_the_gpu_s_name_is_read_once_within_its_bound_and_is_plain_gpu_otherwise(tmp_path, monkeypatch):
    for script, name in ((f'printf "{GPU_NAME}\\nNVIDIA H100\\n"', GPU_NAME),   # several GPUs: the first
                         ("exit 9", "GPU"), ("printf '\\n'", "GPU"), ("exec sleep 30", "GPU")):
        smi = stand_in_smi(tmp_path, monkeypatch, script)
        t0 = time.monotonic()
        assert kernelgod.read_gpu_name() == name, script
        assert time.monotonic() - t0 < 3, script                                  # a stuck nvidia-smi holds nothing
    smi.unlink()
    assert kernelgod.read_gpu_name() == "GPU"                                     # none on PATH


def test_an_nvidia_smi_that_outlives_its_kill_never_holds_the_door(tmp_path, monkeypatch):
    # subprocess.run kills an nvidia-smi past its timeout and then waits for it with no bound, and one stuck in the
    # driver outlives SIGKILL until the driver lets it go, so start_door never served and nobody could sign in. Here
    # the stand-in sleeps and the kill does nothing, as SIGKILL does nothing yet to a process in the driver
    pid_file = tmp_path / "smi.pid"
    stand_in_smi(tmp_path, monkeypatch, f"echo $$ > {pid_file}\nexec sleep 8")
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    t0 = time.monotonic()
    try:
        assert kernelgod.read_gpu_name() == "GPU"
        assert time.monotonic() - t0 < 3
    finally:
        with contextlib.suppress(OSError, ValueError):                      # the stand-in, by the pid it wrote
            os.kill(int(pid_file.read_text()), signal.SIGTERM)


def test_the_door_is_told_what_the_running_install_gives_and_a_reload_runs_no_nvidia_smi(kg, monkeypatch):
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root, SHARED_GPU["arch"])
    sup, handler = _supervisor(kg, dict(SHARED_GPU))
    sup.gpu_name = GPU_NAME                                  # as start_door read it, before the door served
    sup.show_preview()
    shell = lambda: handler.preview.reply("GET", "/lineinfo/")              # noqa: E731
    gpu = shell()
    assert f'<html data-kg-preview-gpu="{GPU_NAME}" data-kg-preview-arch="sm_120a"'.encode() in gpu.data
    assert b"data-kg-cpu-only" not in gpu.data and sup.preview_said.endswith(f"on {GPU_NAME}")
    sup.reload()                                             # the fixture fails the test if nvidia-smi is asked
    assert shell().tag == gpu.tag
    snapshot_for(kg, root)                                   # a cpu-only install shows the snapshot built for sm_90a
    cpu, _ = _supervisor(kg, {"cpu_only": True, "preview": "public", "page_only": True})
    cpu.show_preview()
    # the stand-in door keeps no passwords, so its pages say nobody registers (frontdoor.py show_preview)
    shell_start = SHELL_START.replace(b"<html", b'<html data-kg-cpu-only="1" data-kg-registration="closed" '
                                                     b'data-kg-preview-isa="1"')
    assert cpu.preview_said.endswith("no GPU for a person") and cpu.door.RequestHandlerClass.preview.reply(
        "GET", "/lineinfo/").data.startswith(shell_start)


def test_a_reload_keeps_to_the_settings_the_children_run_with(kg, monkeypatch):
    # install.json changes only with a rerun of the installer, which restarts the supervisor: until then a reload
    # starts the children with the settings they had, and the preview says what those give
    config = kernelgod.config_dir() / "install.json"
    config.write_text(json.dumps({"cpu_only": True, "preview": "public", "page_only": True}))
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    sup, handler = _supervisor(kg, kernelgod.settings())
    monkeypatch.setattr(kernelgod, "_SUBREAPER", False)
    monkeypatch.setattr(kernelgod, "child_scope", lambda cap=None: None)
    sup.ports = {"serve": 19001, "viewer": 19002, "kbox": 19003}
    sup.logs, sup.data = kg / "logs", kg / "data/kscope"
    sup.config_lock, sup.console_actor, sup.operator_paths = threading.Lock(), "owner-console-test", {}
    sup.configure = kernelgod.Supervisor.configure.__get__(sup)
    sup.tick = lambda now: None                              # the children's commands are made, none is started
    sup.show_preview()
    before = handler.preview.reply("GET", "/lineinfo/").tag
    config.write_text(json.dumps(SHARED_GPU))
    sup.reload()
    assert "--cpu-only" in next(c for c in sup.children if c.name == "serve").argv
    assert handler.preview.reply("GET", "/lineinfo/").tag == before and sup.preview_said.endswith("no GPU for a person")
    snapshot_for(kg, root, SHARED_GPU["arch"])           # the box now has a GPU, so `preview-build` for its arch
    restarted, handler = _supervisor(kg, kernelgod.settings())               # the installer's restart
    restarted.gpu_name = GPU_NAME
    restarted.show_preview()
    assert f'data-kg-preview-gpu="{GPU_NAME}"'.encode() in handler.preview.reply("GET", "/lineinfo/").data


def test_preview_build_runs_the_builder_from_the_current_release_with_its_toolchain(kg, tmp_path, monkeypatch,
                                                                                      capsys):
    root = release(kg, "r1", b"page one")
    seen = tmp_path / "seen.json"
    fake = tmp_path / "python"
    # a stand-in Python that has Playwright, and records what the builder would have been given
    fake.write_text("#!/bin/sh\n[ \"$1\" = -c ] && exit 0\n"
                    f"printf '%s\\n' \"$@\" > {seen}\nprintf '%s\\n' \"$CUDA_HOME\" >> {seen}\necho built\n")
    fake.chmod(0o755)
    monkeypatch.setattr(kernelgod, "memory_cap", lambda limit: [])
    a = SimpleNamespace(python=str(fake), timeout=kernelgod.PREVIEW_BUILD_S)
    assert kernelgod.cmd_preview_build(a) == 0
    argv = seen.read_text().splitlines()
    assert argv == [str(root / "repo/studio/cloud/preview_build.py"), "build", "--out", str(kg / "preview"),
                    "--repo", str(root / "repo"), "--arch", "sm_90a", "--timeout", "300", str(kg / "current/cuda")]
    assert "the preview is off in install.json" in capsys.readouterr().out
    # a Python without Playwright, such as the release's own, is refused in one line
    (root / "venv/bin").mkdir(parents=True)
    (root / "venv/bin/python").symlink_to("/bin/false")
    assert kernelgod.cmd_preview_build(SimpleNamespace(python=None, timeout=1)) == kernelgod.EX_CONFIG
    assert "cannot import Playwright" in capsys.readouterr().out


def test_preview_build_gives_the_builder_none_of_the_serve_s_build_stamps(kg, tmp_path, monkeypatch):
    # The builder's throwaway serve never gets the stamps, so its scan would refuse a reply holding one of their
    # values, and replies do (cmd_preview_build says which): they stay with the studio's own serve.
    root = release(kg, "r1", b"page one")
    assert "KSCOPE_DEPLOY_HOST" in kernelgod.release_stamps(root)
    seen = tmp_path / "env.txt"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n[ \"$1\" = -c ] && exit 0\nenv > {seen}\n")
    fake.chmod(0o755)
    monkeypatch.setattr(kernelgod, "memory_cap", lambda limit: [])
    stamps = {k: "2026-11-16T19:04:12Z" for k in kernelgod.STAMP_KEYS}     # all five, as a built release has
    monkeypatch.setattr(kernelgod, "release_stamps", lambda r: stamps)
    assert kernelgod.cmd_preview_build(SimpleNamespace(python=str(fake), timeout=1)) == 0
    names = {line.split("=", 1)[0] for line in seen.read_text().splitlines()}
    assert names.isdisjoint(kernelgod.STAMP_KEYS)
    assert "CUDA_HOME" in names                     # the release's toolchain still goes


def _gone(pid: int, within: float = 5.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_builder_past_its_bound_is_told_to_stop_first_and_then_nothing_of_it_is_left(kg, tmp_path, monkeypatch,
                                                                                        capsys):
    release(kg, "r1", b"page one")
    pids, told = tmp_path / "pids", tmp_path / "told"
    fake = tmp_path / "python"
    # a builder that ignores its own --timeout, has a child of its own, and on SIGTERM notes it and hangs on
    fake.write_text("#!/bin/sh\n[ \"$1\" = -c ] && exit 0\n"
                    f"sleep 600 &\necho $! > {pids}\necho $$ >> {pids}\n"
                    f"trap 'echo term > {told}' TERM\nwhile :; do sleep 0.1; done\n")
    fake.chmod(0o755)
    monkeypatch.setattr(kernelgod, "memory_cap", lambda limit: [])
    monkeypatch.setattr(kernelgod, "PREVIEW_OVERRUN_S", 0.5)
    monkeypatch.setattr(kernelgod, "PREVIEW_STOP_S", 1.0)
    t0 = time.monotonic()
    assert kernelgod.cmd_preview_build(SimpleNamespace(python=str(fake), timeout=0.1)) == 1
    assert time.monotonic() - t0 < 10
    assert "did not stop within 1 s, so it was stopped" in capsys.readouterr().out
    assert told.read_text() == "term\n"                    # SIGTERM came first, so its own cleanup could run
    assert all(_gone(int(pid)) for pid in pids.read_text().split())


def test_a_capped_build_runs_in_a_named_scope_that_is_stopped_at_its_end(kg, tmp_path, monkeypatch):
    release(kg, "r1", b"page one")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    said = tmp_path / "said"
    # systemd-run --scope runs the command in place (here: execs what follows --); systemctl notes what it was asked
    (bin_ / "systemd-run").write_text(f'#!/bin/sh\necho "run $*" >> {said}\n'
                                      'while [ "$1" != -- ]; do shift; done\nshift\nexec "$@"\n')
    (bin_ / "systemctl").write_text(f'#!/bin/sh\necho "ctl $*" >> {said}\n')
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\n[ \"$1\" = -c ] && exit 0\necho built\n")
    for f in (bin_ / "systemd-run", bin_ / "systemctl", fake):
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setattr(kernelgod, "memory_cap",
                        lambda limit: [str(bin_ / "systemd-run"), "--user", "--scope", f"--property=MemoryMax={limit}",
                                       "--"])
    assert kernelgod.cmd_preview_build(SimpleNamespace(python=str(fake), timeout=1)) == 0
    run, ctl = said.read_text().splitlines()
    unit = run.split("--unit=")[1].split()[0]
    assert unit.startswith("kernelgod-preview-build-") and run.split().index(f"--unit={unit}") < run.split().index("--")
    assert ctl == f"ctl --user kill --signal=SIGKILL {unit}.scope"


def _builder_env_on_a_gpu_install(kg, tmp_path, monkeypatch) -> dict:
    """The environment `cudaexplorer preview-build` gives the builder on an install that is not CPU-only, as a stand-in
    builder saw it."""
    keep = {"HOME", "KG_HOME", "PATH", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "TZ", "TMPDIR"}
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k in keep})
    release(kg, "r1", b"page one")
    cfg = {**kernelgod.settings(), "cpu_only": False}
    monkeypatch.setattr(kernelgod, "settings", lambda: cfg)
    assert "KBOX_MCP_URL" in kernelgod.child_env(kg / "current", cfg, ports=kernelgod.ports_for(cfg))   # the studio's
    seen = tmp_path / "env.txt"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n[ \"$1\" = -c ] && exit 0\nenv > {seen}\n")
    fake.chmod(0o755)
    monkeypatch.setattr(kernelgod, "memory_cap", lambda limit: [])
    assert kernelgod.cmd_preview_build(SimpleNamespace(python=str(fake), timeout=1)) == 0
    return dict(line.split("=", 1) for line in seen.read_text().splitlines() if "=" in line)


def _scan_with(env: dict, monkeypatch, *replies) -> None:
    """The builder's scan of ``replies`` (each a reply of the page at /lineinfo/), run as the builder would with
    ``env`` as its whole environment; Refused on a hit."""
    monkeypatch.setattr(os, "environ", dict(env))
    root = preview_build.ROOT
    box = preview_build.secrets_of_box(root, ())
    entries = [preview_build.Exchange(method, "/lineinfo/" + path, {} if method == "POST" else None, 200, ctype, data,
                                      {}) for method, path, ctype, data in replies]
    preview_build.scan(entries, {}, preview_build.page_files(root), box)


ISA_LINKS = preview_build.ROOT / door_preview.WEBUI / "isa_links.js"


def test_a_bundle_s_list_of_page_files_is_what_git_holds_for_each_file_of_the_page_at_its_commit(tmp_path):
    # a release's tree has no .git, so build_bundle.py writes the list of its commit's page files into the tree layer
    # (stage_page_list) and the release's builder checks each reply against it: the list must name every file of
    # webui/ but data/ at the commit with the blob id of the bytes git holds for it, a link in the tree read as its
    # target, as the builder read them from git with one git cat-file --batch --follow-symlinks
    repo = build_bundle.REPO
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args: str, stdin: bytes = b"") -> bytes:
        return subprocess.run(["git", "-C", str(repo), *args], input=stdin, capture_output=True, check=True,
                              env=env).stdout
    head = git("rev-parse", "HEAD").decode().strip()
    prefix = door_preview.WEBUI + "/"
    names = [path[len(prefix):] for path in git("ls-tree", "-r", "-z", "--name-only", head, "--", prefix)
             .decode().split("\0") if path and not path.startswith(prefix + "data/")]
    out = io.BytesIO(git("cat-file", "--batch", "--follow-symlinks",
                         stdin="".join(f"{head}:{prefix}{name}\n" for name in names).encode()))
    want = {}
    for name in names:
        word, _, rest = out.readline().rstrip(b"\n").partition(b" ")
        if word in (b"symlink", b"dangling", b"loop", b"notdir"):
            out.read(int(rest) + 1)
            continue
        kind, size = rest.split(b" ")
        data = out.read(int(size) + 1)[:-1]
        if kind == b"blob":
            want[name] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert len(want) > 200 and "tooltips.js" in want                    # a link to the ISA viewer's file
    stage = tmp_path / "stage-tree"
    assert build_bundle.stage_page_list(head, stage) == len(want)
    listed = stage / "repo" / preview_build.PAGE_LIST
    assert json.loads(listed.read_text()) == {"schema": preview_build.PAGE_LIST_SCHEMA, "commit": head,
                                              "files": want}
    assert preview_build.page_files(stage / "repo") == want            # as the release's builder reads it


def test_the_list_s_path_is_the_bundle_s_and_the_list_is_never_written_through_a_link(tmp_path):
    # a commit could hold a file at the list's path, which the bundle's list replaced, or a link there, which
    # stage_tree copies as a link, so the list was written wherever the link named, out of the stage. A commit that
    # tracks the path is refused now, and the list is written as a new file, never through a link
    repo, outside = tmp_path / "repo", tmp_path / "outside.txt"
    outside.write_text("a file of the bundling box\n")
    (repo / door_preview.WEBUI).mkdir(parents=True)
    (repo / door_preview.WEBUI / "app.js").write_text("// the page\n")
    git(repo, "init", "-q")
    listed = repo / preview_build.PAGE_LIST
    listed.parent.mkdir(parents=True)

    def bundled(name: str) -> "tuple[str, Path]":
        """``repo`` committed as it is, and a new stage of it holding what stage_tree copies of the list's path."""
        commit(repo)
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        staged = tmp_path / name / "repo" / preview_build.PAGE_LIST
        staged.parent.mkdir(parents=True)
        if listed.is_symlink():
            staged.symlink_to(os.readlink(listed))
        return sha, tmp_path / name

    listed.write_text('{"schema": "kernelgod-preview-pages@1", "files": {}}\n')      # a list of the commit's own
    sha, stage = bundled("stage-file")
    with pytest.raises(SystemExit) as refused:
        build_bundle.stage_page_list(sha, stage, repo)
    assert str(refused.value) == (
        f"[bundle] {sha[:10]} tracks studio/cloud/preview_pages.json, where build_bundle.py writes the list of the "
        f"commit's page files that a release's preview builder reads, so the commit would choose the list or where "
        f"it is written: remove it from the commit")
    listed.unlink()
    listed.symlink_to(outside)                                          # a link out of the tree
    sha, stage = bundled("stage-link")
    with pytest.raises(SystemExit, match=re.escape(f"[bundle] {sha[:10]} tracks studio/cloud/preview_pages.json")):
        build_bundle.stage_page_list(sha, stage, repo)
    listed.unlink()                                                     # a link in the stage alone is not followed
    sha, stage = bundled("stage-none")
    (stage / "repo" / preview_build.PAGE_LIST).symlink_to(outside)
    with pytest.raises(FileExistsError):
        build_bundle.stage_page_list(sha, stage, repo)
    (tmp_path / "stage-above/repo").mkdir(parents=True)                 # nor a link above it
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "stage-above/repo/studio").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SystemExit, match="reaches studio/cloud/preview_pages.json through a symbolic link"):
        build_bundle.stage_page_list(sha, tmp_path / "stage-above", repo)
    assert outside.read_text() == "a file of the bundling box\n" and not any((tmp_path / "elsewhere").iterdir())
    assert build_bundle.stage_page_list(sha, tmp_path / "stage", repo) == 1


def test_a_gpu_install_s_snapshot_build_is_not_refused_for_its_kernelbox_url(kg, tmp_path, monkeypatch):
    # KBOX_MCP_URL's piece "//127.0.0.1" is in the page's own isa_links.js, so a builder given it refused every build
    env = _builder_env_on_a_gpu_install(kg, tmp_path, monkeypatch)
    assert "KBOX_MCP_URL" not in env
    page_file = ("GET", "isa_links.js", "text/javascript", ISA_LINKS.read_bytes())
    _scan_with(env, monkeypatch, page_file)
    with pytest.raises(preview_build.Refused, match="environment variable the serve did not get"):
        _scan_with({**env, "KBOX_MCP_URL": "http://127.0.0.1:18431/mcp"}, monkeypatch, page_file)


def test_a_reply_holding_a_loopback_address_with_a_port_is_still_refused(kg, tmp_path, monkeypatch):
    env = _builder_env_on_a_gpu_install(kg, tmp_path, monkeypatch)
    for reply in (("POST", "api/runs", "application/json", b'{"server": "http://127.0.0.1:18431/mcp"}'),
                  # the page file's bytes and one more line are no longer the page file
                  ("GET", "isa_links.js", "text/javascript", ISA_LINKS.read_bytes() + b"\n// served\n")):
        with pytest.raises(preview_build.Refused, match="a loopback URL with a port"):
            _scan_with(env, monkeypatch, reply)



def test_a_public_preview_where_strangers_can_register_needs_a_page_only_studio(kg):
    """Strangers who register on a public preview get the memory cap of a public studio only on a page-only one,
    and a workspace of their own only under personal retention: on a shared page-only studio everyone who
    registers shares one workspace, so a stranger would see every person's kernels."""
    choose = choose_preview
    assert choose("public", {}, True, "personal") == "public"
    assert choose("public", {}, False, "shared") == "public"                # keeps no people: nobody registers
    with pytest.raises(installer.Refused, match="preview_public_needs_page_only"):
        choose("public", {}, False, "personal")
    with pytest.raises(installer.Refused, match="preview_public_needs_page_only"):
        choose(None, {"preview": "public"}, False, "personal")            # nor through a rerun that drops page-only
    with pytest.raises(installer.Refused, match="preview_public_needs_personal: .* one shared workspace"):
        choose("public", {}, True, "shared")
    with pytest.raises(installer.Refused, match="preview_public_needs_personal"):
        choose(None, {"preview": "public"}, True, "shared")               # nor through a rerun that drops personal
    assert choose("link", {}, True, "shared") == "link"                   # invites are the owner's choice
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    current = kg / "current"
    assert kernelgod.preview_snapshot(current, {"preview": "public", "page_only": True})[0] is not None
    assert kernelgod.preview_snapshot(current, {"preview": "public", "retention": "shared"})[0] is not None
    snap, said = kernelgod.preview_snapshot(current, {"preview": "public"})    # personal, the default
    assert snap is None and said.startswith("public, but none is shown: anyone could register")
    snap, said = kernelgod.preview_snapshot(current, {"preview": "public", "page_only": True, "retention": "shared"})
    assert snap is None and "shares one workspace" in said, said


def test_an_invite_s_link_lands_on_the_preview_by_default_and_a_rerun_keeps_the_choice():
    """--invite-opens (installer.invite_opens_choice, install.json's invite_opens): "preview", the default, lands a
    sign-up invite's link on the preview with its banner, "signup" opens the form at once, a rerun keeps the old
    choice, and a value that is neither is refused, never read as the default. The door's list is the same."""
    assert installer.invite_opens_choice(None, {}) == "preview"
    assert installer.invite_opens_choice("signup", {}) == "signup"
    assert installer.invite_opens_choice(None, {"invite_opens": "signup"}) == "signup"
    assert installer.invite_opens_choice("preview", {"invite_opens": "signup"}) == "preview"
    with pytest.raises(installer.Refused, match="invite_opens_unknown"):
        installer.invite_opens_choice(None, {"invite_opens": "form"})
    assert installer.INVITE_OPENS == frontdoor.INVITE_OPENS
    with pytest.raises(ValueError, match="an invite opens one of preview, signup"):
        frontdoor.show_preview(None, None, invite_opens="form")     # refused before it touches any door
    # install.json edited by hand to a value the installer refuses: no preview, with the reason, and the door starts
    #, checked before any release is read
    snap, said = kernelgod.preview_snapshot(Path("/nonexistent"), {"preview": "link", "invite_opens": "form"})
    assert snap is None and said == "link, but none is shown: install.json's invite_opens is 'form', not preview or signup"


def test_people_invite_nobody_unless_the_installer_says_how_many_and_a_rerun_keeps_it():
    """--person-invites (installer.person_invites_choice, install.json's person_invites): 0, the default, lets only
    the owner invite; N lets each person make N invites of their own; a rerun keeps the old number, and a value that
    is not a whole number from 0 to 100 is refused, never read as 0. The door takes no more than 100 either."""
    assert installer.person_invites_choice(None, {}) == 0
    assert installer.person_invites_choice(3, {}) == 3
    assert installer.person_invites_choice(None, {"person_invites": 3}) == 3
    assert installer.person_invites_choice(0, {"person_invites": 3}) == 0
    for wrong in (-1, 101, "3", True):
        with pytest.raises(installer.Refused, match="person_invites_unknown"):
            installer.person_invites_choice(None, {"person_invites": wrong})
    assert installer.PERSON_INVITES_MAX == door_invites.MOST


def test_a_public_preview_whose_sign_up_needs_an_invite_passes_the_gate_as_a_link_one_does(kg):
    """--preview public with --registration invite passes the gate wherever
    --preview link would, since nobody registers there without an invite. Every other combination is refused as
    before, and so is a later change of that door back to open, or to no setting, in the installer and at the serve's
    start, where the preview is not shown and the line says why."""
    for page_only, retention in ((False, "personal"), (True, "shared"), (True, "personal"), (False, "shared")):
        assert installer.preview_choice("public", {}, page_only, retention, "invite") == "public"
    assert installer.registration_choice(None, {}) == "open"                          # the default
    assert installer.registration_choice("invite", {}) == "invite"
    old = {"preview": "public", "registration": "invite"}
    assert installer.registration_choice(None, old) == "invite"                         # a rerun keeps it
    assert installer.preview_choice(None, old, False, "personal", "invite") == "public"
    for registration in (installer.registration_choice("open", old), installer.registration_choice(None, {})):
        with pytest.raises(installer.Refused, match="preview_public_needs_page_only: .* --registration invite"):
            installer.preview_choice(None, old, False, "personal", registration)
        with pytest.raises(installer.Refused, match="preview_public_needs_personal"):
            installer.preview_choice(None, old, True, "shared", registration)
    with pytest.raises(installer.Refused, match="registration_unknown"):
        installer.registration_choice(None, {"registration": "invites"})
    assert installer.REGISTRATIONS == frontdoor.REGISTRATIONS
    # at the serve's start, on a personal studio that is not page-only (the default)
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    current = kg / "current"
    snap, said = kernelgod.preview_snapshot(current, {"preview": "public", "registration": "invite"})
    assert snap is not None and said.endswith(", sign-up by invite only"), said
    for cfg in ({"preview": "public"}, {"preview": "public", "registration": "open"}):
        snap, said = kernelgod.preview_snapshot(current, cfg)
        assert snap is None and said.startswith("public, but none is shown: anyone could register"), said
    # only a missing key is open: any other value is refused, never read as open
    for bad in ("invites", "", False, 0, None, [], {}):
        assert kernelgod.preview_snapshot(current, {"preview": "public", "page_only": True, "registration": bad}) == (
            None, f"public, but none is shown: install.json's registration is {bad!r}, not open or invite")
        with pytest.raises(installer.Refused, match="registration_unknown"):
            installer.registration_choice(None, {"registration": bad})
    snap, said = kernelgod.preview_snapshot(current, {"preview": "public", "registration": "invite",
                                                      "registration_contact": "two\nlines"})
    assert snap is None and said.endswith("registration_contact holds a newline, a control character or a format "
                                          "character"), said


def test_the_line_on_how_to_ask_for_an_invite_is_one_short_line_of_plain_text():
    line = 'Write to ann@example.org & say "hi" <3'
    choose = installer.registration_contact_choice
    assert choose(line, {}) == line and choose(None, {}) == ""
    assert choose(None, {"registration_contact": line}) == line                       # a rerun keeps it
    assert choose("", {"registration_contact": line}) == ""                           # an empty one removes it
    assert choose("  Écrivez à Ann  ", {}) == "Écrivez à Ann"
    assert choose("a" * 200, {}) == "a" * 200
    for bad in ("a" * 201, "two\nlines", "a\ttab", "nul\x00", "‮right to left", "zero​width"):
        with pytest.raises(installer.Refused, match="registration_contact_bad"):
            choose(bad, {})
    for odd in (5, False, None, []):
        with pytest.raises(installer.Refused, match="registration_contact_bad: .* is not text"):
            choose(None, {"registration_contact": odd})


def test_the_serve_gives_the_door_its_registration_with_the_preview(kg):
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    line = "Ask ann@example.org"
    sup, handler = _supervisor(kg, {"cpu_only": True, "preview": "public", "registration": "invite",
                                    "registration_contact": line})
    sup.show_preview()
    assert handler.preview is not None and (handler.preview_mode, handler.registration,
                                            handler.registration_contact) == ("public", "invite", line)
    sup, handler = _supervisor(kg, {"cpu_only": True, "preview": "link"})
    sup.show_preview()
    assert handler.preview is not None and (handler.registration, handler.registration_contact) == ("open", "")


def test_a_registration_value_the_serve_refuses_takes_no_sign_up_without_an_invite(kg, tmp_path, monkeypatch):
    """a "registration" in install.json that the installer would refuse fails closed
    for sign-up too. The serve shows no preview for it, so a sign-up with no invite is refused as under "invite",
    even at a door that showed a public preview open to sign-up just before, on a page-only personal studio, where
    open sign-up is allowed. The same door with a value it takes shows the preview and takes the sign-up."""
    root = release(kg, "r1", b"page one")
    snapshot_for(kg, root)
    srv = frontdoor.make_server("127.0.0.1", 0, frontdoor.Tokens(json.dumps({"owner": OWNER})), KEY, Hooks(),
                                guest_codes=True, people=door_people.People(tmp_path / "door"))
    frontdoor.serve_in_thread(srv)
    try:
        port, handler = srv.server_address[1], srv.RequestHandlerClass
        shown = door_preview.load(write_snapshot(tmp_path / "snapshot"), "r1").for_box(None)
        for bad in ("invites", False, None):
            frontdoor.show_preview(srv, shown, "public")            # open to sign-up, as before the bad value
            sup, _ = _supervisor(kg, {"cpu_only": True, "preview": "public", "page_only": True, "registration": bad})
            sup.door = srv
            sup.show_preview()
            assert handler.preview is None and "registration is" in sup.preview_said, (bad, sup.preview_said)
            status, session, said = post(port, frontdoor.JOIN, {"username": "ada", "password": PASSWORD})
            assert (status, session) == (400, None) and "invite" in said["error"], (bad, said)
        assert not handler.logins.taken("ada")
        sup, _ = _supervisor(kg, {"cpu_only": True, "preview": "public", "page_only": True})
        sup.door = srv
        sup.show_preview()
        assert handler.preview is not None
        assert post(port, frontdoor.JOIN, {"username": "ada", "password": PASSWORD})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_door_looks_for_the_snapshot_of_the_installs_own_arch(kg):
    """A box with a GPU shows the snapshot built for its GPU's arch, and one that names no arch, or something that is
    none, shows sm_90a's, as before the arch was a choice (door_preview.inputs_hash, kernelgod.preview_arch)."""
    root = release(kg, "r1", b"page one")
    current, link = kg / "current", {"preview": "link"}
    assert [kernelgod.preview_arch(c) for c in ({}, {"cpu_only": True, "arch": "sm_120a"}, {"arch": "sm_120a"},
                                                {"arch": "sm_120a\n"}, {"arch": 120})] == [
        "sm_90a", "sm_90a", "sm_120a", "sm_90a", "sm_90a"]
    snapshot_for(kg, root)                                              # sm_90a's, as every older install's
    assert kernelgod.preview_snapshot(current, link)[0] is not None
    assert kernelgod.preview_snapshot(current, {**link, "arch": "../x"})[0] is not None
    snap, said = kernelgod.preview_snapshot(current, {**link, "arch": "sm_120a"})
    assert snap is None and "preview-build" in said                     # not its arch's, so none is shown
    snapshot_for(kg, root, "sm_120a")
    assert kernelgod.preview_snapshot(current, {**link, "arch": "sm_120a"})[0] is not None
    assert kernelgod.preview_snapshot(current, link)[0] is None


def test_the_door_is_given_the_film_s_folder_and_a_value_that_is_none_reads_as_no_film(kg, tmp_path, monkeypatch,
                                                                                      capsys, door_globals_put_back):
    """The Welcome's film (studio/cloud/door_film.py): the door's start gives it KG_HOME/film, or the absolute folder
    install.json's welcome_film names, which a rerun of install keeps (installer.FILM_KEYS) and a rollback keeps as it
    is (installer.ROLLBACK_KEEPS, which _kg_update.keep_current_settings reads), and its own copies' folder in
    KG_HOME/door. Any other value, an explicit null and an outside address among them, reads as no film with one line
    in the log, and the door starts all the same: only an install.json with no welcome_film gets KG_HOME/film. A smoke's door, which reads the studio's door folder without writing, gets
    none. The supervisor's reload gives the door nothing new: its own thread checks the folder. The door knows whether
    the folder was named, since an install that named none and has no KG_HOME/film logs nothing about the film."""
    assert installer.FILM_KEYS == ("welcome_film",) and set(installer.FILM_KEYS) <= set(installer.ROLLBACK_KEEPS)
    made = []
    monkeypatch.setattr(frontdoor, "make_server", lambda *a, **k: made.append(k))
    monkeypatch.setattr(frontdoor, "serve_in_thread", lambda door: None)
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    absent = "(no welcome_film in install.json)"
    for given, folder in ((absent, kg / "film"), (None, None), ("/srv/kg-film", Path("/srv/kg-film")),
                          ("https://example.com/welcome.webm", None), ("film", None), (7, None), ("", None)):
        cfg = {"cpu_only": True, **({} if given is absent else {"welcome_film": given})}
        kernelgod.Supervisor(tmp_path / "current", kg / "data/kscope", kg / "logs", ports, cfg).start_door()
        assert (made[-1]["film_folder"], made[-1]["film_copies"]) == (folder, kg / "door/film-copies"), given
        assert made[-1]["film_named"] is (given is not absent), given
        said = capsys.readouterr().out.count("welcome_film is not an absolute folder, so the door shows no film")
        assert said == (folder is None), given
    smoke = kernelgod.Supervisor(tmp_path / "current", kg / "data/kscope", tmp_path / "smoke/logs", ports,
                                 {"cpu_only": True}, operator_paths={}, door_dir=kg / "door", people_read_only=True)
    smoke.start_door()
    assert made[-1]["film_folder"] is None
