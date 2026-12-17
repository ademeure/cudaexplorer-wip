"""The guests' way to the GPU on a self-host install.

The supervisor runs one KernelBox for the owner and every person, the install's own, with
`--storeless`, so it keeps no run of anyone's. Its tokens file holds the install's own tokens plus the
persons' token (`kscope-person`, tier person, with sub-clients), which the installer mints. Each
person's serve sends its GPU work there with a credential of its own person's, which the front makes from
that token, and the owner's root serve with its own token. The
KernelBox is faked except in the last test, which starts a real one as the supervisor would (it needs
KernelBox's `--storeless`, and it hides the GPU from that KernelBox).
"""
import http.server
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402

SHARED = {"arch": "sm_120a", "retention": "personal", "personal_kbox": "shared"}
PORTS = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}


@pytest.fixture
def kghome(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=False)
    installer.mint_personal_kbox_tokens(tmp_path / ".config/cudaexplorer")
    return tmp_path / "kg"


def cfgdir(tmp_path) -> Path:
    return tmp_path / ".config/cudaexplorer"


def agents(tmp_path) -> dict:
    """The install's own KernelBox tokens, the file every release reads."""
    return json.loads((cfgdir(tmp_path) / installer.KBOX_TOKENS).read_text())["agents"]


def person(tmp_path) -> dict:
    """The persons' token entry of its own file."""
    return json.loads((cfgdir(tmp_path) / installer.PERSON_TOKENS).read_text())["agents"][installer.PERSON_TOKEN]


def children(sup) -> dict:
    return {c.name: c for c in sup.children}


def supervisor(tmp_path, kghome, cfg, ports=PORTS):
    return kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports, cfg)


def test_kernelbox_runs_under_its_own_memory_cap(tmp_path, kghome, monkeypatch):
    """KernelBox runs in a scope of its own whose MemoryMax is 16 GiB, 6 GiB on a page-only studio, which
    several people share, and KG_KBOX_MEM_MAX wherever it is set; 0 is no cap and no scope,
    and a value that is no size stops the start."""
    monkeypatch.setattr(kernelgod, "child_scope", lambda cap=None: ["systemd-run", f"--property=MemoryMax={cap}", "--"])
    page_only = dict(SHARED, page_only=True)
    for cfg, setting, cap in ((SHARED, None, 16 << 30), (page_only, None, 6 << 30), (page_only, "10G", 10 << 30)):
        if setting is None:
            monkeypatch.delenv("KG_KBOX_MEM_MAX", raising=False)
        else:
            monkeypatch.setenv("KG_KBOX_MEM_MAX", setting)
        kb = children(supervisor(tmp_path, kghome, cfg))["kbox"]
        argv = kb.argv
        assert argv[:3] == ["systemd-run", f"--property=MemoryMax={cap}", "--"], (cfg, setting, argv[:3])
        assert argv[argv.index("--port") + 1] == "4" and "--storeless" in argv
        # the finished results it keeps for their callers hold at most a quarter of the cap
        assert kb.env["KBOX_MCP_BATCH_RESULT_MAX_BYTES"] == str(cap // 4)
    monkeypatch.setenv("KG_KBOX_MEM_MAX", "0")
    kb = children(supervisor(tmp_path, kghome, SHARED))["kbox"]
    assert "systemd-run" not in kb.argv and "KBOX_MCP_BATCH_RESULT_MAX_BYTES" not in kb.env
    monkeypatch.setenv("KG_KBOX_MEM_MAX", "6 gigs")
    with pytest.raises(SystemExit, match="KG_KBOX_MEM_MAX='6 gigs' is not a size like 8G"):
        supervisor(tmp_path, kghome, SHARED)


def test_a_personal_gpu_install_runs_one_storeless_kernelbox_for_the_owner_and_every_person(tmp_path, kghome):
    own = (cfgdir(tmp_path) / installer.KBOX_TOKENS).read_bytes()
    sup = supervisor(tmp_path, kghome, SHARED)
    kids = children(sup)
    assert set(kids) == {"viewer", "serve", "kbox"}
    kb = kids["kbox"]
    # the install's own port, storeless, so no store, no ephemeral recycle, no posture check
    argv = kb.argv
    assert argv[argv.index("--port") + 1] == "4" and "--storeless" in argv
    assert not {"--task-store", "--artifact-store", "--persistence-store", "--ephemeral", "--unhardened-host"} & set(argv)
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--gpu-concurrency") + 1] == "1"
    # its tokens file is the one the supervisor writes: the install's own tokens plus the persons'
    # token, marked so that each person sends a credential of their own, mode 600, while the file older
    # releases read stays as it was, without the persons' token, and the persons' own file has no mark
    shared = cfgdir(tmp_path) / installer.SHARED_TOKENS
    assert argv[argv.index("--tokens-file") + 1] == str(shared) and stat.S_IMODE(shared.stat().st_mode) == 0o600
    assert json.loads(shared.read_text())["agents"] == dict(agents(tmp_path), **{
        installer.PERSON_TOKEN: dict(person(tmp_path), person_credentials=True)})
    assert "person_credentials" not in person(tmp_path)
    assert (cfgdir(tmp_path) / installer.KBOX_TOKENS).read_bytes() == own and installer.PERSON_TOKEN not in agents(tmp_path)
    # no store or file root, the default warm reserve, its disk cache, and the owner's fair turns
    assert not {"KBOX_ONE_OFF_FILE_ROOT", "KBOX_LOCAL_WORKER_RESERVE", "KBOX_MCP_TASK_STORE"} & set(kb.env)
    assert kb.env["SASS_ORACLE_CACHE_DIR"] == str(kghome / "cache/sass-oracle")
    assert kb.env["KBOX_MCP_PRIORITY_SCHED"] == "1" and kb.env["KBOX_MCP_BATCH_PER_AGENT_CAP"] == "32"
    # every person shares the persons' token, so its GPU cap is six people's full shares of 3, and the
    # queue is deeper than that, so the cap binds first
    assert (kb.env["KBOX_MCP_GPU_PER_AGENT_CAP"], kb.env["KBOX_MCP_MAX_QUEUE"]) == ("18", "28")
    # and it keeps apart the 100 people the front is designed to hold connected, one id each, with room to spare
    assert int(kb.env["KBOX_MCP_SUBCLIENT_MAX"]) == kernelgod.KBOX_PEOPLE_LIVE >= 200
    # the serve gets the same KernelBox with the persons' token, from which its front makes each person's
    # own credential; the root keeps its own token
    serve = kids["serve"].env
    token = person(tmp_path)["token"]
    assert (serve["KSCOPE_PERSONAL_KBOX_URL"], serve["KSCOPE_PERSONAL_KBOX_TOKEN"]) == ("http://127.0.0.1:4/mcp", token)
    assert serve["KBOX_MCP_URL"] == "http://127.0.0.1:4/mcp"
    assert serve["KBOX_MCP_TOKEN"] == agents(tmp_path)["kscope-admin"]["token"] != token


def test_an_operators_share_per_person_reaches_the_kernelbox_and_unset_keeps_kernelboxs_default(
        tmp_path, kghome, monkeypatch, capsys):
    """KBOX_MCP_PERSON_GPU_CAP in the launcher's environment reaches the KernelBox child, which
    child_env would drop like every KBOX_MCP_ name; unset, the child has none and KernelBox's own
    default holds. Every other KBOX_MCP_ name is still dropped."""
    monkeypatch.delenv("KBOX_MCP_PERSON_GPU_CAP", raising=False)
    assert "KBOX_MCP_PERSON_GPU_CAP" not in children(supervisor(tmp_path, kghome, SHARED))["kbox"].env
    monkeypatch.setenv("KBOX_MCP_PERSON_GPU_CAP", " 5 ")
    monkeypatch.setenv("KBOX_MCP_STUDIO_GPU_CAP", "99")
    kids = children(supervisor(tmp_path, kghome, SHARED))
    assert kids["kbox"].env["KBOX_MCP_PERSON_GPU_CAP"] == "5"
    assert "KBOX_MCP_STUDIO_GPU_CAP" not in kids["kbox"].env
    assert "KBOX_MCP_PERSON_GPU_CAP" not in kids["serve"].env
    assert "KBOX_MCP_PERSON_GPU_CAP" not in capsys.readouterr().out
    # a value KernelBox would refuse at start-up is left out, with one line that says why
    for bad in ("0", "three", "-2", "2.5"):
        monkeypatch.setenv("KBOX_MCP_PERSON_GPU_CAP", bad)
        kids = children(supervisor(tmp_path, kghome, SHARED))
        assert "KBOX_MCP_PERSON_GPU_CAP" not in kids["kbox"].env, bad
        said = [line for line in capsys.readouterr().out.splitlines() if "KBOX_MCP_PERSON_GPU_CAP" in line]
        assert said == [f"cudaexplorer: KernelBox: KBOX_MCP_PERSON_GPU_CAP={bad!r} is not a whole number "
                        f"of at least 1, so it is left out and KernelBox's default holds"], said


def test_the_operators_undated_credentials_switch_is_recorded_at_install_and_every_launch_reads_that(
        tmp_path, kghome, monkeypatch):
    """KBOX_MCP_PERSON_UNDATED_CREDENTIALS in install.sh's environment is read as KernelBox reads it and recorded in
    install.json: exactly 1 records it, 0 drops it, unset keeps the earlier choice, and any other value, which
    KernelBox would read as off, drops it with one line that says the switch is off. The supervisor hands KernelBox
    alone what install.json says, whatever its own environment holds."""
    name, key = "KBOX_MCP_PERSON_UNDATED_CREDENTIALS", "person_undated_credentials"
    on = {key: True}
    # the systemd user service starts the supervisor with no such variable (_kg_service.py:unit_text), the
    # background process with the shell's, which may say anything
    for launch in (None, "1", "0"):
        if launch is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, launch)
        for cfg, switch in ((dict(SHARED, **on), "1"), (SHARED, None)):
            kids = children(supervisor(tmp_path, kghome, cfg))
            assert kids["kbox"].env.get(name) == switch, (launch, cfg)
            assert name not in kids["serve"].env and name not in kids["viewer"].env, (launch, cfg)
    for raw, old, recorded in (("1", {}, on), ("", on, on), ("0", on, {}), ("", {}, {})):   # "": unset or empty
        assert installer.undated_choice(raw, old) == (recorded, []), (raw, old)
    for bad in ("true", " 1", "1 ", "yes"):
        assert installer.undated_choice(bad, on) == ({}, [
            f"{name}={bad!r} is not 1, so the switch is off, as KernelBox reads every value but 1"]), bad


def test_an_operators_person_limits_reach_the_kernelbox_child_alone(tmp_path, kghome, monkeypatch):
    """The most GPU time one person's launch or profile may take is KernelBox's to hold, and
    child_env drops every KBOX_MCP_ name, so an operator's value reaches the KernelBox child through
    kbox_env. Unset, the names stay out and KernelBox's own defaults hold."""
    for name in kernelgod.OPERATOR_PERSON_LIMITS:
        monkeypatch.delenv(name, raising=False)
    kids = children(supervisor(tmp_path, kghome, SHARED))
    assert not set(kernelgod.OPERATOR_PERSON_LIMITS) & set(kids["kbox"].env)
    monkeypatch.setenv("KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S", " 5 ")
    monkeypatch.setenv("KBOX_MCP_PERSON_GPU_CALL_MAX_S", "30")
    kids = children(supervisor(tmp_path, kghome, SHARED))
    kb = kids["kbox"].env
    assert (kb["KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S"], kb["KBOX_MCP_PERSON_GPU_CALL_MAX_S"]) == ("5", "30")
    # the serve and the viewer never get them
    assert not set(kernelgod.OPERATOR_PERSON_LIMITS) & (set(kids["serve"].env) | set(kids["viewer"].env))


def test_a_page_only_gpu_studio_caps_each_power_phase_unless_its_operator_sets_the_cap(tmp_path, kghome,
                                                                                      monkeypatch, capsys):
    """On a public, page-only GPU studio, where everyone shares the one GPU, the KernelBox child gets the
    200 ms cap on each Power phase, so a Power press there holds the GPU briefly. An
    owner's own box gets none, even one whose invited people use its KernelBox, so KernelBox's bounds hold,
    and a cpu-only install has no GPU to cap. The operator's value wins on either kind, 0 removes the cap
    with no line, and one KernelBox's parser refuses is left out with a line, never passed on. No other
    child gets the name, even from the launcher's environment."""
    name = kernelgod.PHASE_CAP_ENV
    monkeypatch.delenv(name, raising=False)
    page = dict(SHARED, page_only=True)
    own = (SHARED, dict(SHARED, retention="shared"), dict(SHARED, personal_kbox="off"))
    for cfg, cap in ((page, "200"), *((cfg, None) for cfg in own)):
        kb = children(supervisor(tmp_path, kghome, cfg))["kbox"].env
        assert kb.get(name) == cap, cfg
    assert kernelgod.phase_cap(dict(page, cpu_only=True), {}) == ({}, [])
    from kernelbox.mcp.settings import Settings
    assert Settings.from_env({name: "200"}).phased_max_phase_ms == 200       # KernelBox starts with it
    monkeypatch.setenv(name, "1000")
    for cfg in (page, SHARED):
        kids = children(supervisor(tmp_path, kghome, cfg))
        assert kids["kbox"].env[name] == "1000", cfg
        assert name not in kids["serve"].env and name not in kids["viewer"].env
    monkeypatch.setenv(name, "0")
    capsys.readouterr()
    assert (name not in children(supervisor(tmp_path, kghome, page))["kbox"].env
            and name not in capsys.readouterr().out)
    monkeypatch.setenv(name, "5")
    capsys.readouterr()
    for cfg, cap, holds in ((page, "200", "the shared GPU's 200 ms holds"),
                            (SHARED, None, "KernelBox's default holds")):
        assert children(supervisor(tmp_path, kghome, cfg))["kbox"].env.get(name) == cap, cfg
        assert f"cudaexplorer: {name} is left out, so {holds}: " in capsys.readouterr().out, cfg


def test_the_operators_word_on_host_memory_reaches_kernelbox_alone_and_never_a_page_only_studios(
        tmp_path, kghome, monkeypatch, capsys):
    """KBOX_WORKER_PAGEABLE_ACCESS=allow in the launcher's environment is the owner's word that the box runs
    only their own kernels. It reaches the KernelBox child, with a line that says what it costs, and no other
    child, and that line says it is needed only where the worker cannot turn the driver's HMM off for itself and
    that a person's kernel is refused on every GPU with HMM on while it is set. A page-only studio's KernelBox
    never gets it, because signed people's kernels there can run through the shared serve, and the supervisor says
    its worker starts only where HMM is off or it turns HMM off for itself. Any other value is left out."""
    name = kernelgod.HOST_MEMORY_ENV
    page = dict(SHARED, page_only=True)
    monkeypatch.delenv(name, raising=False)
    for cfg in (SHARED, page):
        assert name not in children(supervisor(tmp_path, kghome, cfg))["kbox"].env, cfg
    monkeypatch.setenv(name, "allow")
    capsys.readouterr()
    kids = children(supervisor(tmp_path, kghome, SHARED))
    assert kids["kbox"].env[name] == "allow"
    assert name not in kids["serve"].env and name not in kids["viewer"].env
    said = capsys.readouterr().out
    assert f"cudaexplorer: KernelBox: {name}=allow, so its worker starts even on a GPU" in said
    assert "where the worker cannot turn that off for its own process" in said
    assert "while this is set, a person's kernel is refused on every GPU whose driver has HMM on" in said
    for retention in ("personal", "shared"):
        kids = children(supervisor(tmp_path, kghome, dict(page, retention=retention)))
        assert not [kid for kid in kids.values() if name in kid.env], retention
        said = capsys.readouterr().out
        assert f"cudaexplorer: WARNING: {name}=allow is not given to a page-only studio's KernelBox" in said, retention
        assert "where HMM is off, or where the worker turns it off for itself" in said, retention
    monkeypatch.setenv(name, "1")
    kids = children(supervisor(tmp_path, kghome, SHARED))
    assert not [kid for kid in kids.values() if name in kid.env]


def test_a_kernelbox_that_runs_peoples_kernels_never_lowers_its_workers_confinement(
        tmp_path, kghome, monkeypatch, capsys):
    """KBOX_WORKER_CONFINE reaches the KernelBox child alone. An install whose people run kernels (retention
    personal, or page-only) gives it none, so its storeless KernelBox starts workers only under their Landlock
    rule set, and leaves out the launcher's on, off or any other word with a WARNING line. An install for its owner
    alone gives "on", so a kernel below Landlock version 8 keeps the owner's GPU runs, or the launcher's exact "off"
    or "required"."""
    name = kernelgod.WORKER_CONFINE_ENV
    own = dict(SHARED, retention="shared")
    people = (SHARED, dict(SHARED, page_only=True), dict(SHARED, page_only=True, retention="shared"))
    monkeypatch.delenv(name, raising=False)
    for cfg in people:
        assert name not in children(supervisor(tmp_path, kghome, cfg))["kbox"].env, cfg
    assert children(supervisor(tmp_path, kghome, own))["kbox"].env[name] == "on"
    for cfg in people:
        for word in ("off", "on"):
            monkeypatch.setenv(name, word)
            capsys.readouterr()
            kids = children(supervisor(tmp_path, kghome, cfg))
            assert not [kid for kid in kids.values() if name in kid.env], (cfg, word)
            assert (f"cudaexplorer: WARNING: {name}={word} is not given to a KernelBox that runs people's kernels"
                    in capsys.readouterr().out), (cfg, word)
        monkeypatch.setenv(name, "yes")
        assert name not in children(supervisor(tmp_path, kghome, cfg))["kbox"].env, cfg
        assert f"cudaexplorer: WARNING: {name}=yes is not on, off or required" in capsys.readouterr().out, cfg
    monkeypatch.setenv(name, "off")
    kids = children(supervisor(tmp_path, kghome, own))
    assert kids["kbox"].env[name] == "off"
    assert name not in kids["serve"].env and name not in kids["viewer"].env
    assert f"cudaexplorer: KernelBox: {name}=off, so its workers run without" in capsys.readouterr().out
    for asked, word in (("required", "required"), ("yes", "on")):
        monkeypatch.setenv(name, asked)
        assert children(supervisor(tmp_path, kghome, own))["kbox"].env[name] == word, asked
    # the deploy-wide compute-sanitizer, whose own process around every person's worker but an NCU profile's or a
    # coredump run's holds no system call filter, likewise reaches no child of an install whose people run kernels,
    # and only the KernelBox child of one for its owner alone; the warning says why, whole, and names the workers it
    # would leave out
    monkeypatch.delenv(name, raising=False)
    sanitizer = kernelgod.WORKER_SANITIZER_ENVS[0]
    monkeypatch.setenv(sanitizer, "/opt/nvidia/compute-sanitizer/compute-sanitizer")
    for cfg in people:
        capsys.readouterr()
        kids = children(supervisor(tmp_path, kghome, cfg))
        assert not [kid for kid in kids.values() if sanitizer in kid.env], cfg
        assert (f"cudaexplorer: WARNING: {sanitizer} is not given to a KernelBox that runs people's kernels, because "
                "it would run every person's worker but an NCU profile's or a coredump run's under compute-sanitizer, "
                "whose own process holds no system call filter" in capsys.readouterr().out), (
            f"the sanitizer's warning is not SANITIZER_LEFT_OUT's words whole: {cfg}")
    kids = children(supervisor(tmp_path, kghome, own))
    assert kids["kbox"].env[sanitizer] and sanitizer not in kids["serve"].env and sanitizer not in kids["viewer"].env
    # its log setting alone starts no sanitizer, so its warning does not say it would
    monkeypatch.delenv(sanitizer)
    log = kernelgod.WORKER_SANITIZER_ENVS[2]
    monkeypatch.setenv(log, "/var/log/kbox/san.%p.log")
    capsys.readouterr()
    assert not [kid for kid in children(supervisor(tmp_path, kghome, people[0])).values() if log in kid.env]
    said = capsys.readouterr().out
    assert f"cudaexplorer: WARNING: {log} is not given to a KernelBox that runs people's kernels, which gets none" in said
    assert "would run every person's worker" not in said, said


def test_the_kernelbox_child_names_the_releases_commit_and_none_when_the_record_names_none(
        tmp_path, kghome, monkeypatch):
    """A release is no git checkout, so KernelBox learns the commit its code is from KBOX_CODE_COMMIT,
    which the supervisor gives its KernelBox child from the release's record: the commit the
    serve is stamped with. A release patched by hand stamps none, and a value the launcher's
    environment holds reaches no child, so KernelBox never reports a commit its code is not."""
    sha, later, inherited = "ab" * 20, "cd" * 20, "ef" * 20
    monkeypatch.setenv("KBOX_CODE_COMMIT", inherited)
    stamps = {"KSCOPE_DEPLOY_HOST": "selfhost", "KSCOPE_RELEASE_SHA": sha}
    monkeypatch.setattr(kernelgod, "release_stamps", lambda root: dict(stamps))
    sup = supervisor(tmp_path, kghome, SHARED)
    kids = children(sup)
    # no child inherits the launcher's value, and the KernelBox child alone is stamped, when it is started
    assert all("KBOX_CODE_COMMIT" not in c.env for c in kids.values())
    for child in kids.values():
        monkeypatch.setattr(child, "start", lambda: None)
    sup.start_child(kids["kbox"])
    sup.start_child(kids["viewer"])
    assert kids["kbox"].env["KBOX_CODE_COMMIT"] == sha
    assert "KBOX_CODE_COMMIT" not in kids["serve"].env and "KBOX_CODE_COMMIT" not in kids["viewer"].env
    # a child started after a hot update switched `current` carries the new release's commit
    stamps["KSCOPE_RELEASE_SHA"] = later
    sup.start_child(kids["kbox"])
    sup.start_child(kids["viewer"])
    assert kids["kbox"].env["KBOX_CODE_COMMIT"] == later
    assert "KBOX_CODE_COMMIT" not in kids["viewer"].env
    # and none once the release is patched by hand
    del stamps["KSCOPE_RELEASE_SHA"]
    sup.start_child(kids["kbox"])
    assert "KBOX_CODE_COMMIT" not in kids["kbox"].env
    assert all("KBOX_CODE_COMMIT" not in c.env for c in children(supervisor(tmp_path, kghome, SHARED)).values())


#: every setting a raised limit may become, in any child
RAISED = {name for kbox, serve in kernelgod.OPERATOR_LIMITS.values() for name in kbox + serve} | {
    "KBOX_ONE_OFF_MAX_OUTPUT_BYTES"}
ALL_RAISED = {"limit_eval_timeout_s": 120, "limit_run_total_bytes": 16 << 30}


def raised_in(child) -> dict:
    return {name: child.env[name] for name in RAISED if name in child.env}


def test_the_owners_raised_limits_reach_the_kernelbox_and_the_owners_serve_alone(tmp_path, kghome, monkeypatch, capsys):
    """install.json's two raised limits become settings of the KernelBox child and of the owner's
    serve, and of no other child. Unset or at its least, a key sets nothing, so the defaults hold. The run
    total never raises the KernelBox process's own most for an item's outputs (KBOX_ONE_OFF_MAX_OUTPUT_BYTES),
    which its person tier keeps. A rerun of install keeps the keys (installer.OPERATOR_LIMITS)."""
    assert set(installer.OPERATOR_LIMITS) == set(kernelgod.OPERATOR_LIMITS) == set(ALL_RAISED)
    monkeypatch.delenv("KBOX_ONE_OFF_MAX_OUTPUT_BYTES", raising=False)
    least = {key: least for key, (least, _most) in installer.OPERATOR_LIMITS.items()}
    for cfg in (SHARED, dict(SHARED, **least)):
        kids = children(supervisor(tmp_path, kghome, cfg))
        assert [raised_in(kids[name]) for name in ("kbox", "serve", "viewer")] == [{}, {}, {}], cfg
    kids = children(supervisor(tmp_path, kghome, dict(SHARED, **ALL_RAISED)))
    assert raised_in(kids["kbox"]) == {
        "KBOX_MCP_EVAL_TIMEOUT_MAX_S": "120", "KBOX_MCP_MAX_OUTPUT_BYTES": str(16 << 30)}
    assert raised_in(kids["serve"]) == {"KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S": "120",
                                        "KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES": str(16 << 30)}
    assert raised_in(kids["viewer"]) == {}
    # KernelBox's own parser takes what it is given, so the child starts
    from kernelbox.mcp.settings import Settings
    took = Settings.from_env(raised_in(kids["kbox"]))
    assert (took.eval_timeout_max_s, took.max_output_bytes) == (120.0, 16 << 30)
    # a key this install does not know, the dropped limit_return_default_bytes among them, sets nothing
    kids = children(supervisor(tmp_path, kghome, dict(SHARED, limit_return_default_bytes=64 << 20)))
    assert [raised_in(kid) for kid in kids.values()] == [{}] * len(kids)
    assert "limit_" not in capsys.readouterr().out


def test_a_reload_takes_an_edited_and_a_removed_limit_and_keeps_the_studios_kind(tmp_path, kghome, monkeypatch, capsys):
    """A reload reads the two keys afresh from install.json, so it takes a hand edit, and a removed key,
    a file that names no key or a deleted one is back at the default without a restart of the
    supervisor, never at the value the supervisor started with. A file that cannot be read as an object
    names no limit either: the read fails closed and refuses no reload. The studio's kind stays the one
    the supervisor started as: a page-only studio whose install.json no longer says so is still given
    none, because its serve still runs for every signed person."""
    monkeypatch.delenv("KBOX_ONE_OFF_MAX_OUTPUT_BYTES", raising=False)
    monkeypatch.setattr(kernelgod.Supervisor, "tick", lambda self, now: None)        # a reload starts no child here
    install_json = cfgdir(tmp_path) / "install.json"

    def reloaded(sup, content) -> dict:
        """The children's raised settings after a reload with install.json holding ``content`` (None: no file)."""
        if content is None:
            install_json.unlink()
        else:
            install_json.write_text(content if isinstance(content, str) else json.dumps(content))
        sup.reload()
        kids = children(sup)
        return {name: raised_in(kids[name]) for name in ("kbox", "serve")}

    none = {"kbox": {}, "serve": {}}
    ninety = {"kbox": {"KBOX_MCP_EVAL_TIMEOUT_MAX_S": "90"}, "serve": {"KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S": "90"}}
    started = dict(SHARED, limit_eval_timeout_s=120)
    install_json.write_text(json.dumps(started))
    sup = supervisor(tmp_path, kghome, started)
    assert raised_in(children(sup)["kbox"]) == {"KBOX_MCP_EVAL_TIMEOUT_MAX_S": "120"}
    assert reloaded(sup, dict(SHARED, limit_eval_timeout_s=90)) == ninety and sup.reloads == 1
    # a removed key, a file that holds no key, and a deleted file are each the default, never the start's 120
    for gone in (SHARED, {}, None):
        assert reloaded(sup, gone) == none, gone
        assert reloaded(sup, dict(SHARED, limit_eval_timeout_s=90)) == ninety
    # a file that cannot be read as an object names no limit, and says so. A reload goes on with one
    # that holds null, as it did before these limits
    capsys.readouterr()
    assert reloaded(sup, "null") == none
    assert "WARNING: install.json cannot be read (TypeError" in capsys.readouterr().out
    for broken in ("", "{", "[1]", None):
        # configure's own older read of such a file is not the limits', so the limits' read is asked alone
        sup.limits = {"limit_eval_timeout_s": 90}
        if broken is None:
            install_json.unlink()
            install_json.mkdir()            # a file's place taken by a folder: no file, so no key, and no warning
        else:
            install_json.write_text(broken)
        sup.take_limits()
        assert sup.limits == {}, broken
        assert ("WARNING: install.json cannot be read (" in capsys.readouterr().out) == (broken is not None), broken
    install_json.rmdir()
    # a page-only studio stays one until its supervisor restarts, whatever install.json says by then
    page_only = dict(SHARED, page_only=True, **ALL_RAISED)
    install_json.write_text(json.dumps(page_only))
    sup = supervisor(tmp_path, kghome, page_only)
    capsys.readouterr()
    assert reloaded(sup, dict(SHARED, page_only=False, **ALL_RAISED)) == none and sup.reloads == 1
    assert "is not applied on a page-only studio" in capsys.readouterr().out


def test_a_page_only_studio_is_given_no_raised_limit(tmp_path, kghome, monkeypatch, capsys):
    """Every signed person shares a page-only studio's one serve, whose KernelBox token is not of the person
    tier, so a raised limit there would be every person's. The supervisor gives none and says so."""
    monkeypatch.delenv("KBOX_ONE_OFF_MAX_OUTPUT_BYTES", raising=False)
    for retention in ("personal", "shared"):
        capsys.readouterr()
        kids = children(supervisor(tmp_path, kghome, dict(SHARED, page_only=True, retention=retention, **ALL_RAISED)))
        assert [raised_in(kid) for kid in kids.values()] == [{}] * len(kids), retention
        said = [line for line in capsys.readouterr().out.splitlines() if "limit_" in line]
        assert said == [f"cudaexplorer: WARNING: install.json's {key} is not applied on a page-only studio, where every "
                        f"signed person would get it, so the default, {installer.OPERATOR_LIMITS[key][0]}, holds"
                        for key in kernelgod.OPERATOR_LIMITS], said


@pytest.mark.parametrize("key,bad", [
    ("limit_eval_timeout_s", 121), ("limit_eval_timeout_s", 59), ("limit_eval_timeout_s", "120"),
    ("limit_eval_timeout_s", 90.5), ("limit_eval_timeout_s", True), ("limit_run_total_bytes", (1 << 40) + 1),
    ("limit_run_total_bytes", 1 << 20), ("limit_run_total_bytes", [1])])
def test_a_bad_raised_limit_is_left_out_with_a_warning(tmp_path, kghome, monkeypatch, capsys, key, bad):
    """KernelBox refuses a bad value at every start, and no value may lower a default, so a key that is not a
    whole number in its range sets nothing and the supervisor says which default holds."""
    monkeypatch.delenv("KBOX_ONE_OFF_MAX_OUTPUT_BYTES", raising=False)
    kids = children(supervisor(tmp_path, kghome, dict(SHARED, **{key: bad})))
    assert [raised_in(kid) for kid in kids.values()] == [{}] * len(kids)
    least, most = installer.OPERATOR_LIMITS[key]
    said = [line for line in capsys.readouterr().out.splitlines() if key in line]
    assert said == [f"cudaexplorer: WARNING: install.json's {key}={bad!r} is not a whole number from {least} to "
                    f"{most}, so it is left out and the default, {least}, holds"], said


@pytest.mark.parametrize("bad", ["0.5", "61", "ten", "nan"])
def test_an_operators_bad_person_limit_is_left_out_with_a_warning(tmp_path, kghome, monkeypatch, capsys, bad):
    """KernelBox refuses a value its settings parser does not take, at every start, so passing one
    on would crash-loop the KernelBox child. The supervisor asks that same parser first, leaves the
    value out, so KernelBox's default holds, and says which variable and why."""
    monkeypatch.setenv("KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S", bad)
    monkeypatch.setenv("KBOX_MCP_PERSON_GPU_CALL_MAX_S", "30")
    kb = children(supervisor(tmp_path, kghome, SHARED))["kbox"].env
    assert "KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S" not in kb and kb["KBOX_MCP_PERSON_GPU_CALL_MAX_S"] == "30"
    out = capsys.readouterr().out
    assert "cudaexplorer: KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S is left out, so KernelBox's default holds: " in out
    assert f"KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S={bad}" in out or repr(bad) in out


def test_a_person_limit_an_older_kernelbox_lacks_is_left_out_with_a_warning(tmp_path, kghome, monkeypatch,
                                                                         capsys):
    """A rollback to a KernelBox that predates a setting, with the operator's variable still set:
    the supervisor cannot ask that KernelBox's parser about it, so it leaves the variable out with
    one line rather than failing to start, and still passes on the settings that KernelBox has."""
    from kernelbox.mcp import settings as kbox_settings
    monkeypatch.setattr(kbox_settings, "FIELDS", tuple(
        f for f in kbox_settings.FIELDS if "KBOX_MCP_PERSON_GPU_CALL_MAX_S" not in f.env))
    monkeypatch.setenv("KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S", "5")
    monkeypatch.setenv("KBOX_MCP_PERSON_GPU_CALL_MAX_S", "30")
    kb = children(supervisor(tmp_path, kghome, SHARED))["kbox"].env
    assert "KBOX_MCP_PERSON_GPU_CALL_MAX_S" not in kb and kb["KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S"] == "5"
    assert ("cudaexplorer: KBOX_MCP_PERSON_GPU_CALL_MAX_S is left out, because this KernelBox has no "
            "such setting") in capsys.readouterr().out


def test_every_gpu_install_runs_its_kernelbox_storeless_and_only_shared_guests_get_the_persons_token(
        tmp_path, kghome):
    for cfg in (dict(SHARED, retention="shared"), dict(SHARED, personal_kbox="off"),
                {k: v for k, v in SHARED.items() if k != "personal_kbox"}):
        kids = children(supervisor(tmp_path, kghome, cfg))
        assert set(kids) == {"viewer", "serve", "kbox"} and "--storeless" in kids["kbox"].argv, cfg
        assert not {"KSCOPE_PERSONAL_KBOX_URL", "KSCOPE_PERSONAL_KBOX_TOKEN"} & set(kids["serve"].env), cfg
        # and its KernelBox takes no persons' token
        assert json.loads((cfgdir(tmp_path) / installer.SHARED_TOKENS).read_text())["agents"] == agents(tmp_path), cfg
    assert set(children(supervisor(tmp_path, kghome, dict(SHARED, cpu_only=True)))) == {"viewer", "serve"}
    # an older install.json's persons' port is no port of the supervisor's now
    assert set(kernelgod.ports_for(dict(SHARED, personal_kbox_port=8802))) == {"door", "serve", "viewer", "kbox"}


def test_an_older_install_s_own_kernelbox_for_its_guests_becomes_the_shared_one_after_a_hot_update(
        tmp_path, kghome, capsys):
    """A hot update runs no installer, so install.json still says "own" with a persons' port, and
    there is no persons' token yet: the supervisor starts the shared KernelBox, mints the token once,
    in a file of its own, and keeps it. The tokens file older releases read stays exactly as it was,
    so a release that takes over again (an older updater's restore, or a rollback) finds nothing of
    it there. A persons' token that fails the checks is refused by name, never replaced, since the
    running serve may hold it."""
    kfile = cfgdir(tmp_path) / installer.KBOX_TOKENS
    pfile = cfgdir(tmp_path) / installer.PERSON_TOKENS
    pfile.unlink()
    old_persons = cfgdir(tmp_path) / installer.PERSONAL_KBOX_TOKENS
    installer.write_private(old_persons, '{"agents": {}}')
    before = kfile.read_bytes()
    own = dict(SHARED, personal_kbox="own", personal_kbox_port=5)
    sup = supervisor(tmp_path, kghome, own)
    assert set(children(sup)) == {"viewer", "serve", "kbox"}
    assert kfile.read_bytes() == before
    minted = person(tmp_path)
    assert minted["tier"] == "person" and stat.S_IMODE(pfile.stat().st_mode) == 0o600
    assert children(sup)["serve"].env["KSCOPE_PERSONAL_KBOX_TOKEN"] == minted["token"]
    supervisor(tmp_path, kghome, own)
    assert person(tmp_path) == minted and kfile.read_bytes() == before and old_persons.read_text() == '{"agents": {}}'
    agent = agents(tmp_path)["agent"]["token"]
    for spoil, says in ((dict(tier="admin"), "is not tier person"), (dict(subclients=False), "does not allow sub-clients"),
                        (dict(token=agent), "equals another of this install's KernelBox tokens")):
        entry = {"agents": {installer.PERSON_TOKEN: dict(minted, **spoil)}}
        installer.write_private(pfile, json.dumps(entry))
        with pytest.raises(SystemExit) as e:
            supervisor(tmp_path, kghome, own)
        err = capsys.readouterr().err
        assert e.value.code == kernelgod.EX_CONFIG and says in err and "nothing was started" in err, err
        assert json.loads(pfile.read_text()) == entry and agent not in err and kfile.read_bytes() == before


def test_the_installer_mints_the_persons_token_in_a_file_of_its_own(tmp_path):
    cfg = tmp_path / "cfg"
    assert installer.mint_secrets(cfg, cpu_only=False) == ["studio.json", installer.KBOX_TOKENS]
    kfile, pfile = cfg / installer.KBOX_TOKENS, cfg / installer.PERSON_TOKENS
    own, held = json.loads(kfile.read_text())["agents"], kfile.read_bytes()
    assert not pfile.exists()                        # the installer adds it only at the switch
    assert installer.mint_personal_kbox_tokens(cfg) is True
    entry = json.loads(pfile.read_text())["agents"][installer.PERSON_TOKEN]
    assert kfile.read_bytes() == held and stat.S_IMODE(pfile.stat().st_mode) == 0o600
    assert (entry["tier"], entry["subclients"]) == ("person", True) and "fair" not in entry
    studio = json.loads((cfg / "studio.json").read_text())
    theirs = {e["token"] for e in own.values()} | {studio["owner"], studio["actor_key"]} | {
        e["token"] for e in studio["agents"].values()}
    assert entry["token"] not in theirs and installer.person_token(pfile, kfile) == entry["token"]
    assert {installer.PERSON_TOKENS, installer.SHARED_TOKENS, installer.PERSONAL_KBOX_TOKENS} <= set(installer.CONFIG_FILES)
    # the old persons' KernelBox's own file is neither made nor read
    assert not (cfg / installer.PERSONAL_KBOX_TOKENS).exists()
    # a rerun keeps it; one the checks refuse is made anew, and the install's own file stays
    assert installer.mint_personal_kbox_tokens(cfg) is False
    for spoil in (dict(entry, tier="standard"), dict(entry, tier="admin"), dict(entry, subclients=False),
                  dict(entry, token=own["agent"]["token"]), dict(entry, token=""), entry["token"]):
        installer.write_private(pfile, json.dumps({"agents": {installer.PERSON_TOKEN: spoil}}))
        with pytest.raises(installer.Refused):
            installer.person_token(pfile, kfile)
        assert installer.mint_personal_kbox_tokens(cfg) is True
        made = json.loads(pfile.read_text())["agents"][installer.PERSON_TOKEN]
        assert made["token"] not in (entry["token"], own["agent"]["token"]) and kfile.read_bytes() == held
        installer.person_token(pfile, kfile)
    for tier in ("Person", " person "):              # KernelBox reads a tier without regard to case or spaces
        installer.write_private(pfile, json.dumps({"agents": {installer.PERSON_TOKEN: dict(entry, tier=tier)}}))
        assert installer.person_token(pfile, kfile) == entry["token"]
    # an own tokens file that cannot be read leaves nothing to check the persons' token against
    with pytest.raises(installer.Refused, match="is unreadable, so the persons' token cannot be checked"):
        installer.person_token(pfile, cfg / "missing.json")
    # an install whose guests use no KernelBox of its own loses the token, and nothing else
    assert installer.mint_personal_kbox_tokens(cfg, want=False) is True
    assert not pfile.exists() and kfile.read_bytes() == held
    assert installer.mint_personal_kbox_tokens(cfg, want=False) is False
    assert installer.mint_personal_kbox_tokens(tmp_path / "cpu-only", want=False) is False   # no file at all


def test_a_rerun_moves_a_persons_token_out_of_the_installs_own_tokens_file(tmp_path):
    """This branch first kept the persons' token in kbox-server-tokens.json, which older releases read
    as a standard token. The installer's switch takes it out of there, whether or not the guests keep
    one, and the persons' token is then the file of its own's."""
    cfg = tmp_path / "cfg"
    installer.mint_secrets(cfg, cpu_only=False)
    kfile, pfile = cfg / installer.KBOX_TOKENS, cfg / installer.PERSON_TOKENS
    own = json.loads(kfile.read_text())
    for want in (True, False):
        old = {"agents": dict(own["agents"], **{installer.PERSON_TOKEN: installer.person_token_entry()})}
        installer.write_private(kfile, json.dumps(old))
        assert installer.mint_personal_kbox_tokens(cfg, want=want) is True
        assert json.loads(kfile.read_text()) == own and stat.S_IMODE(kfile.stat().st_mode) == 0o600
        assert pfile.exists() is want
        if want:
            assert installer.person_token(pfile, kfile) != old["agents"][installer.PERSON_TOKEN]["token"]
    # and the supervisor's KernelBox never takes the old entry
    installer.mint_personal_kbox_tokens(cfg)
    installer.write_private(kfile, json.dumps({"agents": dict(own["agents"], **{installer.PERSON_TOKEN: {
        "token": "left-behind", "tier": "person", "subclients": True}})}))
    installer.write_shared_tokens(tmp_path / "shared.json", kfile, pfile)
    shared = json.loads((tmp_path / "shared.json").read_text())["agents"]
    assert shared == dict(own["agents"], **{installer.PERSON_TOKEN: dict(
        json.loads(pfile.read_text())["agents"][installer.PERSON_TOKEN], person_credentials=True)})


def test_a_persons_token_file_others_could_read_gets_a_new_token_at_the_switch(tmp_path):
    """A persons' token in a file others could read may be known, so the installer's switch makes a
    new one, in a file of mode 600. The supervisor's start, which may not change a token the running
    serve holds, leaves it as it is."""
    cfg = tmp_path / "cfg"
    installer.mint_secrets(cfg, cpu_only=False)
    installer.mint_personal_kbox_tokens(cfg)
    kfile, pfile = cfg / installer.KBOX_TOKENS, cfg / installer.PERSON_TOKENS
    before = pfile.read_bytes()
    pfile.chmod(0o644)
    assert installer.set_person_token(pfile, kfile, True, repair=False) is False
    assert stat.S_IMODE(pfile.stat().st_mode) == 0o644 and pfile.read_bytes() == before
    assert installer.mint_personal_kbox_tokens(cfg) is True
    assert stat.S_IMODE(pfile.stat().st_mode) == 0o600 and pfile.read_bytes() != before
    installer.person_token(pfile, kfile)
    assert installer.mint_personal_kbox_tokens(cfg) is False


def test_a_smoke_runs_kernelbox_with_a_persons_token_of_its_own(tmp_path, kghome, monkeypatch):
    """The installer smokes before it switches, while the running serve holds the install's persons'
    token, so the smoke neither reads nor makes it: KernelBox reads a tokens file of the smoke's own,
    the install's own tokens plus the smoke's own persons' token (none when the guests will not use
    it), and both files go when the smoke ends."""
    live, pfile = cfgdir(tmp_path) / installer.KBOX_TOKENS, cfgdir(tmp_path) / installer.PERSON_TOKENS
    pfile.unlink()                                           # a first install has none yet
    held = live.read_bytes()
    started = []

    class Started(Exception):
        pass

    class Supervisor(kernelgod.Supervisor):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            kb = children(self)["kbox"]
            copy = Path(kb.argv[kb.argv.index("--tokens-file") + 1])
            started.append((self, copy, json.loads(copy.read_text())["agents"], stat.S_IMODE(copy.stat().st_mode)))
            raise Started
    monkeypatch.setattr(kernelgod, "Supervisor", Supervisor)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod.signal, "signal", lambda *args: None)

    def smoke(guests):
        with pytest.raises(Started):
            kernelgod.cmd_smoke(SimpleNamespace(root=str(tmp_path / "current"), cpu_only=False, arch="sm_120a",
                                                retention="personal", empty_store=True,
                                                personal_kbox=json.dumps(guests)))
        return started[-1]
    sup, copy, seen, mode = smoke({"personal_kbox": "shared"})
    own = json.loads(held)["agents"]
    assert copy == sup.kbox_tokens and copy.parent.name.startswith("smoke-") and mode == 0o600
    assert sup.person_tokens.parent == copy.parent
    assert {k: v for k, v in seen.items() if k != installer.PERSON_TOKEN} == own
    assert seen[installer.PERSON_TOKEN]["tier"] == "person"
    assert children(sup)["serve"].env["KSCOPE_PERSONAL_KBOX_TOKEN"] == seen[installer.PERSON_TOKEN]["token"]
    assert live.read_bytes() == held and not pfile.exists() and not copy.exists() and not sup.person_tokens.exists()
    # the install's own persons' token never reaches a smoke, and guests with none get none
    installer.mint_personal_kbox_tokens(cfgdir(tmp_path))
    mine = person(tmp_path)["token"]
    assert smoke({"personal_kbox": "shared"})[2][installer.PERSON_TOKEN]["token"] != mine
    sup, copy, seen, _ = smoke({"personal_kbox": "off"})
    assert seen == own and "KSCOPE_PERSONAL_KBOX_TOKEN" not in children(sup)["serve"].env and not copy.exists()
    assert person(tmp_path)["token"] == mine and live.read_bytes() == held


def test_a_smoke_and_a_rollback_carry_the_undated_switch_the_install_records(tmp_path, kghome, monkeypatch):
    """The installer smokes the undated switch it is about to record (undated_choice), not the running install's,
    and names none when neither this run nor the last one turned it on, as a release from before the option needs;
    a rollback keeps the switch as the install.json in use has it. The names are written out, so
    the test reads them on any tree."""
    name, key = "KBOX_MCP_PERSON_UNDATED_CREDENTIALS", "person_undated_credentials"
    switches = []

    class Started(Exception):
        pass

    class Supervisor(kernelgod.Supervisor):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            switches.append(children(self)["kbox"].env.get(name))
            raise Started
    monkeypatch.setattr(kernelgod, "Supervisor", Supervisor)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod.signal, "signal", lambda *args: None)
    monkeypatch.delenv(name, raising=False)
    for recorded in (SHARED, dict(SHARED, **{key: True})):
        monkeypatch.setattr(kernelgod, "settings", lambda recorded=recorded: dict(recorded))
        for chosen, switch in ((None, "1" if key in recorded else None), ("on", "1"), ("off", None)):
            with pytest.raises(Started):
                kernelgod.cmd_smoke(SimpleNamespace(root=str(tmp_path / "current"), cpu_only=False, arch="sm_120a",
                                                    retention=None, empty_store=True, personal_kbox=None,
                                                    undated_credentials=chosen))
            assert switches[-1] == switch, (recorded, chosen)
    assert key in installer.ROLLBACK_KEEPS
    seen = []
    monkeypatch.setattr(installer, "kernelgod", lambda *args, **kw: seen.append(args))
    installer.smoke(tmp_path, {}, False, "sm_90a")
    assert "--undated-credentials" not in seen[-1]
    for undated, word in ((True, "on"), (False, "off")):
        installer.smoke(tmp_path, {}, False, "sm_90a", undated=undated)
        assert seen[-1][-2:] == ("--undated-credentials", word)


class _FakeKbox(http.server.BaseHTTPRequestHandler):
    """A KernelBox stand-in that answers server_status with ``reply`` and records each request's headers."""
    seen: list = []
    reply: "tuple[int, dict]" = (200, {})

    def do_POST(self):
        self.seen.append(({k.lower(): v for k, v in self.headers.items()}, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        code, status = self.reply
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": status}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.mark.linux
def test_the_persons_probe_asks_server_status_as_a_sub_client_of_the_persons_token(tmp_path, kghome):
    """What `cudaexplorer status` and the smoke ask: server_status with no MCP session, under the persons'
    token and a sub-client of its own (a person-tier call needs one), and storeless must be true."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeKbox)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    token = person(tmp_path)["token"]
    try:
        for reply, up in (((200, {"storeless": True, "ephemeral": False}), True),
                          ((200, {"storeless": False}), False), ((200, {"ephemeral": True}), False),
                          ((403, {"storeless": True}), False)):
            _FakeKbox.reply, _FakeKbox.seen = reply, []
            assert kernelgod.persons_kbox_up(port) is up, reply
            (headers, body), = _FakeKbox.seen
            assert headers["authorization"] == f"Bearer {token}" and headers["x-kbox-client"] == kernelgod.PROBE_CLIENT
            assert "mcp-session-id" not in headers and body["params"]["name"] == "server_status"
        # the owner's token goes as the token itself
        _FakeKbox.reply, _FakeKbox.seen = (200, {"storeless": True}), []
        assert kernelgod.kbox_status(port, "t") == {"storeless": True}
        assert "x-kbox-client" not in _FakeKbox.seen[0][0]
    finally:
        srv.shutdown()
        srv.server_close()
    # no persons' token, or a closed port, is no answer
    (cfgdir(tmp_path) / installer.PERSON_TOKENS).unlink()
    _FakeKbox.seen = []
    assert kernelgod.persons_kbox_up(port) is False and _FakeKbox.seen == []
    assert kernelgod.kbox_status(port, "t") == {}


def test_status_names_the_shared_kernelbox_and_whether_it_answers_the_persons_token(kghome, monkeypatch, capsys):
    not_ready = kernelgod.not_ready
    monkeypatch.setattr(kernelgod, "settings", lambda: SHARED)
    log = kghome / "logs/kbox.log"
    head = ("guests' GPU work goes to the install's own KernelBox on 127.0.0.1:8801, which keeps no runs "
            "(storeless), as clients of the persons' token")
    tail = "; the owner's runs and the guests' take turns in its one GPU queue"
    for record, answer, says in (({"door_id": "x"}, True, ", which it answers"),
                                 ({"door_id": "x"}, False, f", which it does not answer (its log: {log})"),
                                 (None, None, "")):
        asked, seen = [], []
        monkeypatch.setattr(kernelgod, "supervisor_record", lambda record=record: record)
        monkeypatch.setattr(kernelgod, "not_ready", lambda *a: seen.append(a[4]) or [])
        monkeypatch.setattr(kernelgod, "persons_kbox_up", lambda port: asked.append(port) or answer)
        kernelgod.cmd_status(None)
        assert json.loads(capsys.readouterr().out)["guests_gpu"] == head + says + tail
        # asked once, on the install's KernelBox port, and only while a supervisor runs
        assert asked == ([8801] if record else []) and seen == ([answer] if record else [])
    assert installer.guests_gpu(dict(SHARED, kbox_port=4)) == head.replace("8801", "4") + tail
    assert installer.guests_gpu(dict(SHARED, personal_kbox="own")) == head + tail
    # the start's wait names the persons' token only when KernelBox itself answers
    for name in ("door_ready", "port_is_ours", "serve_ready", "viewer_ready", "kbox_ready"):
        monkeypatch.setattr(kernelgod, name, lambda *a: True)
    sec = kernelgod.read_secrets()
    persons = [f"{installer.PERSONS_KBOX} (KernelBox does not answer the persons' token as a storeless "
               f"KernelBox; its log: {log})"]
    assert not_ready(PORTS, SHARED, sec, "x", False) == persons
    assert not_ready(PORTS, SHARED, sec, "x", True) == []
    monkeypatch.setattr(kernelgod, "persons_kbox_up", lambda port: port == 4)
    assert not_ready(PORTS, SHARED, sec, "x") == [] and not_ready(dict(PORTS, kbox=5), SHARED, sec, "x") == persons
    assert not_ready(PORTS, dict(SHARED, personal_kbox="off"), sec, "x", False) == []
    monkeypatch.setattr(kernelgod, "kbox_ready", lambda *a: False)
    assert not_ready(PORTS, SHARED, sec, "x", False) == ["KernelBox"]


def test_a_reload_that_would_refuse_the_persons_token_keeps_every_child_running(tmp_path, kghome, capsys):
    """configure() refuses a bad persons' token only after reload() stopped every child, and the unit
    would not restart an EX_CONFIG exit, so reload() checks it first."""
    sup = supervisor(tmp_path, kghome, SHARED)
    before = sup.children
    pfile = cfgdir(tmp_path) / installer.PERSON_TOKENS
    tokens = json.loads(pfile.read_text())
    tokens["agents"][installer.PERSON_TOKEN]["tier"] = "admin"
    installer.write_private(pfile, json.dumps(tokens))
    sup.reload()
    assert sup.children is before and sup.reloads == 0
    said = capsys.readouterr()
    assert "so the reload is refused, and every child keeps running as it was" in said.err, said
    assert "is not tier person" in said.err and "nothing was started" not in said.out + said.err


def test_the_tokens_file_older_releases_read_never_holds_the_persons_token(tmp_path, kghome):
    """A KernelBox from before the person tier reads tier person as standard, so the tokens file it
    reads never holds the persons' token, whatever this release's supervisor, installer or rollback
    did: one that takes over again, by a rollback or an older updater's restore, finds the install's
    own tokens as they were, and nothing of it needs taking out."""
    kfile = cfgdir(tmp_path) / installer.KBOX_TOKENS
    before = kfile.read_bytes()
    (cfgdir(tmp_path) / installer.PERSON_TOKENS).unlink()
    supervisor(tmp_path, kghome, dict(SHARED, personal_kbox="own", personal_kbox_port=5))
    installer.mint_personal_kbox_tokens(cfgdir(tmp_path))
    kernelgod.prepare_home()
    kernelgod.finish_rollback({"restore": False, "from": "b", "to": "a", "install_json": None})
    assert kfile.read_bytes() == before and installer.PERSON_TOKEN not in agents(tmp_path)
    assert person(tmp_path)["tier"] == "person"


@pytest.mark.linux
def test_a_clear_removes_the_old_persons_kernelbox_s_memory_files_only_when_no_server_holds_the_port(
        tmp_path, monkeypatch):
    """An older release's ephemeral KernelBox left its port's temp directory in /dev/shm, and standbys
    their scratch directories. The clear removes them, but only while it holds the port's lock, which it
    leaves in place, and never another port's whose number starts the same. A standby counts as exited
    only where this process sees every process."""
    import fcntl
    from rsi_core import pidreclaim
    uid, port = os.getuid(), 880
    base, lock = f"kbox-mcp-{uid}-{port}", tmp_path / f"kbox-mcp-{uid}-{port}.lock"
    dead = next(pid for pid in range(4_000_000, 4_100_000) if not Path(f"/proc/{pid}").exists())
    (tmp_path / base).mkdir()
    (tmp_path / base / "a-persons-file").write_text("x")
    lock.touch()
    for name in (f"{base}.standby-{dead}-abc", f"{base}.standby-{os.getpid()}-def", f"kbox-mcp-{uid}-8802"):
        (tmp_path / name).mkdir()
    with open(lock, "rb") as held:                                   # a server still serves the port
        fcntl.flock(held, fcntl.LOCK_EX)
        kernelgod.clear_ephemeral_shm(port, tmp_path)
        assert (tmp_path / base / "a-persons-file").exists()
    monkeypatch.setattr(pidreclaim, "sees_all_processes", lambda: False)
    kernelgod.clear_ephemeral_shm(port, tmp_path)
    assert not (tmp_path / base).exists() and (tmp_path / f"{base}.standby-{dead}-abc").exists()
    monkeypatch.setattr(pidreclaim, "sees_all_processes", lambda: True)
    kernelgod.clear_ephemeral_shm(port, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        lock.name, f"{base}.standby-{os.getpid()}-def", f"kbox-mcp-{uid}-8802"]
    lock.unlink()                                                    # a server makes its directory only
    (tmp_path / base).mkdir()                                        # once it holds the lock, so with no
    kernelgod.clear_ephemeral_shm(port, tmp_path)                    # lock the clear leaves everything
    assert (tmp_path / base).exists()


def test_a_supervisor_start_sweeps_the_old_persons_port_install_json_still_names(tmp_path, kghome, monkeypatch):
    """A hot update over "own" keeps personal_kbox_port in install.json, and an old supervisor killed
    before its own stop left that KernelBox's files in /dev/shm. Each start sweeps that port (a
    no-op once it is clean), and only for a shared or "own" install that names one."""
    uid, port = os.getuid(), installer.free_port()
    base = f"kbox-mcp-{uid}-{port}"

    def left():
        (tmp_path / f"{base}.lock").touch()
        (tmp_path / base).mkdir(exist_ok=True)
        (tmp_path / base / "a-persons-file").write_text("x")
    for cfg, swept in ((dict(SHARED, personal_kbox="own", personal_kbox_port=port), True),
                       (dict(SHARED, personal_kbox_port=port), True), (dict(SHARED), False),
                       (dict(SHARED, personal_kbox="off", personal_kbox_port=port), False),
                       (dict(SHARED, personal_kbox="own", personal_kbox_port=port, cpu_only=True), False),
                       (dict(SHARED, personal_kbox="own", personal_kbox_port=str(port)), False)):
        left()
        kernelgod.sweep_old_persons_shm(cfg, tmp_path)
        assert (tmp_path / base).exists() is not swept and (tmp_path / f"{base}.lock").exists(), cfg
    # and `cudaexplorer run` sweeps before it starts anything

    class Swept(Exception):
        pass
    seen = []
    monkeypatch.setattr(kernelgod, "settings", lambda: dict(SHARED, personal_kbox="own", personal_kbox_port=port))
    monkeypatch.setattr(kernelgod, "check_ports", lambda *a: None)
    monkeypatch.setattr(kernelgod, "Supervisor", lambda *a, **kw: pytest.fail("started before the sweep"))
    monkeypatch.setattr(kernelgod, "sweep_old_persons_shm", lambda cfg: seen.append(cfg) or (_ for _ in ()).throw(Swept))
    with pytest.raises(Swept):
        kernelgod.cmd_run(SimpleNamespace())
    assert seen[0]["personal_kbox_port"] == port


def test_the_installer_counts_its_service_as_its_own_when_only_the_persons_kernelbox_is_down(tmp_path, monkeypatch):
    """A missing or broken persons' token leaves only that unanswered, and the rerun that repairs it must
    still see the door's port as its own service's. An older release's status names its own persons'
    KernelBox the same way."""
    current = tmp_path / "current"
    (current / "repo/studio/cloud/selfhost").mkdir(parents=True)
    (current / "repo/studio/cloud/selfhost/kernelgod.py").write_text("")
    persons_down = json.dumps({"not_answering": [f"{installer.PERSONS_KBOX} (its log: x)"]})
    for code, out, ours in ((0, "{}", (True, True)), (3, persons_down, (True, False)),
                            (3, json.dumps({"not_answering": ["CUDA Explorer", f"{installer.PERSONS_KBOX} (its log: x)"]}),
                             (False, False)),
                            (3, json.dumps({"not_answering": ["the supervisor"]}), (False, False)),
                            (3, json.dumps({"not_answering": []}), (False, False)), (3, "not json", (False, False)),
                            (3, "[]", (False, False))):
        monkeypatch.setattr(installer, "kernelgod", lambda *a, code=code, out=out, **kw: subprocess.CompletedProcess(
            a, code, out, ""))
        assert installer.service_up(current, {}) == ours, out


def _kernelbox_door(credential, token) -> tuple:
    """(status, code) of one request bearing ``credential`` at a KernelBox's own auth middleware, in this
    process, whose persons' token ``token`` is marked as the supervisor marks it: (200, None) when it reaches
    the server behind the door."""
    import asyncio
    from kernelbox.mcp import auth
    from kernelbox.mcp.state import ServerState
    tokens = auth.parse_tokens_json({"agents": {installer.PERSON_TOKEN: {
        "token": token, "tier": "person", "subclients": True, "person_credentials": True}}})
    reached, sent = [], []

    async def server(scope, receive, send):
        reached.append(True)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    state = ServerState()
    try:
        door = auth.make_auth_app(state, server, tokens)
        asyncio.run(door({"type": "http", "method": "POST", "path": "/mcp", "query_string": b"",
                          "headers": [(b"authorization", f"Bearer {credential}".encode())]}, receive, send))
    finally:
        state.close()
    if reached:
        return 200, None
    body = json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))
    return sent[0]["status"], body.get("code")


def test_kernelscope_makes_each_persons_credential_as_kernelbox_checks_it():
    """The front makes each person's KernelBox credential until a date (private_remote.person_credential) and
    KernelBox checks it (auth.person_dated_mac): two copies of one formula in two units, held together here,
    where both may be imported. KernelBox's own door runs the front's credential until its date and refuses it
    after with person_credential_expired. It takes a date as far ahead as the front makes one (a day,
    private_remote.CREDENTIAL_LIFE_S) and six hours more, for a clock set back since, and refuses one further. A person with no client id,
    or an install with no persons' KernelBox, gets no credential, so that serve is GPU-off."""
    from kernelbox.mcp import auth
    from lineinfo_split.serve import private_remote
    url, token, client = "http://127.0.0.1:4/mcp", "persons-token-stand-in", "k-" + "0123456789abcdef" * 2
    now = int(time.time())
    furthest = now + private_remote.CREDENTIAL_LIFE_S + 6 * 3600
    for until in (now + 600, furthest - 60):
        assert _kernelbox_door(private_remote.person_credential(token, client, until), token) == (200, None), until
    for until in (now - 1, now - 86400, furthest + 600):
        assert _kernelbox_door(private_remote.person_credential(token, client, until), token) == (
            401, "person_credential_expired"), until
    until = now + 86400
    credential = private_remote.person_credential(token, client, until)
    assert credential == f"kp-{client}.{until:010d}.{auth.person_dated_mac(token, client, until)}"
    assert private_remote.person_kbox((url, token), client, until) == (url, credential)
    for people, who in (((url, token), None), (("", token), client), ((url, ""), client)):
        assert private_remote.person_kbox(people, who, until) == ("", ""), (people, who)


# --- end to end: a real KernelBox, started as the supervisor starts it ----------------------------

# What a person's backend runs first (serve/zygote.py:_forked calls person_kernelbox), with the pair its
# front sends it (private_remote.person_kbox: the URL and the person's own credential, for the client id
# given as the second argument), then the two KernelBox calls a person's serve makes outside an
# operation: server_status, and the status page's GPU queue (StatusMixin._gpu_queue_refresh, as
# test_personal_kbox_boundary.py reads it). The owner's root serve runs the same calls without
# person_kernelbox. Every URL the process sends a KernelBox call to is recorded at rsi_core.mcp.dispatch,
# and a refused call is reported rather than raised.
PROBE = r"""
import json, os, sys, threading, time
from types import SimpleNamespace
from lineinfo_split import kbox_client
from lineinfo_split.serve import private_remote, zygote
from lineinfo_split.serve.status import StatusMixin
from rsi_core import mcp
urls, dispatch = [], mcp.dispatch
mcp.dispatch = lambda url, *a, **kw: urls.append(url) or dispatch(url, *a, **kw)
if sys.argv[1] == "person":
    zygote.person_kernelbox(private_remote.person_kbox(zygote.people_kbox(), sys.argv[2],
                                                       int(time.time()) + private_remote.CREDENTIAL_LIFE_S))
out = {"url": os.environ.get("KBOX_MCP_URL"), "client": os.environ.get("KBOX_MCP_CLIENT_ID"),
       "own_credential": (os.environ.get("KBOX_MCP_TOKEN") or "").startswith("kp-")}
try:
    with mcp.using(mcp.UNNAMED):
        st = mcp.call("server_status", {}, timeout_s=30.0)
        out["storeless"], out["ephemeral"] = st.get("storeless"), st.get("ephemeral")
        out["your_client"] = st.get("your_client")
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
status = SimpleNamespace(_gpu_queue_lock=threading.Lock(), _gpu_queue_cache={})
StatusMixin._gpu_queue_refresh(status)
out.update(queue=status._gpu_queue_cache[""]["payload"], urls=sorted(set(urls)))
print(json.dumps(out))
"""


def _release(tmp_path) -> Path:
    """A release root whose repo is this checkout and whose venv's python is this one."""
    root = tmp_path / "current"
    (root / "venv/bin").mkdir(parents=True)
    (root / "repo").symlink_to(REPO)
    py = root / "venv/bin/python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    py.chmod(0o755)
    return root


def _wait(check, what, child, limit_s=90.0):
    end = time.monotonic() + limit_s
    while not check():
        assert child.alive(), f"{what} exited; its log:\n{child.log.read_text()[-3000:]}"
        assert time.monotonic() < end, f"{what} did not answer in {limit_s:.0f} s; its log:\n{child.log.read_text()[-3000:]}"
        time.sleep(0.2)


def _mcp(port, token, method, params, client=None):
    """(HTTP status, JSON-RPC reply or None) of one MCP request, as a client of its own when given."""
    code, raw = kernelgod.http(f"http://127.0.0.1:{port}/mcp", {
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream", **({"X-Kbox-Client": client} if client else {})},
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode())
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, None


REACH = r"""
import json, sys
from lineinfo_split.serve import personal_backend, zygote
if sys.argv[1] == "person":
    zygote.person_kernelbox()
print(json.dumps(personal_backend.kernelbox_reach()))
"""


@pytest.mark.linux
def test_a_persons_serve_may_connect_to_the_installs_kernelbox_port(tmp_path, kghome, monkeypatch):
    """The TCP ports a person's serve may connect to (personal_backend.kernelbox_reach, which its
    Landlock rule and rsi_core.mcp.limit_ports allow) hold the install's KernelBox port, 8801 by
    default, when the serve starts from the supervisor's own environment and zygote.person_kernelbox
    has run, as serve/zygote.py:_forked runs it before the backend's bootstrap. The front reaches the
    same one port."""
    monkeypatch.setattr(kernelgod, "own_unit", lambda: None)
    sup = kernelgod.Supervisor(_release(tmp_path), kghome / "data/kscope", kghome / "logs",
                               dict(PORTS, kbox=installer.KBOX_PORT), dict(SHARED, personal_kbox_port=8802))
    env = {k: v for k, v in children(sup)["serve"].env.items() if "proxy" not in k.lower()}
    env["KBOX_MCP_CONFIG_DIR"] = str(tmp_path / "kbox-config")      # no box's own config

    def reach(who):
        done = subprocess.run([sys.executable, "-c", REACH, who], env=env, cwd=REPO / "studio/kernelscope",
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout.strip().splitlines()[-1])
    assert installer.KBOX_PORT == 8801
    assert reach("person") == [8801]
    assert reach("front") == [8801]


@pytest.mark.linux
def test_two_persons_and_the_owner_reach_one_real_storeless_kernelbox(tmp_path, kghome, monkeypatch):
    """The supervisor's own command for its KernelBox, with the GPU hidden from it so it binds none
    here, then two persons and the owner as their serves call KernelBox: one URL for all three,
    storeless, each person the client their own credential names, whatever id their serve sends, and
    the persons' token itself, which the supervisor's tokens file marks, answered only about the server."""
    monkeypatch.setattr(kernelgod, "own_unit", lambda: None)        # no scope from the test's own unit
    for name in ("KBOX_MCP_OFFLINE", "KBOX_MCP_URL", "KBOX_MCP_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    ports = dict(PORTS, kbox=installer.free_port())
    sup = kernelgod.Supervisor(_release(tmp_path), kghome / "data/kscope", kghome / "logs", ports, SHARED)
    kids = children(sup)
    kb = kids["kbox"]
    # this box's GPU stays the live services': no device, no warm workers, no prewarm kernel
    kb.env.update(CUDA_VISIBLE_DEVICES="", KBOX_LOCAL_WORKER_RESERVE="0", KBOX_LOCAL_PREWARM="0")
    url = f"http://127.0.0.1:{ports['kbox']}/mcp"
    person_token = person(tmp_path)["token"]
    try:
        t0 = time.monotonic()
        sup.start_child(kb)
        _wait(lambda: kernelgod.kbox_ready(ports["kbox"], kernelgod.kbox_token()), "KernelBox", kb)
        _wait(lambda: kernelgod.persons_kbox_up(ports["kbox"]), "KernelBox for the persons' token", kb)
        print(f"the storeless KernelBox answered the persons' token {time.monotonic() - t0:.2f} s after a cold start")
        assert kernelgod.kbox_status(ports["kbox"], kernelgod.kbox_token("kscope-admin")).get("storeless") is True
        serve_env = dict(kids["serve"].env, KBOX_MCP_DISCOVER="0", KBOX_MCP_BOUNDARIES="none",
                         KBOX_MCP_CONFIG_DIR=str(tmp_path / "kbox-config"))

        def probe(who, client=""):
            done = subprocess.run([sys.executable, "-c", PROBE, who, client], env=serve_env,
                                  cwd=REPO / "studio/kernelscope", capture_output=True, text=True, timeout=120)
            assert done.returncode == 0, done.stderr[-3000:]
            return json.loads(done.stdout.strip().splitlines()[-1])
        ann, bob = "k-" + "a" * 32, "k-" + "b" * 32
        for who in (ann, bob):
            seen = probe("person", who)
            assert seen["url"] == url and seen["urls"] == [url], seen
            assert seen["storeless"] is True and "error" not in seen, seen
            assert "error" not in seen["queue"] and "entries" in seen["queue"], seen
            # KernelBox ran each as the person their own credential names, not as the id their serve sent
            assert seen["own_credential"] and seen["client"].startswith("person-") and seen["your_client"] == who, seen
        owner = probe("owner")
        assert owner["url"] == url and owner["urls"] == [url] and owner["storeless"] is True, owner
        assert "error" not in owner["queue"], owner
        # a person-tier call needs a sub-client of its own; the owner's token does not
        status = {"name": "server_status", "arguments": {}}
        assert _mcp(ports["kbox"], person_token, "tools/call", status)[0] == 403
        assert _mcp(ports["kbox"], person_token, "tools/call", status, "person-x")[0] == 200
        assert _mcp(ports["kbox"], kernelgod.kbox_token("kscope-admin"), "tools/call", status)[0] == 200
        # and the persons' token itself, which no person's serve holds, may ask only about the server
        code, reply = _mcp(ports["kbox"], person_token, "tools/call", {"name": "gpu_queue", "arguments": {}},
                           "person-x")
        assert code == 200 and reply["result"]["isError"], reply
        assert "person_tier:" in reply["result"]["content"][0]["text"], reply
    finally:
        sup.children = [kb]
        sup.stop()
