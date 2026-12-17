"""The self-host supervisor's person registry: a shared
studio's door keeps people.json in KG_HOME/door (mode 700), a malformed one refuses the start with
its reason, an agent token whose owner names a person is left out of every start with a warning that names it, and
`cudaexplorer open` and `cudaexplorer people` reach the door's people calls, `open` for a new person only."""
import json
import os
import signal
import stat
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent

import door_people                                    # noqa: E402
import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402
from module_clock import Clock                        # noqa: E402

PORTS = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
SHARED = {"cpu_only": True, "page_only": True}


@pytest.fixture
def kghome(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    monkeypatch.setattr(kernelgod, "serve_answers", lambda cfg: True)        # no serve runs here (people --load asks it)
    return tmp_path / "kg"


def supervisor(tmp_path, kghome, cfg):
    return kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", PORTS, cfg)


def set_agent_owner(tmp_path, owner):
    f = tmp_path / ".config/cudaexplorer/studio.json"
    s = json.loads(f.read_text())
    s["agents"]["agent"]["owner"] = owner
    installer.write_private(f, json.dumps(s))


def test_a_shared_studio_keeps_its_people_in_a_private_door_dir_and_hands_them_to_the_door(
        tmp_path, kghome, monkeypatch, door_globals_put_back):
    import frontdoor
    sup = supervisor(tmp_path, kghome, SHARED)
    door = kghome / "door"
    assert sup.people is not None and stat.S_IMODE(door.stat().st_mode) == 0o700
    ann = sup.people.add("Ann")
    seen = {}
    monkeypatch.setattr(frontdoor, "make_server", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(frontdoor, "serve_in_thread", lambda srv: None)
    again = supervisor(tmp_path, kghome, SHARED)                     # a restart reads it back
    again.start_door()
    assert frontdoor.AUDIT_FILE == kghome / "logs/door.log"         # the door's record is a log it rotates
    assert seen["guest_codes"] is True and seen["people"].get(ann.id) == ann
    assert seen["sheds_load"] is True                  # a self-host door refuses new work while the box is busy
    assert supervisor(tmp_path, kghome, {"cpu_only": True}).people.get(ann.id) == ann
    assert "door" in installer.STORE_PARTS                     # kept by an uninstall, gone with --purge


def test_a_malformed_registry_refuses_the_start_with_its_reason(tmp_path, kghome, capsys):
    door = kghome / "door"
    door.mkdir(parents=True)
    (door / door_people.PEOPLE_FILE).write_text('{"schema": "kernelgod-people@1", "people": [{}]}')
    with pytest.raises(SystemExit) as e:
        supervisor(tmp_path, kghome, SHARED)
    assert e.value.code == kernelgod.EX_CONFIG
    err = capsys.readouterr().err
    assert "people_malformed" in err and "entry 0" in err and "nothing was started" in err
    assert (door / door_people.PEOPLE_FILE).read_text().endswith("[{}]}")   # left as it was


def test_an_agent_owned_by_a_person_is_left_out_naming_it(tmp_path, kghome, capsys):
    """No agent token may be a person's, because whoever holds it, the owner included, would work in that person's
    workspace: the supervisor gives none to the serve, whether or not the person is listed and whether or not the
    studio is shared, and names it in a warning, but still starts, since an install may keep one from before. The control: the same agent owned by the owner is given to the serve."""
    pid = supervisor(tmp_path, kghome, SHARED).people.add("Ann").id
    for owner in (f"guest-{pid}", "guest-p" + "z" * 12, "guest-nonsense"):
        set_agent_owner(tmp_path, owner)
        for cfg in (SHARED, {"cpu_only": True}):
            sup = supervisor(tmp_path, kghome, cfg)
            serve = next(c for c in sup.children if c.name == "serve")
            assert "agent" not in json.loads(serve.env["KSCOPE_ACTOR_TOKENS_JSON"])["agents"]
            assert "agent" not in sup.secrets["agents"]
            out = capsys.readouterr().out
            assert f"WARNING: agent 'agent' (owned by '{owner}')" in out and "is left out" in out, out
            assert "no agent token may be a person's" in out
    set_agent_owner(tmp_path, "owner")
    sup = supervisor(tmp_path, kghome, SHARED)
    serve = next(c for c in sup.children if c.name == "serve")
    assert json.loads(serve.env["KSCOPE_ACTOR_TOKENS_JSON"])["agents"]["agent"]["owner"] == "owner"
    assert sup.people.get(pid) is not None


def test_removing_a_workspace_calls_the_serves_admin_op(tmp_path, kghome, monkeypatch):
    sup = supervisor(tmp_path, kghome, SHARED)
    pid = sup.people.add().id
    calls = []
    def call(op, body):
        calls.append((op, body))
        return 200, {"ok": True, "removed": pid}
    monkeypatch.setattr(sup, "_console_call", call)
    assert sup.hooks().remove_person_workspace(pid)["removed"] == pid
    assert calls == [("workspaces", {"remove": pid})]


def test_an_erase_uses_the_serves_erase_and_lists_its_homes(tmp_path, kghome, monkeypatch):
    sup = supervisor(tmp_path, kghome, SHARED)
    pid = sup.people.add().id
    calls = []
    def call(op, body):
        calls.append((op, body))
        return 200, ({"ok": True, "workspaces": [{"person": pid}]} if body == {} else {"ok": True, "removed": pid})
    monkeypatch.setattr(sup, "_console_call", call)
    assert sup.hooks().remove_person_workspace(pid, erase=True)["removed"] == pid
    assert sup.hooks().person_homes() == [pid]
    assert calls == [("workspaces", {"erase": pid}), ("workspaces", {})]
    monkeypatch.setattr(sup, "_console_call", lambda op, body: (0, {"code": "serve_not_ready"}))
    assert sup.hooks().person_homes() is None                 # a serve that cannot say: the door asks again
    assert sup.hooks().erases_people is True
    assert supervisor(tmp_path, kghome, {"cpu_only": True, "retention": "shared"}).hooks().erases_people is False


def test_a_deleted_persons_agent_tokens_are_revoked_everywhere_and_the_next_start_takes_the_file(tmp_path, kghome):
    """No start takes an agent token that is a person's, but one written into studio.json by hand while the studio
    runs is still revoked when its person is deleted."""
    pid = supervisor(tmp_path, kghome, SHARED).people.add("Ann").id
    sup = supervisor(tmp_path, kghome, SHARED)
    set_agent_owner(tmp_path, f"guest-{pid}")                 # by hand, after the start
    assert sup.hooks().revoke_agents("p" + "q" * 12) == [] and not sup.reload_asked.is_set()
    assert sup.hooks().revoke_agents(pid) == ["agent"]
    assert "agent" not in kernelgod.read_secrets()["agents"]
    assert not sup.reload_asked.is_set()                      # no reload stops everyone else's work
    serve = next(c for c in sup.children if c.name == "serve")     # a restart of the serve starts without it
    assert "agent" not in json.loads(serve.env["KSCOPE_ACTOR_TOKENS_JSON"])["agents"]
    sup.people.remove(pid)
    assert supervisor(tmp_path, kghome, SHARED).people.get(pid) is None     # no agent owned by nobody
    with sup.config_lock:                                     # a reload's configure() holds it until it is done
        pass


def test_a_shared_serve_never_claims_a_personal_workspace_was_removed(tmp_path, kghome, monkeypatch):
    sup = supervisor(tmp_path, kghome, SHARED)
    pid = sup.people.add().id
    monkeypatch.setattr(sup, "_console_call", lambda *args: (409, {
        "ok": False, "code": "retention_not_personal", "error": "personal retention is required"}))
    with pytest.raises(door_people.PeopleRefusal) as error:
        sup.remove_person_workspace(pid)
    assert error.value.code == "retention_not_personal"


def test_a_policy_change_and_rollback_cannot_strand_personal_workspaces(kghome):
    people = kghome / "data/kscope/people"
    home = people / "pabcdefghijkm"
    home.mkdir(parents=True)
    source = home / "source.cu"
    source.write_text("personal source")
    with pytest.raises(installer.Refused, match="personal_workspaces_present"):
        installer.check_personal_retention(kghome, "shared")
    installer.check_personal_retention(kghome, "personal")
    with pytest.raises(installer.Refused, match="personal_workspaces_present"):
        kernelgod.finish_rollback({"install_json": {}, "restore": False})
    assert source.read_text() == "personal source"
    source.unlink()
    home.rmdir()
    (people / ".trash").mkdir()
    installer.check_personal_retention(kghome, "shared")


def test_open_names_a_person_and_people_lists_them_through_the_door(tmp_path, kghome, monkeypatch, capsys):
    sent = []
    pid = "p" + "a" * 12

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append((path, json.loads(body) if body else None))
        if path == "/_kg/api/people":
            return 200, json.dumps({"people": [{"id": pid, "label": "Ann", "created": 0}]}).encode()
        return 200, json.dumps({"code": "c", "expires_s": 600,
                                "person": {"id": pid, "label": "Ann", "created": 0},
                                "new_person": True}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["open", "--label", "Ann"]) == 0
    assert kernelgod.main(["open", "--ttl", "60"]) == 0
    assert [b for path, b in sent if path != "/_kg/api/people"] == [{"ttl_s": 600, "label": "Ann"}, {"ttl_s": 60}]
    assert f"for a new person {pid} (Ann)" in capsys.readouterr().err
    assert kernelgod.main(["people"]) == 0
    assert capsys.readouterr().out.strip() == f"{pid}  1970-01-01T00:00:00Z  Ann"
    # no link signs in a person who exists, so neither command takes --person
    for cmd in (["open", "--person", pid], ["invite", "--person", pid]):
        with pytest.raises(SystemExit):
            kernelgod.main(cmd)


def test_starting_kernels_asks_the_serve_for_the_ones_the_shared_workspace_lacks(kghome, monkeypatch, capsys):
    # the owner's install of a new starting kernel (demo_saxpy_fma): the serve builds it and
    # keeps every kernel the workspace holds; a kernel that did not build is an exit 1 in the serve's words
    sent, reply = [], {"ok": True, "installed": [{"kernel": "demo_saxpy_fma"}], "kept": [], "failed": {}}

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append((path, json.loads(body), timeout))
        return 200, json.dumps(reply).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["starting-kernels", "--only", "demo_saxpy_fma"]) == 0
    # through the door's console, which a page-only studio's serve answers
    assert sent == [("/_kg/api/starting-kernels", {"only": ["demo_saxpy_fma"]}, 3700)]
    assert capsys.readouterr().out.split() == ["installed", "demo_saxpy_fma"]
    reply = {"ok": True, "installed": [], "kept": ["demo_saxpy_fma"], "failed": {"demo_raw_sass": "no nvcc"}}
    assert kernelgod.main(["starting-kernels"]) == 1
    assert sent[-1][1] == {}
    out = capsys.readouterr().out
    assert "kept          demo_saxpy_fma" in out and "failed        demo_raw_sass  (no nvcc)" in out
    reply = {"ok": False, "code": "bad_request", "error": "'only' is a list of starting kernel names"}
    assert kernelgod.main(["starting-kernels", "--only", "mine"]) == 1
    assert "'only' is a list" in capsys.readouterr().err
    # a slow build is not a studio that does not answer

    def slow(*a, **k):
        raise TimeoutError("timed out")
    monkeypatch.setattr(kernelgod, "owner_get", slow)
    assert kernelgod.main(["starting-kernels"]) == 1
    assert "still building" in capsys.readouterr().err


def test_the_consoles_starting_kernels_install_is_the_serves_offer_signed_as_the_console(tmp_path, kghome,
                                                                                         monkeypatch):
    sup = supervisor(tmp_path, kghome, SHARED)
    calls = []

    def call(op, body, timeout=120, late=None):
        calls.append((op, body, timeout))
        assert "install may still finish" in late          # never the delete's words
        return 200, {"ok": True, "installed": [{"kernel": "demo_saxpy_fma"}]}
    monkeypatch.setattr(sup, "_console_call", call)
    assert sup.hooks().starting_kernels({"only": ["demo_saxpy_fma"]})["ok"] is True
    assert calls == [("tutorial_offer", {"starting": True, "only": ["demo_saxpy_fma"]}, 3600)]
    with pytest.raises(ValueError, match="only and arch"):
        sup.starting_kernels({"again": True})


def test_a_console_call_that_timed_out_says_what_may_have_happened(tmp_path, kghome, monkeypatch):
    """A delete that timed out points at its dry run, any other op asks again, and a caller's own words win."""
    sup = supervisor(tmp_path, kghome, SHARED)
    sup.serve_up.set()
    monkeypatch.setattr(kernelgod, "port_is_ours", lambda port: True)

    def slow(*a, **kw):
        raise TimeoutError("timed out")
    monkeypatch.setattr(kernelgod, "http", slow)
    _, out = sup._console_call("artifact_delete", {"name": "k", "dry_run": False}, timeout=5)
    assert out == {"code": "no_answer", "error": "the serve did not answer in 5 s, so the delete may still "
                                                 "finish; run the dry run again to see"}, out
    _, out = sup._console_call("workspaces", {"prepare": "p"}, timeout=5)
    assert out["error"].endswith("so the workspaces may still finish; ask again to see what it did"), out
    _, out = sup._console_call("artifact_delete", {}, timeout=5, late="mine")
    assert out["error"].endswith("so mine"), out
    monkeypatch.setattr(sup, "_console_call", lambda *a, **k: (0, {"code": "serve_not_ready", "error": "down"}))
    assert sup.starting_kernels({}) == {"ok": False, "code": "serve_not_ready", "error": "down"}


def test_the_owner_sets_what_all_persons_together_may_use_and_the_serve_gets_it(tmp_path, kghome, monkeypatch,
                                                                              capsys):
    monkeypatch.delenv("KSCOPE_PEOPLE_MEM_MAX", raising=False)
    cfg_file = tmp_path / ".config/cudaexplorer/install.json"
    cfg_file.write_text(json.dumps({"cpu_only": True, "port": 1}))
    assert kernelgod.main(["people", "--memory-max", "24g"]) == 0
    assert json.loads(cfg_file.read_text()) == {"cpu_only": True, "port": 1, "people_memory_max": "24G"}
    assert "24G" in capsys.readouterr().out
    serve = next(c for c in supervisor(tmp_path, kghome, kernelgod.settings()).children if c.name == "serve")
    assert serve.env["KSCOPE_PEOPLE_MEM_MAX"] == "24G"
    assert kernelgod.main(["people", "--memory-max", "lots"]) == 1
    assert kernelgod.main(["people", "--memory-max", "1K"]) == 1             # would turn every cap off
    assert json.loads(cfg_file.read_text())["people_memory_max"] == "24G"
    # a supervisor started before the setting reads it afresh for its serve (a reload)
    serve = next(c for c in supervisor(tmp_path, kghome, {"cpu_only": True}).children if c.name == "serve")
    assert serve.env["KSCOPE_PEOPLE_MEM_MAX"] == "24G"
    assert kernelgod.main(["people", "--memory-max", "0"]) == 0          # back to the default
    assert "people_memory_max" not in json.loads(cfg_file.read_text())
    # a supervisor started while the cap was set drops it on a reload
    serve = next(c for c in supervisor(tmp_path, kghome, {"cpu_only": True, "people_memory_max": "24G"}).children
                 if c.name == "serve")
    assert "KSCOPE_PEOPLE_MEM_MAX" not in serve.env
    serve = next(c for c in supervisor(tmp_path, kghome, kernelgod.settings()).children if c.name == "serve")
    assert "KSCOPE_PEOPLE_MEM_MAX" not in serve.env


def test_a_people_cap_under_5g_says_it_turns_visitors_builds_off(tmp_path, kghome, capsys):
    """a people's cap under 5 GiB leaves visitors' builds off (person_cgroups.guests_refusal), so the command
    says so on a studio whose preview builds, and only there; the cap is kept either way."""
    cfg_file = tmp_path / ".config/cudaexplorer/install.json"
    builds = {"preview": "public", "preview_builds": True, "retention": "personal"}
    cfg_file.write_text(json.dumps(builds))
    assert kernelgod.main(["people", "--memory-max", "4G"]) == 0
    err = capsys.readouterr().err
    assert "under 5G the preview's visitors cannot build: their 2.5G" in err and "at least 5G" in err, err
    assert json.loads(cfg_file.read_text())["people_memory_max"] == "4G"
    for size in ("5G", "0"):
        assert kernelgod.main(["people", "--memory-max", size]) == 0
        assert capsys.readouterr().err == "", size
    cfg_file.write_text(json.dumps(dict(builds, preview_builds=False)))
    assert kernelgod.main(["people", "--memory-max", "4G"]) == 0
    assert capsys.readouterr().err == ""


def test_the_5g_is_the_serves_own_rule():
    """The command's number is what the serve refuses under: twice the guests' cap (person_cgroups.guests_refusal).
    A plain import, as test_persist.py's, so the check fails rather than skips should the module move."""
    from lineinfo_split.serve import person_cgroups
    assert kernelgod.GUEST_BUILDS_PEOPLE_MIN == 2 * person_cgroups.GUEST_MEM_MAX
    assert person_cgroups.guests_refusal(True, kernelgod.GUEST_BUILDS_PEOPLE_MIN) is None
    assert person_cgroups.guests_refusal(True, kernelgod.GUEST_BUILDS_PEOPLE_MIN - 4096) is not None


# --- person isolation: install.json's require_person_isolation and KSCOPE_REQUIRE_PERSON_ISOLATION ----------

PERSONAL = {"cpu_only": True, "retention": "personal"}
ISOLATION = "KSCOPE_REQUIRE_PERSON_ISOLATION"


def write_install_json(tmp_path, cfg):
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps(cfg))


def set_isolation_env(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ISOLATION, raising=False)
    else:
        monkeypatch.setenv(ISOLATION, value)


def serve_env(sup) -> dict:
    """The serve's environment as a start or a reload makes it (configure reads install.json afresh)."""
    sup.configure()
    return dict(next(c for c in sup.children if c.name == "serve").env)


def test_install_json_or_the_environment_decides_person_isolation_and_fails_closed(tmp_path, kghome, monkeypatch):
    """What the serve gets for KSCOPE_REQUIRE_PERSON_ISOLATION, read afresh at every start and reload. install.json's
    require_person_isolation, true, gives it "1" whatever the environment says, except that a value other than "0" or
    "1" goes on as it is, so the front refuses to start on it as it does without the key. Without the key, or with a
    key that is not true, the environment's value goes on as it is, as before the key, and none passes none."""
    set_isolation_env(monkeypatch, None)
    sup = supervisor(tmp_path, kghome, PERSONAL)
    for key, env, sent in ((True, None, "1"), (True, "0", "1"), (True, "1", "1"), (True, "maybe", "maybe"),
                           (None, None, None), (None, "0", "0"), (None, "1", "1"), (None, "maybe", "maybe"),
                           ("yes", None, None), (False, "1", "1"), (None, " 1 ", "1"), (None, " ", None)):
        write_install_json(tmp_path, dict(PERSONAL, **({} if key is None else {"require_person_isolation": key})))
        set_isolation_env(monkeypatch, env)
        env_now = serve_env(sup)
        if sent is None:
            assert ISOLATION not in env_now, (key, env)
        else:
            assert env_now[ISOLATION] == sent, (key, env)


def test_an_install_with_neither_the_key_nor_the_environment_value_behaves_exactly_as_today(tmp_path, kghome,
                                                                                             monkeypatch):
    """An install whose install.json has no require_person_isolation and whose
    environment has no KSCOPE_REQUIRE_PERSON_ISOLATION gives its serve no such name at all, as before the key, so the
    front's own default, "0", holds. The switch changes that one name and nothing else in the serve's environment, and
    taking the key away again gives back exactly the environment from before it."""
    set_isolation_env(monkeypatch, None)
    # Each configure stamps KSCOPE_DEPLOYED_AT with the clock's time in whole seconds, so two configures can differ in
    # that stamp alone. On the merge queue they once differed by 30 s, because child_scope's probe waited out its
    # timeout inside each configure; conftest's not_under_a_service now prevents that wait. One frozen clock leaves
    # only what the switch changes.
    now = 1_765_000_000.0
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    write_install_json(tmp_path, PERSONAL)
    sup = supervisor(tmp_path, kghome, PERSONAL)
    before = serve_env(sup)
    assert ISOLATION not in before and before["KSCOPE_DEPLOYED_AT"] == kernelgod.utc(now)
    write_install_json(tmp_path, dict(PERSONAL, require_person_isolation=True))
    required = serve_env(sup)
    assert required.pop(ISOLATION) == "1" and required == before
    write_install_json(tmp_path, PERSONAL)
    assert serve_env(sup) == before


def test_people_isolation_required_writes_the_key_and_off_writes_it_false(tmp_path, kghome, capsys):
    """`cudaexplorer people --isolation required` sets install.json's require_person_isolation to true and `--isolation
    off` sets it to false, so a rerun of the installer keeps the choice rather than a fresh install's default, each
    keeping every other key, from the studio's next start, as --memory-max does. It is one of the command's actions,
    so it goes with no other, and it needs an install.json."""
    cfg_file = tmp_path / ".config/cudaexplorer/install.json"
    others = {"cpu_only": True, "port": 1, "people_memory_max": "24G", "retention": "personal"}
    cfg_file.write_text(json.dumps(others))
    for _ in range(2):                                  # a second time changes nothing
        assert kernelgod.main(["people", "--isolation", "required"]) == 0
        assert json.loads(cfg_file.read_text()) == dict(others, require_person_isolation=True)
        assert "from the studio's next start" in capsys.readouterr().out
    off = dict(others, require_person_isolation=False)
    for _ in range(2):
        assert kernelgod.main(["people", "--isolation", "off"]) == 0
        assert json.loads(cfg_file.read_text()) == off
        assert "KSCOPE_REQUIRE_PERSON_ISOLATION=1 in the studio's environment still does" in capsys.readouterr().out
    for argv in (["people", "--isolation", "maybe"], ["people", "--isolation", "required", "--memory-max", "24G"]):
        with pytest.raises(SystemExit):
            kernelgod.main(argv)
    assert json.loads(cfg_file.read_text()) == off
    # an install holds the update's lock from its read of install.json to its write, so both settings wait for it
    # rather than have it write its older content back over theirs
    lock = kernelgod.update_lock()
    try:
        capsys.readouterr()
        for argv in (["people", "--isolation", "required"], ["people", "--memory-max", "8G"]):
            assert kernelgod.main(argv) == 1
            assert "holds" in capsys.readouterr().err and json.loads(cfg_file.read_text()) == off, argv
    finally:
        os.close(lock)
    cfg_file.unlink()
    capsys.readouterr()
    assert kernelgod.main(["people", "--isolation", "required"]) == 1
    assert "no install.json" in capsys.readouterr().err and not cfg_file.exists()


def test_a_missing_or_broken_install_json_keeps_the_last_person_isolation_read(tmp_path, kghome, monkeypatch, capsys):
    """A reload whose install.json is missing, holds an empty object or cannot be read as one keeps what the last read
    found, so it never drops a person isolation an earlier reload required, and it ends no supervisor: before, such a
    file fell back to the start's settings or raised out of the reload. The people's memory cap, which
    install.json gives only when the environment gives none, stays as the last read set it too."""
    set_isolation_env(monkeypatch, None)
    monkeypatch.delenv("KSCOPE_PEOPLE_MEM_MAX", raising=False)
    write_install_json(tmp_path, PERSONAL)
    sup = supervisor(tmp_path, kghome, PERSONAL)
    assert ISOLATION not in serve_env(sup)
    write_install_json(tmp_path, dict(PERSONAL, require_person_isolation=True, people_memory_max="24G"))
    assert serve_env(sup)[ISOLATION] == "1"                  # a reload took the key
    cfg_file = tmp_path / ".config/cudaexplorer/install.json"
    for content in (None, "{}", "{", "[1]", "null"):
        if content is None:
            cfg_file.unlink()
        else:
            cfg_file.write_text(content)
        capsys.readouterr()
        env = serve_env(sup)
        assert env[ISOLATION] == "1" and sup.person_isolation == "required", content
        assert env["KSCOPE_PEOPLE_MEM_MAX"] == "24G", content
        warned = "WARNING: install.json cannot be read (" in capsys.readouterr().out
        assert warned == (content not in (None, "{}")), content
    write_install_json(tmp_path, dict(PERSONAL, require_person_isolation="true"))
    capsys.readouterr()
    assert ISOLATION not in serve_env(sup) and sup.person_isolation == "off"
    assert "require_person_isolation is 'true', which is not true" in capsys.readouterr().out


def test_the_supervisor_says_its_person_isolation_at_every_start_and_reload(tmp_path, kghome, monkeypatch, capsys):
    """One line in the supervisor's log at each start and reload of a studio with a workspace per person, naming what
    requires isolation, or that it is off, or the environment value the serve refuses to start on; and none on a studio
    that keeps one shared workspace, where no personal front reads the switch."""
    set_isolation_env(monkeypatch, None)
    write_install_json(tmp_path, PERSONAL)
    sup = supervisor(tmp_path, kghome, PERSONAL)
    for key, env, line in (
            (True, None, "person isolation: required (install.json)"),
            (True, "0", "person isolation: required (install.json)"),
            (True, "1", "person isolation: required (install.json and the environment)"),
            (None, "1", "person isolation: required (the environment)"),
            (None, None, "person isolation: off"), (None, "0", "person isolation: off"),
            (True, "maybe", "person isolation: KSCOPE_REQUIRE_PERSON_ISOLATION='maybe' is neither 0 nor 1, so the "
                            "serve refuses to start on it"),
            (None, "maybe", "person isolation: KSCOPE_REQUIRE_PERSON_ISOLATION='maybe' is neither 0 nor 1, so the "
                            "serve refuses to start on it")):
        write_install_json(tmp_path, dict(PERSONAL, **({} if key is None else {"require_person_isolation": key})))
        set_isolation_env(monkeypatch, env)
        capsys.readouterr()
        serve_env(sup)
        said = [s for s in capsys.readouterr().out.splitlines() if "person isolation" in s]
        assert said == [f"cudaexplorer: {line}"], (key, env, said)
    shared = dict(PERSONAL, retention="shared")
    write_install_json(tmp_path, dict(shared, require_person_isolation=True))
    set_isolation_env(monkeypatch, "1")
    capsys.readouterr()
    sup = supervisor(tmp_path, kghome, shared)
    assert "person isolation" not in capsys.readouterr().out and sup.person_isolation is None


def test_the_record_and_kernelgod_status_name_the_person_isolation_in_force(tmp_path, kghome, monkeypatch, capsys):
    """The supervisor's record (run/supervisor.json, which `cudaexplorer status` reads) holds what its last start or reload
    decided, "required" or "off", on a studio with a workspace per person, and `cudaexplorer status` prints it. A value
    the serve refuses to start on, and a studio with one shared workspace, put none there. A KBOX_WORKER_CONFINE word
    that a studio whose people run kernels leaves out is named there with its WARNING, and so is the operator's
    KBOX_WORKER_PAGEABLE_ACCESS=allow, in effect or left out of a page-only studio (host_memory)."""
    seen, real = [], kernelgod.Supervisor

    def started(cfg):
        """`cudaexplorer run` with this supervisor, whose run() reads the record cmd_run wrote before it."""
        sup = real(tmp_path / "current", kghome / "data/kscope", kghome / "logs", PORTS, cfg)
        sup.run = lambda: seen.append(json.loads(kernelgod.run_record().read_text()))
        sup.stop = lambda final=False: None
        monkeypatch.setattr(kernelgod, "Supervisor", lambda *a, **kw: sup)
        assert kernelgod.cmd_run(SimpleNamespace()) == 0
        return seen[-1]
    for name, value in (("interrupted_rollback", lambda: None), ("ports_for", lambda cfg: PORTS),
                        ("check_ports", lambda ports, cfg: None), ("sweep_old_persons_shm", lambda cfg: None),
                        ("become_subreaper", lambda: None), ("fetch_libraries", lambda root, limit: None),
                        ("release_stamps", lambda root: {}), ("not_ready", lambda *a: [])):
        monkeypatch.setattr(kernelgod, name, value)
    monkeypatch.setattr(kernelgod.hotupdate, "identity", lambda root: {"problems": []})
    monkeypatch.setattr(signal, "signal", lambda sig, handler: None)      # the test process keeps its own handlers
    for cfg, env, recorded in ((dict(PERSONAL, require_person_isolation=True), None, "required"),
                               (PERSONAL, "1", "required"), (PERSONAL, None, "off"), (PERSONAL, "0", "off"),
                               (PERSONAL, "maybe", None), (dict(PERSONAL, retention="shared"), "1", None)):
        write_install_json(tmp_path, cfg)
        set_isolation_env(monkeypatch, env)
        record = started(cfg)
        assert record.get("person_isolation") == recorded, (cfg, env, record)
        monkeypatch.setattr(kernelgod, "supervisor_record", lambda record=record: record)
        capsys.readouterr()
        assert kernelgod.cmd_status(None) == 0
        assert json.loads(capsys.readouterr().out).get("person_isolation") == recorded, (cfg, env)
    # a KBOX_WORKER_CONFINE word that a studio whose people run kernels leaves out is named there too, with its
    # WARNING: on a studio that starts a KernelBox
    gpu = dict(PERSONAL, cpu_only=False)
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=False)     # a studio's own KernelBox tokens
    installer.mint_personal_kbox_tokens(tmp_path / ".config/cudaexplorer")       # and the persons' one
    set_isolation_env(monkeypatch, None)
    left_out = "WARNING: KBOX_WORKER_CONFINE={} is not given to a KernelBox that runs people's kernels"
    for cfg, word, warning in ((gpu, "off", left_out.format("off")), (gpu, "on", left_out.format("on")),
                               (gpu, "yes", "WARNING: KBOX_WORKER_CONFINE=yes is not on, off or required"),
                               (gpu, None, None), (PERSONAL, "off", None)):
        write_install_json(tmp_path, cfg)
        if word:
            monkeypatch.setenv(kernelgod.WORKER_CONFINE_ENV, word)
        else:
            monkeypatch.delenv(kernelgod.WORKER_CONFINE_ENV, raising=False)
        record = started(cfg)
        monkeypatch.setattr(kernelgod, "supervisor_record", lambda record=record: record)
        capsys.readouterr()
        assert kernelgod.cmd_status(None) == 0
        said = json.loads(capsys.readouterr().out).get("worker_confine")
        assert (said is None) if warning is None else (said or "").startswith(warning), (cfg, word, said)
    # the operator's KBOX_WORKER_PAGEABLE_ACCESS=allow is named there too while it is in effect, or with its WARNING
    # where a page-only studio leaves it out: on a studio that starts a KernelBox
    monkeypatch.delenv(kernelgod.WORKER_CONFINE_ENV, raising=False)
    allow = "KernelBox: KBOX_WORKER_PAGEABLE_ACCESS=allow, so its worker starts even on a GPU"
    page_only = "WARNING: KBOX_WORKER_PAGEABLE_ACCESS=allow is not given to a page-only studio's KernelBox"
    for cfg, word, line in ((gpu, "allow", allow), (dict(SHARED, cpu_only=False), "allow", page_only),
                            (gpu, "1", None), (gpu, None, None), (PERSONAL, "allow", None)):
        write_install_json(tmp_path, cfg)
        if word:
            monkeypatch.setenv(kernelgod.HOST_MEMORY_ENV, word)
        else:
            monkeypatch.delenv(kernelgod.HOST_MEMORY_ENV, raising=False)
        record = started(cfg)
        assert (record.get("host_memory") or "").startswith(line) if line else "host_memory" not in record, (
            cfg, word, record)
        monkeypatch.setattr(kernelgod, "supervisor_record", lambda record=record: record)
        capsys.readouterr()
        assert kernelgod.cmd_status(None) == 0
        said = json.loads(capsys.readouterr().out).get("host_memory")
        assert (said is None) if line is None else (said or "").startswith(line), (cfg, word, said)


def test_kernelgod_status_names_the_fronts_namespace_view(kghome, monkeypatch, capsys):
    """`cudaexplorer status` on a running studio with a workspace per person says whether each person's serve gets its
    own view of the filesystem, "on" or the front's reason, from the one status request it makes of the front, which
    the release check reads too. A studio with one shared workspace, or none running, says nothing of it."""
    asked = []
    status = {"workspace": {"namespace_view": {"on": False, "why": "this box cannot give a serve its own view"}}}
    monkeypatch.setattr(kernelgod, "_serve_status", lambda url, headers=None: asked.append(url) or status)
    monkeypatch.setattr(kernelgod, "not_ready", lambda *a: [])
    for cfg, rec, said in ((PERSONAL, {"door_id": "d"}, "this box cannot give a serve its own view"),
                           (dict(PERSONAL, retention="shared"), {"door_id": "d"}, None),
                           (PERSONAL, None, None)):
        monkeypatch.setattr(kernelgod, "settings", lambda cfg=cfg: cfg)
        monkeypatch.setattr(kernelgod, "supervisor_record", lambda rec=rec: rec)
        capsys.readouterr()
        kernelgod.cmd_status(None)
        assert json.loads(capsys.readouterr().out).get("namespace_view") == said, (cfg, rec)
    status["workspace"]["namespace_view"] = {"on": True}
    monkeypatch.setattr(kernelgod, "settings", lambda: PERSONAL)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"door_id": "d"})
    kernelgod.cmd_status(None)
    assert json.loads(capsys.readouterr().out)["namespace_view"] == "on"
    assert len(asked) == 2


@pytest.mark.parametrize("record, switching", [
    ({"release": "old", "serving": ["new"]}, False),     # a hot update that only reloaded the supervisor
    ({"release": "old", "serving": ["old"]}, True),      # a switch whose serve has not restarted yet
    # one child restarted on the new release, the others still on the old
    ({"release": "old", "serving": ["new", "old"]}, True),
    ({"release": "old"}, True), ({"release": "new"}, False)],     # an older supervisor's record, read as before
    ids=["reloaded", "not restarted", "mixed children", "older record", "older record, same release"])
def test_kernelgod_status_names_a_switch_only_while_no_child_serves_the_release_current_names(kghome, monkeypatch, capsys,
                                                                                               record, switching):
    """A hot update that only reloads the supervisor leaves its record's
    release on the one its code started from, so status named supervisor_release after nearly every hot update, and the
    release loop took a good update for a switch not restarted yet. The releases its children serve tell instead."""
    for name in ("old", "new"):
        (kghome / "releases" / name).mkdir(parents=True)
    (kghome / "current").symlink_to("releases/new")
    monkeypatch.setattr(kernelgod.hotupdate, "identity", lambda root: {"release": root.name, "problems": []})
    for name, value in (("settings", lambda: PERSONAL), ("not_ready", lambda *a: []),
                        ("_serve_status", lambda url, headers=None: {}), ("release_pch_line", lambda *a: None),
                        ("supervisor_record", lambda: {"door_id": "d", **record})):
        monkeypatch.setattr(kernelgod, name, value)
    capsys.readouterr()
    assert kernelgod.cmd_status(None) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["release"] == "new" and ("supervisor_release" in said) is switching, said


def test_forget_and_remove_workspace_take_a_label_no_other_person_has(tmp_path, kghome, monkeypatch, capsys):
    ann, bo1, bo2 = ("p" + c * 12 for c in "abc")
    people = [{"id": ann, "label": "Ann", "created": 0}, {"id": bo1, "label": "Bo", "created": 0},
              {"id": bo2, "label": "Bo", "created": 0}, {"id": "p" + "d" * 12, "created": 0}]
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append((path, json.loads(body) if body else None))
        if path == "/_kg/api/people":
            return 200, json.dumps({"people": people}).encode()
        return 200, json.dumps({"ok": True}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    calls = lambda: [b for p, b in sent if p != "/_kg/api/people"]
    # a label, as given or in another case, and an id
    for given in ("Ann", "ann", ann):
        assert kernelgod.main(["people", "--remove-workspace", given, "--yes"]) == 0
    assert [b["person"] for b in calls()] == [ann, ann, ann]
    # two persons share Bo: refused in words that name both ids, and nothing is sent
    capsys.readouterr()
    sent.clear()
    assert kernelgod.main(["people", "--remove-workspace", "Bo", "--yes"]) == 1
    assert kernelgod.main(["people", "--forget", "bo", "--yes"]) == 1
    err = capsys.readouterr().err
    assert err.count("2 persons have the label") == 2 and bo1 in err and bo2 in err and calls() == []
    assert kernelgod.main(["people", "--forget", "Nobody", "--yes"]) == 1
    assert "no person has the id or label 'Nobody'" in capsys.readouterr().err and calls() == []
    # forget and remove-workspace send the id the label names
    assert kernelgod.main(["people", "--forget", "Ann", "--yes"]) == 0
    assert kernelgod.main(["people", "--remove-workspace", bo2, "--yes"]) == 0
    assert calls() == [{"person": ann, "confirm": "forget this person"},
                       {"person": bo2, "confirm": "remove this workspace"}]
    assert capsys.readouterr().out.split("\n")[:2] == [f"forgot {ann}", f"removed workspace of {bo2}"]


def test_a_person_lookup_that_could_pick_the_wrong_person_picks_nobody(tmp_path, kghome, monkeypatch, capsys):
    import http.client
    ann, bob, cy = ("p" + c * 12 for c in "abc")
    # one person has no label and one has an empty one; Cy's label is Ann's id
    people = [{"id": ann, "label": "Ann", "created": 0}, {"id": bob, "created": 0},
              {"id": cy, "label": ann, "created": 0}, {"id": "p" + "d" * 12, "label": "", "created": 0}]
    sent, broken = [], []

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append(path)
        if broken:
            raise broken[0]
        assert timeout <= 30          # a hung serve behind the door holds the lookup for 30 s at most
        return 200, json.dumps({"people": people}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    for cmd in (["people", "--yes", "--remove-workspace"], ["people", "--yes", "--forget"]):
        for given in ("", "  ", ann):
            sent.clear()
            assert kernelgod.main(cmd + [given]) == 1, (cmd, given)
            assert sent in ([], ["/_kg/api/people"]), sent        # nothing minted or removed
    err = capsys.readouterr().err
    assert "name a person by an id or a label" in err and f"also the label of {cy}" in err
    # a people list cut off part-way is a refusal in words, not a traceback
    broken.append(http.client.IncompleteRead(b"{"))
    sent.clear()
    assert kernelgod.main(["people", "--forget", "Ann", "--yes"]) == 1
    assert sent == ["/_kg/api/people"] and "did not list its people (IncompleteRead" in capsys.readouterr().err


def test_invite_lists_and_withdraws_through_the_door(tmp_path, kghome, monkeypatch, capsys):
    rows = [{"id": "a" * 12, "person": "p" + "a" * 12, "label": "Ann", "person_known": True, "minted": 0,
             "expires": 86400, "state": "open"},
            {"id": "b" * 12, "person": "p" + "b" * 12, "label": None, "person_known": False, "minted": 0,
             "expires": 86400, "state": "used"}]
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append((path, json.loads(body) if body else None))
        if path == "/_kg/api/invites":
            return 200, json.dumps({"invites": rows}).encode()
        req = json.loads(body)
        if req["id"] == "a" * 12:
            return 200, json.dumps({"ok": True, "id": req["id"], "state": "withdrawn"}).encode()
        return 409, json.dumps({"error": "this invite was already used"}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["invite", "--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("a" * 12 + "  open") and "(Ann)" in out[0] and "(forgotten)" in out[1]
    assert kernelgod.main(["invite", "--revoke", "a" * 12]) == 0
    assert capsys.readouterr().out.strip() == f"invite {'a' * 12}: withdrawn"
    assert kernelgod.main(["invite", "--revoke", "b" * 12]) == 1
    assert "already used" in capsys.readouterr().err
    assert kernelgod.main(["invite", "--list", "--base", "https://x/y/lineinfo"]) == 1
    with pytest.raises(SystemExit):
        kernelgod.main(["invite", "--list", "--label", "Ann"])               # one or the other
    assert [p for p, _ in sent] == ["/_kg/api/invites", "/_kg/api/invite-revoke", "/_kg/api/invite-revoke"]


def test_a_personal_install_passes_the_policy_and_makes_a_registry(tmp_path, kghome):
    sup = supervisor(tmp_path, kghome, {"cpu_only": True, "retention": "personal"})
    serve = next(c for c in sup.children if c.name == "serve")
    assert serve.argv[serve.argv.index("--retention") + 1] == "personal"
    assert serve.argv[serve.argv.index("--people") + 1] == str(kghome / "data/kscope/people")
    assert sup.people is not None


def test_an_install_json_without_a_policy_runs_personal_on_the_shared_installs_own_root(tmp_path, kghome):
    """An install.json that names no policy (an install from before the personal default, after a
    hot update) runs personal, and its root workspace is the pair the shared serve used, so what
    the shared workspace holds stays the owner's. One that names shared stays shared."""
    def serve(cfg):
        sup = supervisor(tmp_path, kghome, cfg)
        return sup, next(c for c in sup.children if c.name == "serve")
    sup, personal = serve({"cpu_only": True})
    assert personal.argv[personal.argv.index("--retention") + 1] == "personal"
    assert sup.people is not None
    _, shared = serve({"cpu_only": True, "retention": "shared"})
    assert "--retention" not in shared.argv
    for flag in ("--data", "--workdir", "--people"):
        assert personal.argv[personal.argv.index(flag) + 1] == shared.argv[shared.argv.index(flag) + 1]


def test_a_smoke_reads_the_live_registry_without_making_a_new_one(tmp_path, kghome):
    ann = supervisor(tmp_path, kghome, SHARED).people.add("Ann")
    sup = kernelgod.Supervisor(tmp_path / "current", kghome / "tmp/store", kghome / "tmp/logs",
                              PORTS, SHARED, door_dir=kghome / "door", people_read_only=True)
    assert sup.people.get(ann.id) == ann
    assert not (kghome / "tmp/door").exists()


@pytest.mark.linux
def test_smokes_and_snapshots_never_copy_personal_workspaces(tmp_path, kghome, monkeypatch):
    real = kghome / "data/kscope"
    (real / "data").mkdir(parents=True)
    (real / "data/shared.json").write_text("shared root")
    private = real / "people/person-a/data/source.cu"
    private.parent.mkdir(parents=True)
    private.write_text("private source")
    monkeypatch.setattr(kernelgod, "home", lambda: kghome)
    copied = kernelgod.smoke_store(tmp_path / "smoke", empty=False)
    assert (copied / "data/shared.json").read_text() == "shared root"
    assert not (copied / "people").exists()
    release = "1" * 40 + "-cpu"
    installer.snapshot_store(kghome, release)
    assert (kghome / "snapshots" / release / "kscope/data/shared.json").read_text() == "shared root"
    assert not (kghome / "snapshots" / release / "kscope/people").exists()
    assert private.read_text() == "private source"


@pytest.mark.linux
def test_no_file_set_a_backup_is_built_from_holds_the_endpoint_key(tmp_path, kghome, monkeypatch):
    """the key KernelScope digests KernelBox endpoints under
    (lineinfo_split/saved_endpoint.py) lives where the install's secrets do, ~/.config/kernelscope, outside
    the store, so a backup that holds records never holds the key that tests a guess against them: not what
    the hosted save keeps of a work and data tree (persist.classify), nor a smoke's copy or a rollback
    snapshot of the store."""
    import persist
    from lineinfo_split import saved_endpoint
    monkeypatch.delenv(saved_endpoint.KEY_FILE_ENV, raising=False)
    store = kghome / "data/kscope"
    for rel in ("data/index.json", "data/power_artifacts.jsonl", "work/k/k.cu", "work/.calllog/calls.jsonl"):
        (store / rel).parent.mkdir(parents=True, exist_ok=True)
        (store / rel).write_text("a serve's file")
    assert saved_endpoint.endpoint_id("https://kbox.example/mcp")       # a serve's first digest makes the key
    key_file = tmp_path / ".config/kernelscope/endpoint-key"
    assert saved_endpoint.key_path() == str(key_file) and key_file.stat().st_mode & 0o777 == 0o600
    key = key_file.read_bytes()
    monkeypatch.setattr(kernelgod, "home", lambda: kghome)
    smoke = kernelgod.smoke_store(tmp_path / "smoke", empty=False)
    release = "1" * 40 + "-cpu"
    installer.snapshot_store(kghome, release)
    saved = [p for p in store.rglob("*") if p.is_file() and persist.classify(str(p.relative_to(store))) != "skip"]
    copies = [p for root in (smoke, kghome / "snapshots" / release) for p in root.rglob("*") if p.is_file()]
    assert saved and copies
    assert not [p for p in saved + copies if key in p.read_bytes()]


def test_the_installer_smokes_the_proposed_retention_policy(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(installer, "kernelgod", lambda *args, **kw: seen.append(args))
    installer.smoke(tmp_path, {}, True, "sm_90a", retention="personal")
    assert seen[0][-2:] == ("--retention", "personal") and "--personal-kbox" not in seen[0]
    # and the guests' KernelBox it is about to install, {} for none
    for guests in ({}, {"personal_kbox": "shared"}):
        installer.smoke(tmp_path, {}, False, "sm_90a", retention="personal", guests_kbox=guests)
        assert seen[-1][-2:] == ("--personal-kbox", json.dumps(guests))
    # and the page-only choice it is about to record, either way, to a release whose smoke takes it
    cli = tmp_path / "repo/studio/cloud/selfhost/kernelgod.py"
    cli.parent.mkdir(parents=True)
    cli.write_text(Path(kernelgod.__file__).read_text())
    for page_only, flag in ((True, "--page-only"), (False, "--no-page-only")):
        installer.smoke(tmp_path, {}, False, "sm_90a", retention="shared", page_only=page_only)
        assert seen[-1][-3:] == ("--retention", "shared", flag)
    # whichever quotes its CLI names the option in
    cli.write_text("ap.add_argument('--no-page-only', action='store_true')\n")
    installer.smoke(tmp_path, {}, False, "sm_90a", retention="shared", page_only=False)
    assert seen[-1][-3:] == ("--retention", "shared", "--no-page-only"), seen[-1]
    # and none to a release from before that choice, whose smoke would refuse it as an unknown option
    cli.write_text('"""A release\'s kernelgod CLI from before the page-only smoke."""\n')
    for page_only in (True, False):
        installer.smoke(tmp_path, {}, False, "sm_90a", retention="shared", page_only=page_only)
        assert seen[-1][-2:] == ("--retention", "shared"), seen[-1]


def test_a_smoke_starts_its_kernelbox_with_the_page_only_choice_it_is_given(tmp_path, kghome, monkeypatch):
    """A fresh `--retention shared --page-only` install smokes its release before install.json says page-only.
    The smoke's KernelBox gives its workers the installed studio's word, none (so a storeless KernelBox's
    required), and not the "on" of an install for its owner alone that the old install.json would give, or its
    GPU run could pass on a kernel where the studio then refuses every one."""
    cfgdir = tmp_path / ".config/cudaexplorer"
    installer.mint_secrets(cfgdir, cpu_only=False)
    installer.write_private(cfgdir / "install.json", json.dumps({"arch": "sm_90a", "retention": "shared", **PORTS}))
    monkeypatch.delenv(kernelgod.WORKER_CONFINE_ENV, raising=False)
    started = []

    class Started(Exception):
        pass

    class Supervisor(kernelgod.Supervisor):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            started.append(next(c for c in self.children if c.name == "kbox").env)
            raise Started
    monkeypatch.setattr(kernelgod, "Supervisor", Supervisor)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod.signal, "signal", lambda *args: None)
    for flags, word in ((["--page-only"], None), ([], "on"), (["--no-page-only"], "on")):
        with pytest.raises(Started):
            kernelgod.main(["smoke", "--root", str(tmp_path / "current"), "--gpu", "--arch", "sm_90a",
                            "--retention", "shared", "--empty-store", *flags])
        assert started[-1].get(kernelgod.WORKER_CONFINE_ENV) == word, (flags, started[-1])


def test_a_smoke_starts_the_guests_kernelbox_it_is_given_not_the_old_install_jsons(tmp_path, kghome, monkeypatch):
    cfgdir = tmp_path / ".config/cudaexplorer"
    installer.mint_secrets(cfgdir, cpu_only=False)
    # the old install.json says the guests have no KernelBox
    installer.write_private(cfgdir / "install.json", json.dumps({
        "arch": "sm_90a", "retention": "personal", "personal_kbox": "off", **PORTS}))
    started = []

    class Started(Exception):
        pass

    class Supervisor(kernelgod.Supervisor):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            started.append(next(c for c in self.children if c.name == "serve").env)
            raise Started
    monkeypatch.setattr(kernelgod, "Supervisor", Supervisor)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod.signal, "signal", lambda *args: None)

    def smoke(personal_kbox):
        return kernelgod.cmd_smoke(SimpleNamespace(
            root=str(tmp_path / "current"), cpu_only=False, arch="sm_90a", retention="personal",
            empty_store=True, personal_kbox=personal_kbox))
    for given, guests in ((json.dumps({"personal_kbox": "shared"}), True), ("{}", False), (None, False)):
        with pytest.raises(Started):
            smoke(given)
        assert bool(started[-1].get("KSCOPE_PERSONAL_KBOX_TOKEN")) is guests
    for bad in ("not json", "[]", json.dumps({"personal_kbox": 1}), json.dumps({"token": "x"}),
                json.dumps({"personal_kbox_url": "http://127.0.0.1:8931/mcp"})):
        assert smoke(bad) == kernelgod.EX_CONFIG


def test_the_install_records_the_guests_kernelbox_and_a_rerun_keeps_it():
    def args(**kw):
        return SimpleNamespace(**{"no_personal_kbox_url": False, "own_personal_kbox": False, **kw})

    def choice(a, old, cpu_only=False, personal=True):
        return installer.personal_kbox_choice(a, old, cpu_only, personal)
    own, off = {"personal_kbox": "shared"}, {"personal_kbox": "off"}
    # the default on a personal GPU install is the install's own KernelBox; shared and cpu-only have none
    assert choice(args(), {}) == own and choice(args(), {}, personal=False) == {}
    assert choice(args(), {}, cpu_only=True) == {}
    # an older install's guests had a second, ephemeral KernelBox ("own") or one it named: a rerun
    # moves them to the install's own, and so does --own-personal-kbox
    assert choice(args(), {"personal_kbox": "own"}) == own == choice(args(own_personal_kbox=True), {"personal_kbox": "own"})
    assert choice(args(), {"personal_kbox_url": "http://127.0.0.1:8931/mcp"}) == own
    assert choice(args(no_personal_kbox_url=True), own) == off and choice(args(), off) == off
    assert choice(args(own_personal_kbox=True), off) == own
    for kw, cpu_only, says in ((dict(own_personal_kbox=True), True, "--cpu-only"),
                               (dict(own_personal_kbox=True, no_personal_kbox_url=True), False, "contradict")):
        with pytest.raises(installer.Refused, match=says):
            choice(args(**kw), {}, cpu_only)


def test_a_personal_gpu_install_gives_its_guests_their_kernelbox_and_keeps_its_own(tmp_path, kghome):
    cfgdir = tmp_path / ".config/cudaexplorer"
    installer.mint_secrets(cfgdir, cpu_only=False)
    installer.mint_personal_kbox_tokens(cfgdir)
    own = json.loads((cfgdir / "kbox-server-tokens.json").read_text())["agents"]["kscope-admin"]["token"]
    gpu = {"arch": "sm_120a", "retention": "personal", "personal_kbox": "shared"}

    def serve_env(cfg):
        sup = supervisor(tmp_path, kghome, cfg)
        return next(c for c in sup.children if c.name == "serve").env
    env = serve_env(gpu)
    kbox = f"http://127.0.0.1:{PORTS['kbox']}/mcp"
    assert env["KSCOPE_PERSONAL_KBOX_URL"] == kbox and env["KSCOPE_PERSONAL_KBOX_TOKEN"] != own
    assert (env["KBOX_MCP_URL"], env["KBOX_MCP_TOKEN"]) == (kbox, own)
    bare = {k: v for k, v in gpu.items() if k != "personal_kbox"}
    # an older install.json that names another KernelBox leaves its guests GPU-off until a rerun, and
    # its token file is never read
    for cfg in (dict(gpu, retention="shared"), dict(gpu, cpu_only=True), bare,
                dict(bare, personal_kbox_url="http://127.0.0.1:8931/mcp", personal_kbox_token_file="/gone.json")):
        assert not {"KSCOPE_PERSONAL_KBOX_URL", "KSCOPE_PERSONAL_KBOX_TOKEN"} & set(serve_env(cfg))


def test_the_serves_environment_never_carries_the_agents_shell_tokens(tmp_path, monkeypatch):
    """`cudaexplorer mcp` asks the owner to export the agents' tokens in a shell, and a supervisor
    started from that shell without systemd would hand them to the serve and every person's backend."""
    for name in installer.TOKEN_ENV.values():
        monkeypatch.setenv(name, "shell-export-secret")
    env = kernelgod.child_env(tmp_path / "rel", {"cpu_only": True}, ports={})
    assert not set(installer.TOKEN_ENV.values()) & set(env)



def test_the_personal_warm_parent_starts_without_the_shells_credentials(tmp_path, monkeypatch):
    """A person's process never starts with the tokens that `cudaexplorer mcp` asks a shell to export,
    nor with any other credential in the owner's shell, whether other code of the repo reads it or
    not, so a serve started by hand from that shell keeps them from every person's backend too. The
    supervisor passes the owner's shell on to the serve (kernelgod.child_env), the agents' tokens
    aside."""
    from lineinfo_split.serve import zygote
    shell = {name: "shell-secret" for name in (
        "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN", "KG_PUBLIC_KBOX_SECRET", "KG_LOADGEN_SECRET",
        "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "ANTHROPIC_API_KEY")}
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    serve = kernelgod.child_env(tmp_path / "rel", {"cpu_only": True}, ports={})
    assert set(shell) <= set(serve)
    shell.update({name: "shell-export-secret" for name in installer.TOKEN_ENV.values()})
    env = zygote.person_environment({**serve, **shell})
    assert not set(shell) & set(env), sorted(set(shell) & set(env))
    assert env["PATH"] == serve["PATH"] and env["PYTHONPATH"] == serve["PYTHONPATH"]

def test_status_says_in_one_sentence_when_guests_cannot_run_on_the_gpu(kghome, monkeypatch, capsys):
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    never = "personal (default, never chosen)"
    for cfg, policy, guests in (({}, never, installer.GUESTS_OFF_GPU),
                                ({"retention": "personal", "retention_chosen": False}, never,
                                 installer.GUESTS_OFF_GPU),
                                ({"retention": "personal", "retention_chosen": True}, "personal",
                                 installer.GUESTS_OFF_GPU),
                                # installers before the personal default wrote it only when asked
                                ({"retention": "personal"}, "personal", installer.GUESTS_OFF_GPU),
                                # an older install's record of another KernelBox names nothing now
                                ({"personal_kbox_url": "http://127.0.0.1:8931/mcp?token=pasted"}, never,
                                 installer.GUESTS_OFF_GPU),
                                ({"retention": "shared"}, "shared", None),
                                ({"cpu_only": True}, never, None)):
        monkeypatch.setattr(kernelgod, "settings", lambda cfg=cfg: cfg)
        assert kernelgod.cmd_status(None) == 3                     # no supervisor runs here
        st = json.loads(capsys.readouterr().out)
        assert (st["retention"], st.get("guests_gpu")) == (policy, guests), st
    assert installer.guests_gpu({}) == installer.GUESTS_OFF_GPU
    assert "owner's runs are unaffected" in installer.GUESTS_OFF_GPU


def test_the_gpu_off_sentence_names_the_flag_that_turns_the_guests_kernelbox_back_on():
    """A plain rerun keeps a recorded "off", so the sentence must name --own-personal-kbox, and
    following it gives the guests the install's own KernelBox."""
    flags = dict(no_personal_kbox_url=False, own_personal_kbox=False)
    off = installer.personal_kbox_choice(SimpleNamespace(**dict(flags, no_personal_kbox_url=True)), {}, False, True)
    assert installer.guests_gpu(dict(off, retention="personal")) == installer.GUESTS_OFF_GPU
    assert installer.personal_kbox_choice(SimpleNamespace(**flags), off, False, True) == off
    assert "--own-personal-kbox" in installer.GUESTS_OFF_GPU and "without" not in installer.GUESTS_OFF_GPU
    followed = installer.personal_kbox_choice(SimpleNamespace(**dict(flags, own_personal_kbox=True)), off, False, True)
    assert installer.shared_personal_kbox(dict(followed, retention="personal"))


def test_a_shared_studio_without_page_only_refuses_an_invite_and_names_the_way_out(tmp_path, kghome, monkeypatch,
                                                                                    capsys):
    """a shared studio's door keeps no people, so it answered only "this studio sends no invites". The
    command now says why, and how to get a studio that invites, and asks the door nothing. POSITIVE CONTROL: the
    same shared studio, page-only, sends the invite."""
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append(path)
        return 200, json.dumps({"code": "c", "invite": True, "join": "/_kg/join", "signup": True, "uses": 1}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    settings = tmp_path / ".config/cudaexplorer/install.json"
    settings.write_text(json.dumps({"retention": "shared"}))
    assert kernelgod.main(["invite"]) == 1
    err = capsys.readouterr().err
    assert "--retention shared --page-only" in err and "Landlock version 8" in err and sent == [], (err, sent)
    settings.write_text(json.dumps({"retention": "shared", "page_only": True}))
    assert kernelgod.main(["invite"]) == 0 and sent == ["/_kg/api/login-code"], sent


def test_invite_uses_takes_10000_through_the_command_and_refuses_10001_before_asking_the_door(
        tmp_path, kghome, monkeypatch, capsys):
    """`cudaexplorer invite --uses` reads its count with invite_uses in main()'s own parser, so 10000 reaches
    the door's request and 10001 is refused there, naming the range, before anything is sent. A test of
    invite_uses alone would not show that main() uses it."""
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        sent.append((path, json.loads(body) if body else None))
        return 200, json.dumps({"code": "c", "invite": True, "join": "/_kg/join", "signup": True,
                                "uses": 10_000}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps({"retention": "shared", "page_only": True}))
    assert kernelgod.main(["invite", "--uses", "10000"]) == 0
    assert [(path, body.get("uses")) for path, body in sent] == [("/_kg/api/login-code", 10_000)], sent
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        kernelgod.main(["invite", "--uses", "10001"])
    assert refused.value.code == 2 and "from 1 to 10000" in capsys.readouterr().err and len(sent) == 1, sent


def test_invite_prints_the_short_code_where_the_door_gives_one(tmp_path, kghome, monkeypatch, capsys):
    """The short sign-up code (Tokens.short_signup): the door's answer to
    a sign-up invite carries share_code beside the long code, and the link `cudaexplorer invite` prints ends in it. A door from before short codes
    gives only the long code, which the link keeps. The command must print the short code when the door gives
    one."""
    short = "i" + "A" * 26
    answer = {"code": "c", "share_code": short, "invite": True, "join": "/_kg/join", "signup": True, "uses": 1}
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120:
                        (200, json.dumps(answer).encode()))
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps({"retention": "shared", "page_only": True}))
    assert kernelgod.main(["invite"]) == 0
    assert capsys.readouterr().out.strip().endswith("/_kg/join#" + short)
    del answer["share_code"]
    assert kernelgod.main(["invite"]) == 0
    assert capsys.readouterr().out.strip().endswith("/_kg/join#c")


def test_people_suspends_and_resumes_and_invite_pauses_through_the_door(tmp_path, kghome, monkeypatch, capsys):
    """the owner's two switches are one call each to the door, and the lists say what is switched."""
    ann, bob = "p" + "a" * 12, "p" + "b" * 12
    state = {"suspended": {}, "paused": False, "held": True}
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        req = json.loads(body) if body else None
        sent.append((path, req))
        if path == "/_kg/api/people":
            return 200, json.dumps({"people": [
                {"id": ann, "label": "Ann", "created": 0, **({"suspended": 86400} if ann in state["suspended"] else {}),
                 "workspace": {"last_activity": 0, "usage_bytes": 3 << 20, "held": ann in state["suspended"]}},
                {"id": bob, "label": "Bob", "created": 0}]}).encode()
        signups = {"paused": state["paused"], "people": 2, "max_people": 50, "max_people_per_day": 0}
        if path == "/_kg/api/person-suspend":
            state["suspended"].pop(req["person"], None) if not req["suspended"] else state["suspended"].update(
                {req["person"]: 86400})
            return 200, json.dumps({"ok": True, "person": req["person"], "suspended": 86400 if req["suspended"] else None,
                                    **({} if state["held"] else {"workspace": {"error": "the serve did not answer"}})
                                    }).encode()
        if path == "/_kg/api/signups":
            state["paused"] = req["paused"]
            return 200, json.dumps({"ok": True, **signups, "paused": state["paused"]}).encode()
        return 200, json.dumps({"invites": [], "signups": signups}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["people", "--suspend", "ann"]) == 0            # by label, and with no --yes: nothing goes
    assert sent[-1] == ("/_kg/api/person-suspend", {"person": ann, "suspended": True})
    assert f"suspended {ann}" in capsys.readouterr().out
    assert kernelgod.main(["people"]) == 0
    out = capsys.readouterr().out
    assert "SUSPENDED since 1970-01-02T00:00:00Z; data kept 3.0 MiB" in out and out.count("SUSPENDED") == 1
    state["held"] = False                                                 # the serve did not hold the workspace
    assert kernelgod.main(["people", "--suspend", ann]) == 1 and "not held yet" in capsys.readouterr().err
    state["held"] = True
    assert kernelgod.main(["people", "--resume", "Ann"]) == 0
    assert sent[-1] == ("/_kg/api/person-suspend", {"person": ann, "suspended": False})
    assert f"resumed {ann}" in capsys.readouterr().out
    assert kernelgod.main(["people", "--suspend", "Nobody"]) == 1 and "no person has" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        kernelgod.main(["people", "--suspend", "ann", "--resume", "ann"])
    capsys.readouterr()
    # the pause
    assert kernelgod.main(["invite", "--pause"]) == 0 and sent[-1] == ("/_kg/api/signups", {"paused": True})
    assert "sign-ups: PAUSED" in capsys.readouterr().out
    assert kernelgod.main(["invite", "--list"]) == 0
    out = capsys.readouterr().out
    assert "sign-ups: PAUSED" in out and "2 accounts, at most 50 in all" in out
    assert kernelgod.main(["invite", "--resume"]) == 0 and sent[-1] == ("/_kg/api/signups", {"paused": False})
    assert "sign-ups: open" in capsys.readouterr().out
    assert kernelgod.main(["invite", "--pause", "--base", "https://example.org"]) == 1
    with pytest.raises(SystemExit):
        kernelgod.main(["invite", "--pause", "--resume"])


def test_people_gives_more_invites_and_the_lists_say_who_invited_whom(kghome, monkeypatch, capsys):
    """A person's own invites (install.sh --person-invites): `cudaexplorer people --more-invites N PERSON` and
    `--more-invites N --everyone` are one call each to the door, `cudaexplorer people` shows each person's count, and
    `cudaexplorer invite --list` says who made a person's invite and who signed up with it."""
    ann = "p" + "a" * 12
    sent = []

    def owner_get(port, path, owner, body=None, timeout=120):
        req = json.loads(body) if body else None
        sent.append((path, req))
        if path == "/_kg/api/people":
            return 200, json.dumps({"people": [{"id": ann, "label": "Ann", "created": 0,
                                                "invites": {"allowance": 5, "used": 1, "open": 2}}]}).encode()
        if path == "/_kg/api/person-invites":
            return 200, json.dumps({"ok": True, "more": req["more"], "allowance": 5,
                                    **({"everyone": True} if req.get("everyone") else {"person": req["person"]})}).encode()
        return 200, json.dumps({"invites": [
            {"id": "c" * 12, "person": None, "label": None, "person_known": True, "minted": 0, "expires": 86400,
             "state": "used", "uses": 1, "joined": ["p" + "b" * 12], "inviter": ann, "inviter_label": "Ann",
             "joined_labels": ["bob"]},
            {"id": "d" * 12, "person": None, "label": None, "person_known": True, "minted": 0, "expires": 86400,
             "state": "open", "uses": 1, "joined": [], "inviter": "p" + "e" * 12, "inviter_label": None,
             "joined_labels": []}]}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["people", "--more-invites", "3", "ann"]) == 0     # by label
    assert sent[-1] == ("/_kg/api/person-invites", {"more": 3, "person": ann})
    assert capsys.readouterr().out.strip() == f"3 more invite(s) for {ann}: they may now make 5 in all"
    assert kernelgod.main(["people", "--more-invites", "2", "--everyone"]) == 0
    assert sent[-1] == ("/_kg/api/person-invites", {"more": 2, "everyone": True})
    assert "for everyone: each person may now make 5 in all" in capsys.readouterr().out
    calls = len(sent)
    for wrong in (["--more-invites", "0", "ann"], ["--more-invites", "101", "--everyone"], ["--more-invites", "2"],
                  ["--more-invites", "2", "ann", "--everyone"], ["--everyone"]):
        assert kernelgod.main(["people", *wrong]) == 1, wrong
    assert len(sent) == calls and "--more-invites takes N" in capsys.readouterr().err   # none reached the door
    assert kernelgod.main(["people"]) == 0
    assert "  invites: 1 made an account, 2 waiting, of 5" in capsys.readouterr().out
    assert kernelgod.main(["invite", "--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "Ann invited bob" in out[0] and f"p{'e' * 12} (forgotten) invited nobody yet" in out[1], out


def test_people_prints_each_persons_access_log(kghome, monkeypatch, capsys):
    """`cudaexplorer people` prints the access log's totals (serve/person_usage.py) under the person they are of, and
    nothing for a person the log has no row for."""
    ann, bob = "p" + "a" * 12, "p" + "b" * 12

    def owner_get(port, path, owner, body=None, timeout=120):
        return 200, json.dumps({"people": [
            {"id": ann, "label": "ann_k", "created": 0,
             "usage": {"builds": 14, "gpu_runs": 9, "gpu_s": 212.5, "used_s": 4380, "first": 86400, "last": 90000}},
            {"id": bob, "label": "bob", "created": 0}]}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    assert kernelgod.main(["people"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("  ann_k")
    assert out[1] == "  since 1970-01-02: used 1h 13m, 14 builds, 9 GPU runs taking 212.5 s", out
    assert out[2].endswith("  bob") and len(out) == 3
    assert [kernelgod.duration(s) for s in (None, 40, 420, 3600, 4380)] == ["0s", "40s", "7m", "1h 00m", "1h 13m"]


def test_the_door_is_started_with_the_installs_caps_on_accounts(tmp_path, kghome, monkeypatch, door_globals_put_back):
    import frontdoor
    assert installer.PEOPLE_CAP_KEYS == ("max_people", "max_people_per_day")     # the keys a rerun of install keeps
    made = []
    monkeypatch.setattr(frontdoor, "make_server", lambda *a, **k: made.append(k))
    monkeypatch.setattr(frontdoor, "serve_in_thread", lambda door: None)
    for cfg, want in (({}, (0, 0)), ({"max_people": 50, "max_people_per_day": 20}, (50, 20))):
        supervisor(tmp_path, kghome, {"cpu_only": True, "retention": "personal", **cfg}).start_door()
        assert (made[-1]["max_people"], made[-1]["max_people_per_day"]) == want


def test_the_door_is_started_with_the_installs_seats_and_the_lines_times(tmp_path, kghome, monkeypatch,
                                                                          door_globals_put_back):
    """install.json's seats and the room's four other settings reach the door, and a rerun
    of install keeps all five (installer.SEATS_KEYS)."""
    import frontdoor
    assert installer.SEATS_KEYS == ("seats", "seat_idle_minutes", "turn_seconds", "seat_limit_minutes",
                                    "seats_per_network")
    made = []
    monkeypatch.setattr(frontdoor, "make_server", lambda *a, **k: made.append(k))
    monkeypatch.setattr(frontdoor, "serve_in_thread", lambda door: None)
    room = {"seat_idle_minutes": 2, "turn_seconds": 45, "seat_limit_minutes": 30, "seats_per_network": 3}
    for cfg, seats in (({}, frontdoor.SEATS), ({"seats": 3, **room}, 3)):
        supervisor(tmp_path, kghome, {"cpu_only": True, "retention": "personal", **cfg}).start_door()
        assert made[-1]["seats"] == seats
        assert {k: made[-1]["seat_times"].get(k) for k in room} == {k: cfg.get(k) for k in room}




def test_people_load_prints_the_front_counters_and_one_health_line(kghome, monkeypatch, capsys):
    """The owner of a personal studio learns it is in trouble: `cudaexplorer people --load` prints the front's
    counters by kind of action (its private file, counts and times only), each child's starts and the free
    disk, then one health line naming what went wrong since the last look, and exits 3 when it names trouble. A
    trouble that ended is not named again, so a timer that runs it alerts once."""
    kghome.mkdir(parents=True, exist_ok=True)
    now = 1_800_000_000
    period = {"since": now - 3600, "until": now, "shown": 2, "mark_p50": 0.41, "mark_max": 0.88,
              "lets": {"start": 12, "build": 40}, "waited": {"build": 5}, "refused": {},
              "wait_p50_s": {"start": 0.02, "build": 0.4}, "wait_p95_s": {"start": 3.1, "build": 22.0}}
    counters = {"current": period, "previous": None}
    kids = {"children": {"serve": {"up": True, "starts": 1}, "kbox": {"up": True, "starts": 1}},
            "supervisor": "s1", "reloads": 0}
    replies = {"/_kg/api/status": (200, kids)}
    monkeypatch.setattr(kernelgod, "front_counters", lambda: (counters, None))

    def owner_get(port, path, owner, body=None, timeout=120):
        code, reply = replies[path]
        return code, json.dumps(reply).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    disk = {"free": 100e9}
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=disk["free"]))

    said = {}

    def health(expect):
        assert kernelgod.main(["people", "--load"]) == (0 if expect == "ok" else 3)
        out, said["err"] = capsys.readouterr()
        assert out.strip().splitlines()[-1] == "health: " + expect, out
        return out
    out = health("ok")
    assert "  build             40       5       0     0.4 s    22 s" in out, out
    assert "waiting pages shown 2; the people's memory against their mark: p50 41%, highest 88%" in out, out
    assert "children: kbox up (started 1), serve up (started 1)" in out, out
    seen = kghome / "run/load-seen.json"                            # with the install's runtime files
    assert oct(seen.stat().st_mode & 0o777) == "0o600" and "guest" not in seen.read_text()
    # refusals, more waits of a slow kind, memory past the mark and a child that started again are each trouble
    period.update(refused={"build": 3}, waited={"build": 9}, mark_max=1.04)
    period["wait_p95_s"]["build"] = 95.0
    kids["children"]["serve"]["starts"] = 3
    health("trouble: 3 refused for room since the last look (build 3); waits that passed 60 s at p95 since the "
           "last look (build); the people's memory reached 104% of their mark; serve started again 2 times since "
           "the last look")
    health("ok")                                                    # nothing new since: the trouble is not named again
    period["waited"]["build"], period["wait_p95_s"]["build"] = 10, 60.0
    health("ok")                                                    # a p95 of a minute is not past it
    # a look that cannot read one side keeps the last look's counts for it, so recovery names nothing old
    with monkeypatch.context() as m:
        m.setattr(kernelgod, "front_counters", lambda: (None, "the file is not JSON"))
        assert "the front's counters: not readable (the file is not JSON)" in health(
            "trouble: the front's counters are not readable")
    health("ok")
    replies["/_kg/api/status"] = (409, {"ok": False, "code": "serve_not_ready"})
    health("trouble: the children's state is not readable")
    replies["/_kg/api/status"] = (200, kids)
    health("ok")
    period["refused"]["build"] = 4
    health("trouble: 1 refused for room since the last look (build 1)")
    # the front restarts: what its last period added after the last look is named, and the new one counts afresh
    counters["previous"] = dict(period, refused={"build": 6}, until=now)
    counters["current"] = period = {"since": now - 60, "until": now, "lets": {"build": 1}, "mark_p50": 0.4,
                                    "mark_max": 0.5, "refused": {}, "waited": {}}
    health("trouble: 2 refused for room before the front's last start")
    health("ok")
    # a reload's children count their starts afresh: two crashes after it are named, and a first start is none
    kids["reloads"], kids["children"]["serve"]["starts"] = 1, 3
    health("trouble: serve started again 2 times since the last look")
    kids["reloads"], kids["children"]["serve"]["starts"] = 2, 0
    health("ok")
    kids["children"]["serve"]["starts"] = 1
    health("ok")
    # a front with no per-person cgroups counts nothing and samples no memory, however quiet it is
    period.update(since=now - 600, lets={}, mark_p50=None, mark_max=None)
    health("trouble: the people's memory is not measured (no per-person cgroups), so nothing guards it")
    period.update(mark_p50=0.4, mark_max=0.5)
    kids["children"]["kbox"]["up"] = False
    health("trouble: kbox is down")
    kids["children"]["kbox"]["up"] = True
    replies["/_kg/api/status"] = (500, kids)                        # an answer that is no 200 is not read either
    health("trouble: the children's state is not readable")
    replies["/_kg/api/status"] = (200, kids)
    disk["free"] = 3e9
    health("trouble: 3.0 GB free on disk, under the 9 GB a release takes; "   # a GPU install's release
           "2.8 GiB free on disk, under growth_free_gib (5 GiB): people's builds, runs and saves are refused; "
           "2.8 GiB free on disk, under signup_free_gib (20 GiB): no new account is made")
    disk["free"] = 15e9                                                        # only sign-ups are held
    health("trouble: 14.0 GiB free on disk, under signup_free_gib (20 GiB): no new account is made")
    install = kernelgod.config_dir() / "install.json"
    before = install.read_text() if install.is_file() else None
    install.write_text(json.dumps({**kernelgod.settings(), "signup_free_gib": 0}))   # the owner turned it off
    health("ok")
    # a shared studio refuses nothing under either floor: only a release's size counts there, unless
    # its door takes sign-ups (--page-only)
    install.write_text(json.dumps({**kernelgod.settings(), "retention": "shared", "signup_free_gib": 20}))
    health("ok")
    disk["free"] = 3e9
    health("trouble: 3.0 GB free on disk, under the 9 GB a release takes")
    disk["free"] = 15e9
    install.write_text(json.dumps({**kernelgod.settings(), "page_only": True}))
    health("trouble: 14.0 GiB free on disk, under signup_free_gib (20 GiB): no new account is made")
    if before is None:
        install.unlink()
    else:
        install.write_text(before)
    disk["free"] = 100e9
    period["until"] = now - 900                                     # the front writes its file each minute
    health("trouble: the front last wrote its counters at 2027-01-15T07:45:00Z")
    period["until"] = now
    # a seen file that is no JSON object, or nested past the parser's depth, is no last look, never a crash
    for junk in ("[1, 2]", "[" * 100_000):
        seen.write_text(junk)
        health("ok")
    # a look that cannot be kept says so
    with monkeypatch.context() as m:
        m.setattr(kernelgod.installer, "write_private", lambda p, text: (_ for _ in ()).throw(OSError("read-only")))
        health("ok")
        assert "this look could not be kept (read-only)" in said["err"], said
    # a shared studio has no front, which is no trouble
    monkeypatch.setattr(kernelgod, "settings", lambda: {"cpu_only": True, "retention": "shared"})
    assert "the front's counters: none, as a shared studio has no front" in health("ok")
    import urllib.error

    def down(port, path, owner, body=None, timeout=120):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    monkeypatch.setattr(kernelgod, "owner_get", down)
    assert kernelgod.main(["people", "--load"]) == 1                # nothing answers: start it first
    assert "`cudaexplorer start` first" in capsys.readouterr().err

    def slow(port, path, owner, body=None, timeout=120):
        assert timeout >= 120                                       # the door asks the serve for up to 120 s
        raise urllib.error.URLError(TimeoutError("timed out"))
    monkeypatch.setattr(kernelgod, "owner_get", slow)
    health(f"trouble: the door on port {kernelgod.installer.DEFAULT_PORT} did not answer within 150 s")


def test_people_load_tells_new_supervisors_and_quiet_fronts_apart(kghome, monkeypatch, capsys):
    """a reboot or a `cudaexplorer start` makes a new supervisor whose reload count starts at 0
    again, so a crash after it was hidden; a front that died before writing its last minute could net a new refusal
    away; a young period has no memory sample yet; and the seen file keeps only what it needs."""
    kghome.mkdir(parents=True, exist_ok=True)
    now = 1_800_000_000
    period = {"since": now - 60, "until": now, "lets": {}, "refused": {}, "waited": {}, "mark_p50": None,
              "mark_max": None}
    counters = {"current": period, "previous": None}
    kids = {"children": {"serve": {"up": True, "starts": 3}}, "supervisor": "s1", "reloads": 0}
    replies = {"/_kg/api/status": (200, kids)}
    monkeypatch.setattr(kernelgod, "front_counters", lambda: (counters, None))
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120: (
        replies[path][0], json.dumps(replies[path][1]).encode()))
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=100e9))

    def health(expect):
        assert kernelgod.main(["people", "--load"]) == (0 if expect == "ok" else 3)
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1] == "health: " + expect, out
    health("trouble: serve started again 2 times since the last look")
    health("ok")                                                    # a minute-old front has no memory sample yet
    kids["supervisor"] = "s2"                                       # a new supervisor, two crashes after its start
    health("trouble: serve started again 2 times since the last look")
    del kids["supervisor"], kids["reloads"]                         # an older supervisor says neither
    kids["children"]["serve"]["starts"] = 2
    health("trouble: serve started again 1 time since the last look")      # a count that fell: a reload, a crash
    health("ok")
    # the front restarted, and its last period's file was written before the last look's live reading
    period["refused"] = {"build": 2}
    health("trouble: 2 refused for room since the last look (build 2)")
    counters["previous"] = dict(period, refused={"build": 1, "start": 1})
    counters["current"] = {"since": now - 30, "until": now, "lets": {}, "refused": {}, "waited": {},
                           "mark_p50": None, "mark_max": None}
    health("trouble: 1 refused for room before the front's last start")
    # the seen file keeps only its own keys
    seen = kghome / "run/load-seen.json"
    seen.write_text(json.dumps({**json.loads(seen.read_text()), "x": "y" * 60_000}))
    health("ok")
    assert set(json.loads(seen.read_text())) == {"at", "period", "starts", "supervisor", "reloads"}


def test_people_load_keeps_its_baseline_through_partial_answers_and_names_a_last_periods_waits(kghome, monkeypatch,
                                                                                               capsys):
    """a period's answer that lacked some counts reset the last look's, so the next full one
    named old refusals again; a front restart hid its last period's slow waits and memory peak after the last look;
    a seen file with an absurd count crashed the command; and the supervisor's own status must say who it is."""
    kghome.mkdir(parents=True, exist_ok=True)
    now = 1_800_000_000
    period = {"since": now - 600, "until": now, "lets": {"build": 9}, "refused": {"build": 3}, "waited": {"build": 2},
              "wait_p95_s": {"build": 5.0}, "mark_p50": 0.4, "mark_max": 0.9}
    counters = {"current": period, "previous": None}
    kids = {"children": {"serve": {"up": True, "starts": 1}}, "supervisor": "s1", "reloads": 0}
    replies = {"/_kg/api/status": (200, kids)}
    monkeypatch.setattr(kernelgod, "front_counters", lambda: (counters, None))
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120: (
        replies[path][0], json.dumps(replies[path][1]).encode()))
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=100e9))

    def health(expect):
        assert kernelgod.main(["people", "--load"]) == (0 if expect == "ok" else 3)
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1] == "health: " + expect, out
    health("trouble: 3 refused for room since the last look (build 3)")
    counters["current"] = dict(period, refused={}, waited={})       # the door's answer for a period that lacks them
    health("ok")
    counters["current"] = period
    health("ok")                                                    # the same three, not named again
    # the front restarts after its last period waited long and peaked past its mark since the last look
    counters["previous"] = dict(period, waited={"build": 4}, wait_p95_s={"build": 90.0}, mark_max=1.2)
    counters["current"] = {"since": now - 30, "until": now, "lets": {}, "refused": {}, "waited": {},
                           "mark_p50": None, "mark_max": None}
    health("trouble: waits that passed 60 s at p95 (build) before the front's last start; the people's memory "
           "reached 120% of their mark before the front's last start")
    health("ok")
    # an absurd count in the seen file is no count
    seen = kghome / "run/load-seen.json"
    doc = json.loads(seen.read_text())
    doc["period"]["refused"] = {"build": -int("9" * 4300)}
    seen.write_text(json.dumps(doc))
    counters["current"]["refused"] = {"build": 1}
    health("trouble: 1 refused for room since the last look (build 1)")


def _load_world(kghome, monkeypatch, period, previous=None):
    """--load's stand-in door and disk: the counters' reply, which a test changes between looks, a serve up once."""
    kghome.mkdir(parents=True, exist_ok=True)
    counters = {"current": period, "previous": previous}
    kids = {"children": {"serve": {"up": True, "starts": 1}}, "supervisor": "s1", "reloads": 0}
    replies = {"/_kg/api/status": (200, kids)}
    monkeypatch.setattr(kernelgod, "front_counters", lambda: (counters, None))
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120: (
        replies[path][0], json.dumps(replies[path][1]).encode()))
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=100e9))
    return counters


def _health(capsys, expect):
    assert kernelgod.main(["people", "--load"]) == (0 if expect == "ok" else 3)
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] == "health: " + expect, out


def test_people_load_names_slow_waits_when_they_pass_a_minute_not_on_every_look_after(kghome, monkeypatch, capsys):
    """The slow-wait trouble once read the whole period's p95, so one bad hour on a quiet studio
    (3 of 20 builds waiting 90 s) kept it past a minute, and every later look on which any build waited half a
    second named it again and exited 3, for days, until the front restarted. It is named when a kind's p95
    passes the minute since the last look, and again only after it fell back under."""
    now = 1_800_000_000
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    period = {"since": now - 3600, "until": now, "lets": {"build": 20}, "refused": {}, "waited": {"build": 3},
              "wait_p50_s": {"build": 0.4}, "wait_p95_s": {"build": 90.0}, "mark_p50": 0.4, "mark_max": 0.5}
    _load_world(kghome, monkeypatch, period)
    _health(capsys, "trouble: waits that passed 60 s at p95 since the last look (build)")
    for waited in (4, 5, 6):                       # quick waits after the bad hour: the p95 stays at 90 s
        period["waited"]["build"] = waited
        _health(capsys, "ok")
    period["waited"]["build"], period["wait_p95_s"]["build"] = 7, 30.0
    _health(capsys, "ok")                          # it fell back under a minute
    period["waited"]["build"], period["wait_p95_s"]["build"] = 8, 60.0
    _health(capsys, "ok")                          # a p95 of a minute is not past it
    period["waited"]["build"], period["wait_p95_s"]["build"] = 9, 75.0
    _health(capsys, "trouble: waits that passed 60 s at p95 since the last look (build)")
    period["wait_p95_s"] = {}                      # an answer without its p95s changes nothing
    _health(capsys, "ok")
    period["waited"]["build"], period["wait_p95_s"] = 10, {"build": 75.0}
    _health(capsys, "ok")


def test_people_load_names_the_last_period_of_a_front_that_restarted_twice_since_the_last_look(kghome, monkeypatch,
                                                                                               capsys):
    """With two restarts between looks (two `cudaexplorer update` reloads), the front's last
    period began after the look, so it matched no saved period and none of its refusals were named while the
    printed line showed them. All of a period that began after the last look is new."""
    now = 1_800_000_000
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    first = {"since": now - 7200, "until": now, "lets": {"build": 5}, "refused": {}, "waited": {}, "mark_p50": 0.3,
             "mark_max": 0.5}
    counters = _load_world(kghome, monkeypatch, first)
    _health(capsys, "ok")
    counters["previous"] = {"since": now - 3000, "until": now - 60, "lets": {"build": 8}, "refused": {"build": 2},
                            "waited": {"build": 1}, "wait_p95_s": {"build": 80.0}, "mark_max": 0.7}
    counters["current"] = {"since": now - 60, "until": now, "lets": {}, "refused": {}, "waited": {}, "mark_max": None}
    _health(capsys, "trouble: 2 refused for room before the front's last start; waits that passed 60 s at p95 "
                    "(build) before the front's last start")
    _health(capsys, "ok")


def test_people_load_says_how_the_door_failed_and_waits_for_its_one_look_at_a_time(kghome, monkeypatch, capsys):
    """A failed read says how the door failed, not always that it "did not answer in 150 s" (a reset comes at
    once), and a look holds its lock from before its reads to its write, so two timers' looks never cross."""
    import fcntl
    import urllib.error
    now = 1_800_000_000
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    _load_world(kghome, monkeypatch, {"since": now - 60, "until": now, "lets": {}, "refused": {}, "waited": {}})
    port = kernelgod.installer.DEFAULT_PORT
    for raised, said in ((urllib.error.URLError(TimeoutError("timed out")), f"did not answer within 150 s"),
                         (TimeoutError("timed out"), "did not answer within 150 s"),
                         (ConnectionResetError(104, "Connection reset by peer"),
                          "failed the request ([Errno 104] Connection reset by peer)")):
        def fail(port, path, owner, body=None, timeout=120, raised=raised):
            raise raised
        monkeypatch.setattr(kernelgod, "owner_get", fail)
        _health(capsys, f"trouble: the door on port {port} {said}")
    held = []

    def reads(port, path, owner, body=None, timeout=120):
        fd = os.open(str(kghome / "run/load-seen.json.lock"), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(False)
        except BlockingIOError:
            held.append(True)                      # another look holds it: this one's
        finally:
            os.close(fd)
        return 200, json.dumps({"children": {}}).encode()
    monkeypatch.setattr(kernelgod, "owner_get", reads)
    kernelgod.main(["people", "--load"])
    capsys.readouterr()
    assert held == [True], held


def test_people_load_sends_no_owner_token_to_a_port_another_user_holds(kghome, monkeypatch, capsys):
    """--load, meant for a timer, once sent the owner token to whatever listened on the door's
    port, the studio stopped or not, and through any proxy set. owner_get now sends it only to this user's
    own socket; --load then names the port's holder as trouble and sends nothing."""
    import http.server
    seen = []

    class Door(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    kghome.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=100e9))
    monkeypatch.setattr(kernelgod, "peer_uid", lambda sock: os.getuid() + 1, raising=False)    # another user's
    try:
        assert kernelgod.people_load(srv.server_address[1], "the-owner-token", {"cpu_only": True}) == 3
    finally:
        srv.shutdown()
        srv.server_close()
    out = capsys.readouterr().out
    assert seen == [], seen
    assert out.strip().splitlines()[-1].startswith("health: trouble: the request did not go to the studio: "), out
    assert "not this user's" in out, out


def test_people_load_names_an_agents_refusals_but_not_its_waits_behind_people(kghome, monkeypatch, capsys):
    """an agent's action waits behind people's own by design, so `cudaexplorer people --load` shows its counts
    under a kind of their own and calls its long waits no trouble, in this period or the one before a restart, while
    one refused for room still is."""
    kghome.mkdir(parents=True, exist_ok=True)
    now = 1_800_000_000
    period = {"since": now - 3600, "until": now, "shown": 0, "mark_p50": 0.4, "mark_max": 0.8,
              "lets": {"build": 4, "agent": 30}, "waited": {"agent": 12}, "refused": {},
              "wait_p50_s": {"build": 0.4, "agent": 20.0}, "wait_p95_s": {"build": 2.0, "agent": 110.0}}
    counters = {"current": period, "previous": None}
    kids = {"children": {"serve": {"up": True, "starts": 1}}, "supervisor": "s1", "reloads": 0}
    replies = {"/_kg/api/status": (200, kids)}
    monkeypatch.setattr(kernelgod, "front_counters", lambda: (counters, None))
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120: (
        replies[path][0], json.dumps(replies[path][1]).encode()))
    monkeypatch.setattr(kernelgod, "time", Clock(time=lambda: now))
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=100e9))

    def health(expect):
        assert kernelgod.main(["people", "--load"]) == (0 if expect == "ok" else 3)
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1] == "health: " + expect, out
        return out
    assert "  agent             30      12       0      20 s   110 s" in health("ok")
    period["waited"]["agent"] = 13
    health("ok")                                                    # more long waits of an agent's: no trouble
    period["refused"] = {"agent": 2}
    health("trouble: 2 refused for room since the last look (agent 2)")
    # the front restarts: its last period's agent waits are no trouble either, and its refusals are
    counters["previous"] = dict(period, waited={"agent": 20}, refused={"agent": 3})
    counters["current"] = {"since": now - 30, "until": now, "lets": {}, "refused": {}, "waited": {},
                           "mark_p50": None, "mark_max": None}
    health("trouble: 1 refused for room before the front's last start")


def test_the_supervisors_status_names_itself_and_its_reloads(tmp_path, kghome):
    """people --load tells a child's restarts from new children by the supervisor's own status."""
    sup = supervisor(tmp_path, kghome, {**SHARED, "retention": "personal"})
    status = sup.hooks().status()
    assert status["supervisor"] == sup.door_id and status["reloads"] == 0 and "children" in status, status
    # a reload's new children and its count are read together: not while it swaps them
    with sup.reload_mu:
        reader = threading.Thread(target=lambda: got.append(sup.hooks().status()), daemon=True)
        got = []
        reader.start()
        reader.join(0.5)
        assert reader.is_alive() and not got
    reader.join(10)
    assert got and got[0]["reloads"] == 0, got


def test_supervisor_prints_one_json_line_and_writes_nothing(kghome, monkeypatch, capsys):
    """`cudaexplorer supervisor`, the read a watcher off the box can make each minute: the door's
    own status of the supervisor and the free disk against the sign-up floor, as one JSON line. Unlike `people
    --load` it keeps nothing between looks, so no file under the install's home or config changes; a door that does
    not answer is said in the line, and the disk is still read. The free disk is not rounded, and the floor is null
    where the door applies none, by the rule `people --load` uses."""
    kghome.mkdir(parents=True, exist_ok=True)
    kids = {"children": {"serve": {"up": True, "starts": 2}, "kbox": {"up": False, "starts": 5}},
            "supervisor": "s1", "reloads": 1}
    asked = []

    def owner_get(port, path, owner, body=None, timeout=120):
        asked.append((path, body, timeout))
        return 200, json.dumps(kids).encode()
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=15.5 * 2 ** 30))
    home = kghome.parent                                            # the fixture's HOME, which holds the config too

    def files():
        return {str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in sorted(home.rglob("*"))}
    before = files()
    assert kernelgod.main(["supervisor"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and json.loads(out) == {**kids, "free_gib": 15.5, "signup_free_gib": 20}
    assert asked == [("/_kg/api/status", None, kernelgod.SUPERVISOR_ASK_S)]
    import urllib.error

    def down(port, path, owner, body=None, timeout=120):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    monkeypatch.setattr(kernelgod, "owner_get", down)
    assert kernelgod.main(["supervisor"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert set(doc) == {"door_error", "free_gib", "signup_free_gib"} and "`cudaexplorer start` first" in doc["door_error"]
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=120: (
        409, json.dumps({"ok": False, "code": "serve_not_ready"}).encode()))
    assert kernelgod.main(["supervisor"]) == 1
    assert json.loads(capsys.readouterr().out)["door_error"] == "HTTP 409: serve_not_ready"
    assert files() == before
    # a value just under the floor stays under it, where two decimals would round it onto the floor
    monkeypatch.setattr(kernelgod, "owner_get", owner_get)
    monkeypatch.setattr(kernelgod.shutil, "disk_usage", lambda where: SimpleNamespace(free=20 * 2 ** 30 - 2 ** 20))
    assert kernelgod.main(["supervisor"]) == 0
    assert json.loads(capsys.readouterr().out)["free_gib"] == 19.9990234375
    # a shared studio's door makes no accounts, so it has no floor, unless it takes sign-ups (--page-only)
    for cfg, floor in (({"cpu_only": True, "retention": "shared"}, None),
                       ({"cpu_only": True, "retention": "shared", "page_only": True, "signup_free_gib": 7}, 7),
                       ({"cpu_only": True, "retention": "personal", "signup_free_gib": 0}, 0)):
        monkeypatch.setattr(kernelgod, "settings", lambda cfg=cfg: cfg)
        assert kernelgod.main(["supervisor"]) == 0
        assert json.loads(capsys.readouterr().out)["signup_free_gib"] == floor, cfg
