"""Token rotation (uv run deploy.py --rotate-tokens): studio/cloud/bootstrap.py rotate_tokens, with a fake Secret
writer in place of Modal's, and the hand-back that scripts/modal_account.py keeps on the user's machine."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "studio/cloud"))
sys.path.append(str(ROOT))

import bootstrap  # noqa: E402
from scripts import modal_account  # noqa: E402

APP = "cudaexplorer"
STUDIO = {"owner": "kgs-old-owner", "agents": {"agent": {"token": "kgs-old-agent"}}}
KBOX = {"agents": {"owner": {"token": "sk-kbox-old-owner", "tier": "admin"},
                   bootstrap.STUDIO_AGENT: {"token": "sk-kbox-old-studio", "tier": "standard", "subclients": True},
                   "kscope": {"token": "sk-kbox-old-kscope", "tier": "standard"},
                   "agent": {"token": "sk-kbox-old-agent", "tier": "standard", "class": "llm"}}}


@pytest.fixture(autouse=True)
def studio_deploy(monkeypatch):
    """bootstrap imports the studio's deploy.py beside it as ``deploy``, which here would be the root one."""
    spec = importlib.util.spec_from_file_location("deploy", ROOT / "studio/cloud/deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "deploy", module)


def secrets_as_read():
    """The two Secrets as read_secrets hands them over, KernelBox's own token copied into the studio's."""
    studio = {"KG_STUDIO_TOKENS_JSON": json.dumps(STUDIO), "KBOX_MCP_TOKEN": "sk-kbox-old-studio",
              bootstrap.STUDIO_LABEL_SUFFIX_COPY: "0a1b2c3d4e"}
    return studio, {"KBOX_MCP_TOKENS_JSON": json.dumps(KBOX)}


def rotate(which, *, studio=True, kbox=True):
    written = {}
    studio_env, kbox_env = secrets_as_read()
    got = bootstrap.rotate_tokens(which, APP, studio_env if studio else None, kbox_env if kbox else None,
                                  lambda name, keys: written.setdefault(name, {}).update(keys))
    return got, written


def tokens(doc):
    return {aid: rec["token"] for aid, rec in doc["agents"].items()}


def test_owner_replaces_only_the_owner_token():
    (studio, kbox), written = rotate("owner")
    assert set(written) == {APP} and set(written[APP]) == {"KG_STUDIO_TOKENS_JSON"}
    assert kbox is None
    assert studio["owner"].startswith("kgs-") and studio["owner"] != STUDIO["owner"]
    assert tokens(studio) == tokens(STUDIO)
    assert studio["label_suffix"] == "0a1b2c3d4e"          # the hand-back keeps the studio's address


def test_agents_replaces_the_tokens_mcp_clients_hold():
    (studio, kbox), written = rotate("agents")
    assert studio["owner"] == STUDIO["owner"]
    assert tokens(studio)["agent"] != "kgs-old-agent"
    new, old = tokens(kbox), tokens(KBOX)
    assert new["agent"].startswith("sk-kbox-") and new["agent"] != old["agent"]
    assert {k: v for k, v in new.items() if k != "agent"} == {k: v for k, v in old.items() if k != "agent"}
    assert json.loads(written[bootstrap.KBOX_SECRET]["KBOX_MCP_TOKENS_JSON"]) == kbox
    assert "KBOX_MCP_TOKEN" not in written[APP]


def test_all_replaces_every_token_and_the_studios_copy_of_its_kernelbox_token():
    (studio, kbox), written = rotate("all")
    assert studio["owner"] != STUDIO["owner"] and tokens(studio)["agent"] != "kgs-old-agent"
    assert not set(tokens(kbox).values()) & set(tokens(KBOX).values())
    assert written[APP]["KBOX_MCP_TOKEN"] == tokens(kbox)[bootstrap.STUDIO_AGENT]
    assert {aid: {k: v for k, v in rec.items() if k != "token"} for aid, rec in kbox["agents"].items()} == \
        {aid: {k: v for k, v in rec.items() if k != "token"} for aid, rec in KBOX["agents"].items()}


def test_a_cpu_only_studio_or_a_kernelbox_alone_changes_only_its_own_secret():
    (studio, kbox), written = rotate("all", kbox=False)
    assert set(written) == {APP} and kbox is None and "KBOX_MCP_TOKEN" not in written[APP]
    (studio, kbox), written = rotate("agents", studio=False)
    assert set(written) == {bootstrap.KBOX_SECRET} and studio is None


def test_nothing_is_written_when_the_installation_has_no_such_token():
    written = {}
    with pytest.raises(SystemExit):
        bootstrap.rotate_tokens("owner", None, None, secrets_as_read()[1], lambda *a: written.update(a=a))
    with pytest.raises(SystemExit):
        bootstrap.rotate_tokens("all", APP, {"KG_STUDIO_TOKENS_JSON": "{}"}, None, lambda *a: written.update(a=a))
    assert not written


def test_the_rotated_hand_back_replaces_the_files_on_this_machine(tmp_path):
    urls = "web https://example-web.modal.run/\nmcp https://example-web.modal.run/mcp"
    conf = tmp_path / "conf" / "ws" / "env"
    result = tmp_path / "result.json"
    for doc in (STUDIO, rotate("all")[0][0]):              # an install's files, then the rotation's over them
        kbox = KBOX if doc is STUDIO else rotate("all")[0][1]
        result.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": False, "studio": doc, "kbox": kbox,
                                      "kbox_url": "https://example-kbox.modal.run/mcp"}))
        dest, _ = modal_account.keep_tokens(result, APP, conf)
    assert json.loads(dest.read_text())["studio"]["owner"] == doc["owner"] != STUDIO["owner"]
    for name, token in (("kernelscope", doc["agents"]["agent"]["token"]), ("kernelbox", tokens(kbox)["agent"])):
        header = json.loads(modal_account.header_file(conf, APP, name).read_text())
        assert header == {"Authorization": f"Bearer {token}"}
    assert dest.stat().st_mode & 0o077 == 0


def test_an_update_restores_the_header_files_an_interrupted_save_left_out(tmp_path):
    urls = "web https://example-web.modal.run/\nmcp https://example-web.modal.run/mcp"
    conf, result = tmp_path / "conf" / "ws" / "env", tmp_path / "result.json"
    result.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": False, "studio": STUDIO, "kbox": KBOX,
                                  "kbox_url": "https://example-kbox.modal.run/mcp"}))
    modal_account.keep_tokens(result, APP, conf)
    headers = [modal_account.header_file(conf, APP, name) for name in ("kernelscope", "kernelbox")]
    kept = [path.read_text() for path in headers]
    headers[1].unlink()
    result.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": False, "tokens_unchanged": True}))
    modal_account.keep_tokens(result, APP, conf)
    assert [path.read_text() for path in headers] == kept


def test_tokens_fetched_while_the_studio_is_stopped_replace_nothing(tmp_path):
    conf, result = tmp_path / "conf" / "ws" / "env", tmp_path / "result.json"
    record = {"app": APP, "urls": "mcp https://example-web.modal.run/mcp", "cpu_only": True, "studio": STUDIO}
    result.write_text(json.dumps(record))
    dest, _ = modal_account.keep_tokens(result, APP, conf)
    result.write_text(json.dumps({**record, "urls": f"studio    {APP} is not deployed in this environment"}))
    with pytest.raises(modal_account.Refused):
        modal_account.keep_tokens(result, APP, conf)
    assert json.loads(dest.read_text()) == record


def test_a_cpu_only_update_restores_its_header_and_removes_kernelboxs(tmp_path):
    conf, result = tmp_path / "conf" / "ws" / "env", tmp_path / "result.json"
    urls = "mcp https://example-web.modal.run/mcp"
    result.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": False, "studio": STUDIO, "kbox": KBOX,
                                  "kbox_url": "https://example-kbox.modal.run/mcp"}))
    modal_account.keep_tokens(result, APP, conf)
    studio, kbox = (modal_account.header_file(conf, APP, name) for name in ("kernelscope", "kernelbox"))
    studio.unlink()
    result.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": True, "tokens_unchanged": True}))
    modal_account.keep_tokens(result, APP, conf)
    assert studio.exists() and not kbox.exists()


@pytest.fixture
def root_deploy(monkeypatch):
    """The root deploy.py, loaded with a stand-in for the modal package: its options need no Modal client."""
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(is_local=lambda: False))
    spec = importlib.util.spec_from_file_location("root_deploy", ROOT / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.account = modal_account                          # imported only beside a Modal client
    umask = os.umask(0o022)
    os.umask(umask)
    yield module
    os.umask(umask)                                         # main sets 077 before it checks the options


def test_deploy_py_hands_the_option_to_the_installer(root_deploy):
    args = argparse.Namespace(cpu_only=False, gpu=None, worker_snapshots=None, rotate_tokens="agents")
    opts = root_deploy.install_options(args)
    assert opts[opts.index("--rotate-tokens") + 1] == "agents"
    assert bootstrap.parser().parse_args(["install", *opts]).rotate_tokens == "agents"
    assert "--rotate-tokens" not in root_deploy.install_options(argparse.Namespace(**{**vars(args),
                                                                                      "rotate_tokens": None}))


@pytest.mark.parametrize("argv", [["tokens", "--rotate-tokens", "all"], ["--kernelbox-only", "--rotate-tokens", "owner"],
                                  ["--rotate-tokens", "everything"], ["verify", "--rotate-tokens", "all"]])
def test_deploy_py_refuses_a_rotation_it_cannot_do(root_deploy, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["deploy.py", *argv])
    monkeypatch.setattr(root_deploy, "run_command", lambda *a: pytest.fail("the options were accepted"))
    with pytest.raises(SystemExit) as stop:
        root_deploy.main()
    assert stop.value.code == 2


def test_a_rotation_that_stopped_partway_makes_the_next_update_fetch_the_tokens(root_deploy, tmp_path):
    urls = "web https://example-web.modal.run/\nmcp https://example-web.modal.run/mcp"
    record = tmp_path / "cudaexplorer.json"
    record.write_text(json.dumps({"app": APP, "urls": urls, "cpu_only": False, "studio": STUDIO, "kbox": KBOX,
                                  "kbox_url": "https://example-kbox.modal.run/mcp"}))
    unchanged = {"tokens_unchanged": True, "cpu_only": False, "urls": urls}
    assert not root_deploy.need_tokens(record, unchanged)
    (tmp_path / root_deploy.ROTATING).touch()
    assert root_deploy.need_tokens(record, unchanged)
