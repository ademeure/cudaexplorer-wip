"""The installer's handling of its Modal environment and local record, without contacting Modal."""
from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("modal")
import deploy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "testing"))
from module_clock import Clock  # noqa: E402  (a fake clock for deploy alone, not for every module)


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(deploy.account, "workspace_name", lambda: "someone")
    monkeypatch.setattr(deploy.account, "conf_dir", lambda workspace, env: tmp_path / workspace / env)
    monkeypatch.setattr(deploy.account, "env_names", lambda: {"main", *made})
    monkeypatch.setattr(deploy.account, "create_environment", made.append)
    return made


def ask(command="install", **more):
    return Namespace(**{"command": command, "env": "cudaexplorer", "kernelbox_only": False, "rotate_tokens": None, "restart": False, **more})


def test_a_failed_creation_can_be_repeated(cloud, monkeypatch):
    def refuse(name):
        raise deploy.account.Refused("no")
    with monkeypatch.context() as m, pytest.raises(deploy.account.Refused):
        m.setattr(deploy.account, "create_environment", refuse)
        deploy.dedicated_environment(ask())
    deploy.dedicated_environment(ask())
    assert cloud == ["cudaexplorer"]


def test_a_removed_environment_can_be_installed_again(cloud):
    conf = deploy.dedicated_environment(ask())
    (conf / "cudaexplorer.json").write_text("{}")
    cloud.clear()
    assert deploy.dedicated_environment(ask()) == conf
    assert not (conf / "cudaexplorer.json").exists()
    assert [p.name.split("-")[0] for p in conf.parent.iterdir() if p != conf] == ["cudaexplorer.removed"]


def test_only_tokens_may_adopt_an_environment_without_a_record(cloud):
    cloud.append("cudaexplorer")
    for command in ("install", "info", "verify", "stop"):
        with pytest.raises(SystemExit, match="tokens"):
            deploy.dedicated_environment(ask(command))
    assert deploy.dedicated_environment(ask("tokens")).is_dir()


def test_a_restart_never_creates_an_environment(cloud):
    with pytest.raises(SystemExit, match="was not found"):
        deploy.dedicated_environment(ask(restart=True))
    assert cloud == []


STUDIO = {("Secret", "cudaexplorer"), ("Volume", "cudaexplorer-data"), ("Secret", "kbox-mcp-tokens")}


@pytest.mark.parametrize("left, kernelbox_only, adopted", [
    (STUDIO, False, True), (STUDIO, True, False), ({("Secret", "kbox-mcp-tokens")}, True, True),
    ({("Secret", "kbox-mcp-tokens")}, False, False), ({("Secret", "cudaexplorer")}, False, False),
    ({("Volume", "cudaexplorer-data"), ("Secret", "kbox-mcp-tokens")}, True, False), (set(), False, False)])
def test_a_restart_adopts_a_stopped_installation_of_its_own_kind(cloud, monkeypatch, left, kernelbox_only, adopted):
    def stored(kind):
        def from_name(name, environment_name):
            def hydrate():
                if (kind, name) not in left:
                    raise deploy.modal.exception.NotFoundError(name)
            return Namespace(hydrate=hydrate)
        return Namespace(from_name=from_name)
    for kind in ("Secret", "Volume"):
        monkeypatch.setattr(deploy.modal, kind, stored(kind))
    cloud.append("cudaexplorer")
    restart = ask(restart=True, kernelbox_only=kernelbox_only)
    if adopted:
        directory = deploy.dedicated_environment(restart)
        assert not (directory / "installation.json").exists()      # written once the installation has answered
    else:
        with pytest.raises(SystemExit, match="already in use"):
            deploy.dedicated_environment(restart)


@pytest.mark.parametrize("said, status, stopped", [
    ("", 0, True), ("╭─ Error ─╮\n│ No App with name '{}' found in the │\n│ 'cudaexplorer' environment. │\n╰───╯", 1, True),
    ("No permission to stop app {}", 1, False), ("Network failure: host not found", 1, False), ("", 1, False)])
def test_stop_fails_unless_every_app_is_stopped_or_absent(monkeypatch, said, status, stopped):
    monkeypatch.setattr(deploy.subprocess, "run", lambda command, **options: Namespace(
        returncode=status, stdout="", stderr=said.format(command[-1])))
    if stopped:
        deploy.stop_apps(ask("stop"))
    else:
        with pytest.raises(SystemExit, match="may still be running"):
            deploy.stop_apps(ask("stop"))


def test_the_two_products_never_share_an_environment(cloud):
    deploy.dedicated_environment(ask())
    with pytest.raises(SystemExit, match="different deployment mode"):
        deploy.dedicated_environment(ask(kernelbox_only=True))


def test_a_call_waits_for_a_new_environments_permissions(monkeypatch):
    refused = deploy.modal.exception.PermissionDeniedError("caller does not have function_invoke access")
    answers, waits = [refused, refused, "installed"], []

    def remote(*request):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(deploy.account, "time", Clock(sleep=waits.append))
    assert deploy.account.call(Namespace(remote=remote), "env") == "installed" and waits == [3, 6]
    answers[:] = [refused] * 4
    with pytest.raises(deploy.modal.exception.PermissionDeniedError):
        deploy.account.call(Namespace(remote=remote), "env")


def test_an_interrupted_request_keeps_its_name(tmp_path):
    path, first = deploy.request_id(tmp_path)
    assert deploy.request_id(tmp_path)[1] == first
    path.unlink()
    assert deploy.request_id(tmp_path)[1] != first
    assert json.dumps(path.stat().st_mode & 0o777) == str(0o600)
