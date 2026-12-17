"""The page-only KernelBox install script (page_install/install_cell.py, served as kbox_install.py), run offline:
a loopback server holds the bundle, and the Modal calls (the Dicts, the deploy, the router lookup) are replaced
inside the test. A good bundle deploys once and yields a one-time code; a wrong, oversized or hostile bundle
refuses before anything deploys; a rerun of the same bundle and settings mints a new code without deploying. At
the end the script prints the code first, copies it when it can, then the link, and opens no browser."""
import gzip
import hashlib
import io
import json
import sys
import tarfile
import time
import types
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from rsi_core import testserve

CELL = Path(__file__).resolve().parents[2] / "studio/kernelbox/page_install/install_cell.py"
ORIGIN = "https://example--kernelbox-mcp-server.modal.run"


def bundle(entries) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, kind, payload in entries:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                data = payload.encode() if isinstance(payload, str) else payload
                ti.size, ti.mode = len(data), 0o644
                tf.addfile(ti, io.BytesIO(data))
                continue
            ti.type = {"dir": tarfile.DIRTYPE, "sym": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE,
                       "fifo": tarfile.FIFOTYPE}[kind]
            ti.linkname = payload or ""
            tf.addfile(ti)
    return gzip.compress(buf.getvalue(), mtime=0)


MARKER = ("INSTALLER.json", "file", '{"commit": "' + "a" * 40 + '", "kind": "kbox-page-bundle@1"}')
GOOD = [MARKER, ("studio/kernelbox/python/kernelbox/deploy.py", "file", "print('deploy')\n")]


class Server:
    def __init__(self):
        self.blobs, self.hits = {}, []
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                srv.hits.append(self.path)
                body = srv.blobs.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()
                self.wfile.write(body or b"")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        testserve.serve(self.httpd)

    def put(self, blob: bytes, sha: str = "") -> str:
        """Serve ``blob`` under a bundle path named by ``sha`` (its own sha256 unless given)."""
        path = f"/lineinfo/kbox/bundle/{sha or hashlib.sha256(blob).hexdigest()}.tar.gz"
        self.blobs[path] = blob
        return self.base + path


class FakeDict(dict):
    def put(self, k, v):
        self[k] = v


@pytest.fixture()
def rig(tmp_path):
    srv = Server()
    page = f"{srv.base}/lineinfo/index.html"
    deploys, apps = [], {"kernelbox": None, "kernelbox-gpu": None}
    link = FakeDict()
    rc = [0]

    def bump(name):
        apps[name] = [f"ap-{name}", 1] if apps[name] is None else [apps[name][0], apps[name][1] + 1]

    def load(url, usd=5, at=None, ceiling=100):
        """The script with Modal replaced, and the settings main would make for ``at`` (the page) and ``url``."""
        cell = _fresh()

        def fake_deploy(root, env, s):
            deploys.append((Path(root), env))
            assert (Path(root) / "studio/kernelbox/python/kernelbox/deploy.py").is_file()
            bump("kernelbox")
            bump("kernelbox-gpu")
            return rc[0]
        cell.run_deploy = fake_deploy
        cell._link_dict = lambda env: link
        cell.deployments = lambda env: {k: (list(v) if v else None) for k, v in apps.items()}
        cell.router_origin = lambda env: ORIGIN
        return cell, cell.settings(at or page, url, usd, usd_ceiling=ceiling)

    def install(cell, s):
        # as main does: the Modal function first, then again with the bytes downloaded here
        return cell.run_install(lambda blob: cell.install("kg-test", s, blob, workdir=str(tmp_path / "kbox")), s)

    yield types.SimpleNamespace(srv=srv, page=page, deploys=deploys, link=link, load=load,
                                apps=apps, bump=bump, rc=rc, install=install,
                                workdir=tmp_path / "kbox")
    srv.httpd.shutdown()


def _fresh():
    cell = types.ModuleType("kbox_install_cell")
    exec(compile(CELL.read_text(), str(CELL), "exec"), cell.__dict__)
    return cell


def _code_of(cell, out, s) -> str:
    text = cell.link_text(out, s)
    u = urllib.parse.urlsplit(text)
    # the code is only in the # part, which a browser never sends, under a key without "code=", which a
    # sign-in page would take for its own code
    assert u.query == "" and "code=" not in text
    assert text.startswith(s["page"] + "#kbox-link=" + ORIGIN[len("https://"):] + "/")
    return u.fragment.split("/")[1]


def test_a_good_bundle_deploys_once_and_yields_one_link_with_the_code(rig):
    url = rig.srv.put(bundle(GOOD))
    cell, s = rig.load(url)
    t0 = time.time()
    out = rig.install(cell, s)
    assert "error" not in out, out
    code = _code_of(cell, out, s)
    assert len(code) == 43
    assert [env for _, env in rig.deploys] == ["kg-test"]
    rec = rig.link["code/cell"]
    assert rec["sha256"] == hashlib.sha256(code.encode()).hexdigest()
    assert set(rig.link) == {"code/cell", "deployed"}
    assert t0 + 299 <= rec["expires"] <= time.time() + 301
    assert rig.link["deployed"]["ok"] is True
    env = rig.link["deployed"]["settings"]["deploy_env"]
    assert env["KBOX_PAGE_ONLY"] == "1" and env["KBOX_PAGE_ORIGINS"] == rig.srv.base
    assert env["KBOX_BUNDLE_SHA256"] == s["sha256"] and env["KBOX_GPU_USD_PER_DAY"] == "5"
    assert env["KBOX_GPU_USD_CEILING"] == "100"
    # the app's own default GPU, in the catalog's spelling
    assert env["KBOX_MCP_MODAL_GPU"] == "RTX-PRO-6000"
    assert env["KBOX_MCP_MIN_CONTAINERS"] == "0" and env["KBOX_PACKAGE"] == "full"
    # GPU containers start from a memory snapshot, as production's do
    assert env["KBOX_GPU_MEMORY_SNAPSHOT"] == "1"
    # what crosses into Modal is plain data
    assert json.loads(json.dumps(s)) == s

    # the same bundle and settings again: a new code, no download, no deploy
    hits = len(rig.srv.hits)
    again = rig.install(cell, s)
    code2 = _code_of(cell, again, s)
    assert code2 != code and len(rig.deploys) == 1 and len(rig.srv.hits) == hits
    assert rig.link["code/cell"]["sha256"] == hashlib.sha256(code2.encode()).hexdigest()

    # a changed spend cap, a changed ceiling, or any other deploy setting, deploys again
    out = rig.install(*rig.load(url, usd=7))
    assert "error" not in out and len(rig.deploys) == 2
    out = rig.install(*rig.load(url, usd=7, ceiling=80))
    assert "error" not in out and len(rig.deploys) == 3
    assert rig.link["deployed"]["settings"]["deploy_env"]["KBOX_GPU_USD_CEILING"] == "80"
    cell, s = rig.load(url, usd=7, ceiling=80)
    base = cell.deploy_env
    cell.deploy_env = lambda s: {**base(s), "KBOX_MCP_MIN_CONTAINERS": "1"}
    out = rig.install(cell, s)
    assert "error" not in out and len(rig.deploys) == 4


@pytest.mark.parametrize("why, entries, mutate", [
    ("sha256", GOOD, "sha"),
    ("larger than", GOOD, "cap"),
    ("outside the destination", [MARKER, ("../escape.py", "file", "x")], None),
    ("link to an absolute path", [MARKER, ("studio/link", "sym", "/etc/passwd")], None),
    ("outside the destination", [MARKER, ("studio/up", "sym", "../../x")], None),
    ("link to an absolute path", [MARKER, ("studio/hard", "hard", "/etc/passwd")], None),
    ("special file", [MARKER, ("studio/fifo", "fifo", None)], None),
    ("KernelBox page bundle", [("x.py", "file", "x")], None),
    ("could not be extracted", None, "garbage"),
])
def test_a_bad_bundle_refuses_before_anything_deploys(rig, why, entries, mutate):
    blob = b"not a gzip stream" if mutate == "garbage" else bundle(entries)
    url = rig.srv.put(blob, sha=hashlib.sha256(blob + b"x").hexdigest() if mutate == "sha" else "")
    cell, s = rig.load(url)
    if mutate == "cap":
        cell.MAX_BUNDLE = len(blob) - 1
    out = rig.install(cell, s)
    assert "error" in out and why in out["error"], out
    assert not rig.deploys and "code/cell" not in rig.link and "deployed" not in rig.link
    assert not rig.workdir.exists()


def test_an_absolute_member_path_lands_inside_the_tree(tmp_path):
    """tarfile's "data" filter strips the leading "/" of a member's path, so the file stays under the tree."""
    cell = _fresh()
    blob = bundle([MARKER, ("/abs.py", "file", "x")])
    root = cell.unpack_bundle(blob, hashlib.sha256(blob).hexdigest(), tmp_path / "kbox")
    assert (root / "abs.py").read_text() == "x"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kbox"]


def test_an_unfilled_or_foreign_setting_refuses_before_any_download(rig):
    url = rig.srv.put(bundle(GOOD))
    cell = _fresh()
    for page, bundle_url in (("__PAGE_URL__", url), (rig.page, "http://example.com/" + "a" * 64 + ".tar.gz"),
                             ("https://elsewhere.example/page", url),
                             ("https://a.example:443/p", "https://a.example:443/" + "a" * 64 + ".tar.gz")):
        with pytest.raises(cell.CellError):
            cell.settings(page, bundle_url)
    assert not rig.srv.hits and not rig.deploys and "code/cell" not in rig.link


def test_a_kernelbox_the_cell_did_not_deploy_is_never_replaced(rig):
    cell, s = rig.load(rig.srv.put(bundle(GOOD)))
    rig.bump("kernelbox-gpu")                       # an app of that name, not the cell's
    out = rig.install(cell, s)
    assert "error" in out and "did not" in out["error"], out
    assert not rig.deploys and "code/cell" not in rig.link


def test_a_kernelbox_deployed_again_by_anyone_else_is_never_replaced(rig):
    cell, s = rig.load(rig.srv.put(bundle(GOOD)))
    assert "error" not in rig.install(cell, s)
    rig.bump("kernelbox")                           # a later deploy the cell did not make
    out = rig.install(cell, s)
    assert "error" in out and "did not" in out["error"], out
    assert len(rig.deploys) == 1


def test_a_failed_deploy_is_the_cells_own_and_is_deployed_again(rig):
    cell, s = rig.load(rig.srv.put(bundle(GOOD)))
    rig.rc[0] = 1
    out = rig.install(cell, s)
    assert "error" in out and "exit 1" in out["error"] and rig.link["deployed"]["ok"] is False
    rig.rc[0] = 0
    out = rig.install(cell, s)
    assert "error" not in out and len(rig.deploys) == 2 and rig.link["deployed"]["ok"] is True


def test_only_modal_not_found_means_no_app():
    import modal
    cell = types.ModuleType("fresh_cell")
    exec(compile(CELL.read_text(), str(CELL), "exec"), cell.__dict__)
    cell._history = lambda app_id: 3

    def lookup(error):
        def f(name, environment_name=None):
            if error:
                raise error
            return types.SimpleNamespace(app_id=f"ap-{name}")
        return f
    for error, want in ((None, {"kernelbox": ["ap-kernelbox", 3], "kernelbox-gpu": ["ap-kernelbox-gpu", 3]}),
                        (modal.exception.NotFoundError("no app"), {"kernelbox": None, "kernelbox-gpu": None})):
        cell.modal = types.SimpleNamespace(App=types.SimpleNamespace(lookup=lookup(error)),
                                           exception=modal.exception)
        assert cell.deployments("kg-test") == want
    cell.modal = types.SimpleNamespace(App=types.SimpleNamespace(lookup=lookup(ConnectionError("blip"))),
                                       exception=modal.exception)
    with pytest.raises(cell.CellError, match="could not tell"):
        cell.deployments("kg-test")


def test_the_router_origin_may_carry_a_region_label():
    # Modal served a real deploy's router at https://<name>.us-east.modal.run (10-23)
    cell = types.ModuleType("fresh_cell")
    exec(compile(CELL.read_text(), str(CELL), "exec"), cell.__dict__)

    def router_at(url):
        fn = types.SimpleNamespace(get_web_url=lambda: url)
        return types.SimpleNamespace(Function=types.SimpleNamespace(from_name=lambda *a, **k: fn))
    for url, want in (("https://example--kernelbox-mcp-server.modal.run", "https://example--kernelbox-mcp-server.modal.run"),
                      ("https://example--kernelbox-mcp-server.us-east.modal.run/",
                       "https://example--kernelbox-mcp-server.us-east.modal.run")):
        cell.modal = router_at(url)
        assert cell.router_origin("kg-test") == want
    for url in ("http://example--kernelbox-mcp-server.modal.run", "https://a.b.c.modal.run",
                "https://example--kernelbox-mcp-server.modal.run.example.com"):
        cell.modal = router_at(url)
        with pytest.raises(cell.CellError):
            cell.router_origin("kg-test")


def test_the_latest_version_comes_from_modal_app_history(monkeypatch):
    """`modal app history <id> --json`, Modal's public route to an app's deployments, run on this Python."""
    import subprocess
    cell = _fresh()
    ran, answer = [], [0, json.dumps([{"version": "v12", "client": "1.5.5"}, {"version": "v11", "client": "1.5.5"}])]

    def run(cmd, **k):
        ran.append(cmd)
        return types.SimpleNamespace(returncode=answer[0], stdout=answer[1], stderr="no such app")
    monkeypatch.setattr(subprocess, "run", run)
    assert cell._history("ap-x") == 12
    assert ran[0] == [sys.executable, "-m", "modal", "app", "history", "ap-x", "--json"]
    for rc, stdout in ((1, ""), (0, "[]"), (0, "not json"), (0, '[{"tag": "x"}]')):
        answer[:] = [rc, stdout]
        with pytest.raises(cell.CellError, match="could not read the deployments"):
            cell._history("ap-x")
    # no Python to run it on (a container without the CLI, a broken interpreter): a refusal in words too
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: (_ for _ in ()).throw(FileNotFoundError(cmd[0])))
    with pytest.raises(cell.CellError, match="could not read the deployments"):
        cell._history("ap-x")


def test_loopback_hosts_with_and_without_a_port():
    cell = _fresh()
    for netloc in ("127.0.0.1", "127.0.0.1:8321", "localhost:1", "[::1]", "[::1]:8321"):
        assert cell._url_ok(f"http://{netloc}/p", True), netloc
        assert not cell._url_ok(f"http://{netloc}/p", False), netloc
    for netloc in ("127.0.0.2", "example.com", "[::2]:1", "127.0.0.1.example.com", "[::1"):
        assert not cell._url_ok(f"http://{netloc}/p", True), netloc


BUNDLE = "https://studio.example/lineinfo/kbox/bundle/" + "7" * 64 + "/" + "ab" * 32 + ".tar.gz"


def _settings_of(monkeypatch, cell) -> list:
    """The settings each main call makes, kept as main makes them."""
    made, real = [], cell.settings
    monkeypatch.setattr(cell, "settings", lambda *a: made.append(real(*a)) or made[-1])
    return made


def test_the_command_line_sets_what_the_page_would_have_filled_in(monkeypatch):
    """--page gives the page's origin as the one origin, and --bundle the bundle's URL exactly as the page
    names it, its sha256 taken from the file name; the code is host/code, one line."""
    cell = _fresh()
    made = _settings_of(monkeypatch, cell)
    monkeypatch.setattr(cell, "logged_in", lambda: (_ for _ in ()).throw(AssertionError("stop")))
    with pytest.raises(AssertionError, match="stop"):
        cell.main(["--page", "https://studio.example/lineinfo/index.html", "--bundle", BUNDLE])
    assert made[0]["origins"] == ["https://studio.example"]
    assert made[0]["bundle_url"] == BUNDLE and made[0]["sha256"] == "ab" * 32 and made[0]["http_ok"] is False
    assert cell.code_text({"kbox": ORIGIN, "code": "c" * 43}) == ORIGIN[len("https://"):] + "/" + "c" * 43


def test_the_command_line_refuses_bad_arguments_before_any_modal_call(monkeypatch, capsys):
    cell = _fresh()
    monkeypatch.setattr(cell.modal, "App", lambda *a, **k: (_ for _ in ()).throw(AssertionError("modal")))
    monkeypatch.setattr(cell, "logged_in", lambda: (_ for _ in ()).throw(AssertionError("login")))
    for argv, said in ((["--page", "https://studio.example/p", "--bundle", "ab" * 32], "<sha256>.tar.gz"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE[:-12] + ".tar.gz"],
                        "<sha256>.tar.gz"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE.replace("https", "http")],
                        "is not an https URL"),
                       (["--page", "ftp://studio.example/p", "--bundle", BUNDLE], "the page's URL"),
                       (["--page", "https://studio.example/p#x", "--bundle", BUNDLE], "without a # part"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-per-day", "nan"], "daily GPU spend cap"),
                       # the ceiling holds the starting cap and is at most 100
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-per-day", "101"], "daily GPU spend cap 101"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-ceiling", "101"], "daily GPU spend ceiling 101"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-per-day", "80", "--gpu-usd-ceiling", "50"], "daily GPU spend ceiling 50"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-per-day", "5", "--gpu-usd-ceiling", "4"], "daily GPU spend ceiling 4"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-ceiling", "20000"], "daily GPU spend ceiling 20000"),
                       (["--page", "https://studio.example/p", "--bundle", BUNDLE,
                         "--gpu-usd-ceiling", "nan"], "daily GPU spend ceiling nan"),
                       # origins the KernelBox would refuse when it starts are refused here, before Modal
                       (["--page", "https://studio.example:0/p", "--bundle", BUNDLE], "not one a browser sends"),
                       (["--page", "https://studio.example:/p", "--bundle", BUNDLE], "not one a browser sends"),
                       (["--page", "https://studio.example:0443/p", "--bundle", BUNDLE], "not one a browser sends"),
                       (["--page", "https://a.com,b.com/p", "--bundle", BUNDLE], "not one a browser sends"),
                       (["--page", "https://st_udio.example/p", "--bundle", BUNDLE], "not one a browser sends"),
                       (["--page", "https://exa mple.com/p", "--bundle", BUNDLE], "space or control"),
                       (["--page", "https://a.com\tx/p", "--bundle", BUNDLE], "space or control"),
                       (["--page", "https://[bad/p", "--bundle", BUNDLE], "is not a URL"),
                       (["--page", "https://studio.example/p", "--bundle", "https://[bad/" + "ab" * 32 + ".tar.gz"],
                        "<sha256>.tar.gz"),
                       # the sha256 is the file name in the URL's path, never text in its query
                       (["--page", "https://studio.example/p", "--bundle",
                         "https://studio.example/b/x.tar.gz?y=/" + "ab" * 32 + ".tar.gz"], "<sha256>.tar.gz")):
        assert cell.main(argv) == 2, argv
        assert said in capsys.readouterr().err, argv


def test_without_a_modal_login_the_script_logs_in_then_runs_again(monkeypatch, capsys, tmp_path):
    import os
    cell = _fresh()
    argv = ["--page", "https://studio.example/p", "--bundle", BUNDLE]
    ran = []
    monkeypatch.setattr(cell, "logged_in", lambda: False)
    monkeypatch.setattr(cell.modal, "App", lambda *a, **k: (_ for _ in ()).throw(AssertionError("modal")))
    import subprocess
    real_run = subprocess.run
    rc = [0]
    envs = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, env=None, **k: ran.append(cmd) or envs.append(env)
                        or types.SimpleNamespace(returncode=rc[0]))
    assert cell.main(argv) == 0
    assert ran[0][1:] == ["-m", "modal", "setup"] and ran[1][2:] == argv + ["--after-login"]
    assert "Modal will say it could not open a browser, which is expected" in capsys.readouterr().out
    # a login that failed deploys nothing and runs nothing again
    ran.clear()
    rc[0] = 3
    assert cell.main(argv) == 3 and len(ran) == 1
    # the run after the login that still has no login stops rather than looping
    ran.clear()
    assert cell.main(argv + ["--after-login"]) == 1 and not ran
    assert "still has no login" in capsys.readouterr().err
    _modal_login_opens_no_browser(real_run, envs[0], tmp_path)


def _modal_login_opens_no_browser(run, env, tmp_path):
    """Modal's own login (modal/token_flow.py) opens its link with browser_utils.open_url. On a desktop with a
    browser (a stand-in firefox, alone on PATH, or the system's own browser on macOS and Windows), the environment
    the script gives `modal setup` makes that open nothing, so Modal prints the link instead; the same computer
    without it starts the browser."""
    probe = ("import importlib, sys, webbrowser\n"
             "from modal._utils.browser_utils import open_url\n"
             "sys.platform = sys.argv[1]\n"
             "if sys.platform == 'win32':\n"           # shutil.which needs Windows itself; the default browser stays
             "    import shutil\n"
             "    shutil.which = lambda *a, **k: None\n"
             "importlib.reload(webbrowser)\n"
             "def refuse(*a, **k):\n"
             "    raise SystemExit('a browser was started')\n"
             "for c in vars(webbrowser).values():\n"
             "    if isinstance(c, type) and issubclass(c, webbrowser.BaseBrowser):\n"
             "        c.open = c.open_new = c.open_new_tab = refuse\n"
             "print(open_url('https://modal.com/token-flow/x'))\n")
    (tmp_path / "firefox").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "firefox").chmod(0o755)
    desktop = {"PATH": str(tmp_path), "DISPLAY": ":0", "HOME": str(tmp_path)}
    for platform in ("linux", "darwin", "win32"):
        for given, want in (({"BROWSER": env["BROWSER"]}, "False"), ({}, "a browser was started")):
            done = run([sys.executable, "-I", "-c", probe, platform], env=desktop | given, capture_output=True,
                       text=True, timeout=50)
            assert want in done.stdout + done.stderr, (platform, given, done.stdout[-500:], done.stderr[-500:])


def _run_to_the_end(monkeypatch, cell, copied: bool, tty: bool):
    """main with Modal replaced, as far as the code it prints; whatever opens a browser fails the test."""
    import contextlib
    import webbrowser
    from modal._utils import browser_utils
    monkeypatch.setattr(cell, "logged_in", lambda: True)
    monkeypatch.setattr(cell, "pick_environment", lambda: "kernelscope")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "")       # restored after the test, as it was
    monkeypatch.delenv("MODAL_ENVIRONMENT")
    out = {"kbox": ORIGIN, "code": "c" * 43}

    class App:
        def __init__(self, *a, **k):
            pass

        def function(self, **k):
            return lambda fn: types.SimpleNamespace(remote=lambda s, blob=None: dict(out))

        def run(self):
            return contextlib.nullcontext()
    monkeypatch.setattr(cell.modal, "App", App)
    monkeypatch.setattr(cell.modal.Image, "debian_slim", lambda **k: types.SimpleNamespace(pip_install=lambda *p: None))
    monkeypatch.setattr(cell.modal, "enable_output", contextlib.nullcontext)
    monkeypatch.setattr(cell, "connected_browsers", lambda env: [])

    def no_browser(*a, **k):
        raise AssertionError("a browser was opened")
    for name in ("open", "open_new", "open_new_tab", "get"):
        monkeypatch.setattr(webbrowser, name, no_browser)
    monkeypatch.setattr(browser_utils, "open_url", no_browser)
    clip = []
    monkeypatch.setattr(cell, "copy_to_clipboard", lambda text: clip.append(text) or copied)
    monkeypatch.setattr(cell.sys.stdout, "isatty", lambda: tty, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    made = _settings_of(monkeypatch, cell)
    assert cell.main(["--page", "https://studio.example/p", "--bundle", BUNDLE]) == 0
    return out, made[0], clip


def test_the_script_prints_the_code_first_then_the_link_and_opens_no_browser(monkeypatch, capsys):
    import os
    cell = _fresh()
    monkeypatch.setattr(cell.sys, "platform", "linux")
    out, s, clip = _run_to_the_end(monkeypatch, cell, copied=True, tty=True)
    said = capsys.readouterr().out
    code, link = cell.code_text(out), cell.link_text(out, s)
    assert clip == [code]
    assert said.index("Enter this code in the page:") < said.index(code) < said.index("Copied to your clipboard")
    assert said.index("Copied to your clipboard") < said.index("Or open this link") < said.index(link)
    assert said.count("5 minutes") == 1 and said.isascii()
    assert "\033[1;32mCopied to your clipboard: just paste it into the page.\033[0m" in said
    assert os.environ["MODAL_ENVIRONMENT"] == "kernelscope"


@pytest.mark.parametrize("copied, tty", [(False, True), (True, False)])
def test_the_green_line_shows_only_when_the_code_was_copied_on_a_terminal(monkeypatch, capsys, copied, tty):
    cell = _fresh()
    out, s, _ = _run_to_the_end(monkeypatch, cell, copied=copied, tty=tty)
    said = capsys.readouterr().out
    assert "\033[" not in said
    assert ("Copied to your clipboard" in said) is copied
    assert said.index(cell.code_text(out)) < said.index(cell.link_text(out, s))


@pytest.mark.parametrize("platform, env, wsl, want", [
    ("darwin", {}, False, [["pbcopy"]]),
    ("darwin", {"SSH_CONNECTION": "10.0.0.1 22 10.0.0.2 22"}, False, []),   # it would fill the Mac's clipboard
    ("darwin", {"SSH_TTY": "/dev/ttys001"}, False, []),
    ("win32", {"DISPLAY": ":0"}, False, [["clip"]]),
    ("linux", {}, True, [["clip.exe"]]),                                     # WSL: Windows' own clipboard
    ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, False, [["wl-copy"]]),
    ("linux", {"DISPLAY": ":0"}, False, [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]),
    ("linux", {"WAYLAND_DISPLAY": "w", "DISPLAY": ":1"}, False,
     [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]),
    ("linux", {}, False, []),                  # an ssh session or a server: print only
])
def test_the_clipboard_tool_fits_the_computer(monkeypatch, platform, env, wsl, want):
    cell = _fresh()
    monkeypatch.setattr(cell.sys, "platform", platform)
    monkeypatch.setattr(cell, "_wsl", lambda: wsl)
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert cell.clipboard_commands() == want


def test_copying_tries_each_tool_and_never_raises(monkeypatch):
    import subprocess
    cell = _fresh()
    monkeypatch.setattr(cell, "clipboard_commands", lambda: [["a"], ["b"], ["c"]])
    tried = []

    def run(cmd, input=None, timeout=None, **k):
        tried.append((cmd[0], input, timeout))
        if cmd[0] == "a":
            raise FileNotFoundError(cmd[0])
        if cmd[0] == "b":
            raise subprocess.TimeoutExpired(cmd, timeout)
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    assert cell.copy_to_clipboard("host/code") is True
    assert [t[0] for t in tried] == ["a", "b", "c"] and all(t[1] == b"host/code" and t[2] for t in tried)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=1))
    assert cell.copy_to_clipboard("host/code") is False
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: (_ for _ in ()).throw(RuntimeError("odd")))
    assert cell.copy_to_clipboard("host/code") is False
    monkeypatch.setattr(cell, "clipboard_commands", lambda: [])
    assert cell.copy_to_clipboard("host/code") is False


def test_a_clipboard_tool_that_hangs_is_given_up_after_the_code_is_printed(monkeypatch, capsys, tmp_path):
    """A real (stand-in) xclip that never returns: the code is already on the screen, the copy gives up at its
    timeout, and no line claims a copy."""
    cell = _fresh()
    (tmp_path / "xclip").write_text("#!/bin/sh\nexec sleep 30\n")
    (tmp_path / "xclip").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))              # xsel is missing too
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(cell.sys, "platform", "linux")
    monkeypatch.setattr(cell, "_wsl", lambda: False)
    monkeypatch.setattr(cell, "CLIPBOARD_TIMEOUT_S", 0.5)
    out, s = {"kbox": ORIGIN, "code": "c" * 43}, _fresh().settings("https://studio.example/p", BUNDLE)
    seen, real = [], cell.copy_to_clipboard

    def spy(text):
        seen.append(sys.stdout.getvalue())
        t0 = time.monotonic()
        seen.append((real(text), time.monotonic() - t0))
        return seen[-1][0]
    monkeypatch.setattr(cell, "copy_to_clipboard", spy)
    cell.say_connect(out, s)
    said = capsys.readouterr().out
    assert cell.code_text(out) in seen[0]
    assert seen[1][0] is False and seen[1][1] < 5
    assert "Copied" not in said and cell.link_text(out, s) in said


def test_the_link_names_the_setup_it_is_for(capsys):
    cell = _fresh()
    out = {"kbox": ORIGIN, "code": "c" * 43}
    s = cell.settings("https://studio.example/p", BUNDLE, 5, "s" * 22)
    assert cell.link_text(out, s) == ("https://studio.example/p#kbox-link=" + ORIGIN[len("https://"):]
                                      + "/" + "c" * 43 + "/" + "s" * 22)
    assert cell.main(["--page", "https://studio.example/p", "--bundle", BUNDLE, "--for", "bad id"]) == 2
    assert "setup id" in capsys.readouterr().err


def test_a_copy_with_the_settings_filled_in_runs_with_no_arguments(monkeypatch, capsys):
    """The panel's Copy script replaces the five FILLED_ lines (kboxlink.js fills them as JSON strings, which
    are Python literals too); the copy then needs no argument, and the published script still needs two."""
    text = CELL.read_text()
    filled = text
    for line, value in (('FILLED_PAGE = ""', "https://studio.example/p"), ('FILLED_BUNDLE = ""', BUNDLE),
                        ('FILLED_FOR = ""', "s" * 22)):
        filled = filled.replace(line, line[:-2] + json.dumps(value))
    filled = filled.replace("FILLED_USD_PER_DAY = 5\n", "FILLED_USD_PER_DAY = 7\n")
    filled = filled.replace("FILLED_USD_CEILING = 100\n", "FILLED_USD_CEILING = 70\n")
    cell = types.ModuleType("kbox_install_copy")
    exec(compile(filled, "kbox_install.py", "exec"), cell.__dict__)
    made = _settings_of(monkeypatch, cell)
    monkeypatch.setattr(cell, "logged_in", lambda: (_ for _ in ()).throw(AssertionError("stop")))
    with pytest.raises(AssertionError, match="stop"):
        cell.main([])
    assert (made[0]["page"], made[0]["bundle_url"], made[0]["setup"], made[0]["usd"], made[0]["ceiling"]) == \
        ("https://studio.example/p", BUNDLE, "s" * 22, 7, 70)
    with pytest.raises(SystemExit):
        _fresh().main([])
    assert "--page" in capsys.readouterr().err


def test_a_page_on_loopback_may_name_a_plain_http_bundle_and_no_other_page_may():
    cell = _fresh()
    s = cell.settings("http://127.0.0.1:18731/index.html",
                      "http://127.0.0.1:18731/kbox/bundle/" + "7" * 64 + "/" + "ab" * 32 + ".tar.gz")
    assert s["http_ok"] is True and s["origins"] == ["http://127.0.0.1:18731"]
    with pytest.raises(cell.CellError, match="https"):
        cell.settings("https://studio.example/p", BUNDLE.replace("https://", "http://"))


def test_main_takes_a_loopback_page_and_its_plain_http_bundle(monkeypatch):
    cell = _fresh()
    monkeypatch.setattr(cell, "logged_in", lambda: (_ for _ in ()).throw(AssertionError("stop")))
    with pytest.raises(AssertionError, match="stop"):
        cell.main(["--page", "http://127.0.0.1:18731/", "--bundle",
                   "http://127.0.0.1:18731/kbox/bundle/" + "7" * 64 + "/" + "ab" * 32 + ".tar.gz"])


def test_the_script_deploys_only_the_pages_own_bundle(capsys):
    cell = _fresh()
    other = BUNDLE.replace("studio.example", "elsewhere.example")
    assert cell.main(["--page", "https://studio.example/p", "--bundle", other]) == 2
    assert "not on the page's server" in capsys.readouterr().err


class FakeVolume:
    """The router's key files, as modal.Volume lists and reads them."""

    def __init__(self, files):
        self.files, self.put = dict(files), []

    def listdir(self, d):
        names = sorted({p.split("/", 1)[1] for p in self.files if p.startswith(d + "/")})
        if not names:
            raise FileNotFoundError(d)
        return [types.SimpleNamespace(path=f"{d}/{n}") for n in names]

    def read_file(self, path):
        yield self.files[path]

    def batch_upload(self, force=False):
        import contextlib
        vol = self

        @contextlib.contextmanager
        def up():
            yield types.SimpleNamespace(put_file=lambda f, path: vol.put.append(path))
        return up()


def test_the_terminal_lists_every_browser_that_can_use_the_kernelbox(monkeypatch):
    import json
    cell = _fresh()
    now = time.time()
    kid = lambda c: c * 22                                    # noqa: E731

    def key(c, cls, created, label, by=None):
        rec = {"class": cls, "created": created, "label": label, "jwk": {"kty": "EC"},
               "added_by": kid(by) if by else None}
        return f"keys/{kid(c)}.json", json.dumps(rec).encode()
    vol = FakeVolume(dict([
        key("a", "cell", now - 100, "Firefox on Linux"),
        key("b", "browser", now - 50, "Chrome on a Mac", "a"),      # added after the take-back: listed
        key("c", "browser", now - 5000, "old browser", "a"),        # added before the take-back: gone
        key("d", "cell", now - 200, "revoked one"),
        key("e", "cell", now - 40 * 86400, "idle for 40 days"),
        key("f", "cell", now - 40 * 86400, "idle, but used yesterday"),
        key("g", "browser", now - 30, "added by the revoked one", "d"),   # its cell key went: gone
        (f"revoked/{kid('d')}", b""), (f"epochs/{int((now - 1000) * 1000)}", b""),
        (f"used/{kid('f')}", str(int(now - 86400)).encode()),
    ]))
    monkeypatch.setattr(cell.modal.Volume, "from_name", lambda name, environment_name=None: vol)
    keys = cell.connected_browsers("kernelscope")
    assert [k["label"] for k in keys] == ["Chrome on a Mac", "Firefox on Linux", "idle, but used yesterday"]
    text = cell.browsers_text(keys)
    assert text.startswith("Browsers that can use your KernelBox now (3):") and "--disconnect-all" in text
    assert cell.browsers_text([]) == "No browser is connected to your KernelBox yet."
    assert cell.browsers_text([], disconnected=True) == "No browser is connected to your KernelBox now."
    cell.disconnect_all("kernelscope", keys)
    assert sorted(vol.put) == sorted(f"revoked/{k['key_id']}" for k in keys)
    # no router has started: no key files at all
    monkeypatch.setattr(cell.modal.Volume, "from_name", lambda name, environment_name=None: FakeVolume({}))
    assert cell.connected_browsers("kernelscope") == []


def test_kernelbox_gets_a_modal_environment_of_its_own(monkeypatch, capsys):
    from modal import environments
    cell = _fresh()
    monkeypatch.setenv("MODAL_ENVIRONMENT", "")       # restored after the test, as it was
    monkeypatch.delenv("MODAL_ENVIRONMENT")
    have, made = ["main"], []
    monkeypatch.setattr(environments, "list_environments", lambda: [types.SimpleNamespace(name=n) for n in have])
    monkeypatch.setattr(environments, "create_environment", lambda name: made.append(name) or have.append(name))
    assert cell.pick_environment() == "kernelscope" and made == ["kernelscope"]
    assert cell.pick_environment() == "kernelscope" and made == ["kernelscope"]     # made once
    monkeypatch.setenv("MODAL_ENVIRONMENT", "mine")
    assert cell.pick_environment() == "mine"
    # where Modal refuses a new environment, the default one still works, and the script says so
    monkeypatch.delenv("MODAL_ENVIRONMENT")
    have.remove("kernelscope")
    monkeypatch.setattr(environments, "create_environment",
                        lambda name: (_ for _ in ()).throw(RuntimeError("plan limit")))
    assert cell.pick_environment() == ""
    assert "default one" in capsys.readouterr().out
    # a listing that fails stops the run, rather than picking another environment for this one run
    monkeypatch.setattr(environments, "list_environments", lambda: (_ for _ in ()).throw(RuntimeError("401")))
    with pytest.raises(cell.CellError, match="could not list"):
        cell.pick_environment()


def test_a_rerun_from_another_page_keeps_the_pages_connected_before_it(rig):
    url = rig.srv.put(bundle(GOOD))
    assert "error" not in rig.install(*rig.load(url))
    # the same server under another name is another page origin
    there = rig.srv.base.replace("127.0.0.1", "localhost")
    other, s = rig.load(url.replace(rig.srv.base, there), at=f"{there}/lineinfo/index.html")
    out = rig.install(other, s)
    origins = lambda: rig.link["deployed"]["settings"]["deploy_env"]["KBOX_PAGE_ORIGINS"]     # noqa: E731
    assert "error" not in out and len(rig.deploys) == 2 and origins() == f"{rig.srv.base},{there}"
    assert other.link_text(out, s).startswith(f"{there}/lineinfo/index.html#kbox-link=")
    # a rerun from a page already connected changes no setting, so it only mints a code
    assert "error" not in rig.install(*rig.load(url)) and len(rig.deploys) == 2
    assert origins() == f"{rig.srv.base},{there}"
