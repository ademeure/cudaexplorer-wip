"""What the local studio (KernelScope's serve) refuses: requests made for another site's name or from another site's
page, requests without the launch key a Mac's launcher makes, directory listings and raw workspace files, and the
content security policy of its pages."""
from __future__ import annotations

from email.message import Message

import pytest

from lineinfo_split.serve import csp, page_surface, principal
from rsi_core import launch_key


def headers(**named):
    msg = Message()
    for name, values in named.items():
        for value in values if isinstance(values, list) else [values]:
            msg[name.replace("_", "-")] = value
    return msg


@pytest.fixture(autouse=True)
def no_listed_hosts(monkeypatch):
    monkeypatch.delenv(principal.ALLOWED_HOSTS_ENV, raising=False)


@pytest.mark.parametrize("host", ["127.0.0.1:8321", "localhost:8321", "[::1]:8321", "LOCALHOST"])
def test_loopback_names_are_answered(host):
    assert principal.foreign_request("GET", headers(Host=host)) is None
    assert principal.foreign_request("POST", headers(Host=host, Origin=f"http://{host}")) is None


@pytest.mark.parametrize("host", ["evil.example:8321", "localhost.:8321", "127.0.0.1.:8321", "127.0.0.2", "0.0.0.0"])
def test_another_name_for_this_computer_is_refused(host):
    status, reply = principal.foreign_request("GET", headers(Host=host))
    assert status == 421 and reply["code"] == "host_not_allowed"


def test_two_host_headers_are_refused():
    assert principal.foreign_request("GET", headers(Host=["127.0.0.1", "evil.example"]))[0] == 421


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost.:8321", "file://",
                                    "http://127.0.0.1.evil.example"])
def test_a_post_from_another_sites_page_is_refused(origin):
    status, reply = principal.foreign_request("POST", headers(Host="127.0.0.1:8321", Origin=origin))
    assert status == 403 and reply["code"] == "origin_not_allowed"


@pytest.mark.parametrize("path", ["/api/store_export", "/api/boundary?force=1", "/%61pi/store_export"])
def test_an_api_get_from_another_sites_page_is_refused(path):
    for method in ("GET", "HEAD"):
        status, reply = principal.foreign_request(method, headers(Host="127.0.0.1:8321", Sec_Fetch_Site="cross-site"),
                                                  path)
        assert status == 403 and reply["code"] == "cross_site_api"


@pytest.mark.parametrize("site", ["same-origin", "same-site", "none", None])
def test_an_api_get_from_the_studios_own_page_or_a_program_is_answered(site):
    named = {} if site is None else {"Sec_Fetch_Site": site}
    assert principal.foreign_request("GET", headers(Host="127.0.0.1:8321", **named), "/api/store_export") is None


def test_a_link_from_another_site_still_opens_the_page():
    assert principal.foreign_request("GET", headers(Host="127.0.0.1:8321", Sec_Fetch_Site="cross-site"), "/") is None


def test_a_listed_host_is_answered_only_with_the_setting(monkeypatch):
    assert principal.foreign_request("GET", headers(Host="box.lan:8321"))[0] == 421
    monkeypatch.setenv(principal.ALLOWED_HOSTS_ENV, "box.lan")
    assert principal.foreign_request("GET", headers(Host="box.lan.:8321")) is None


@pytest.mark.parametrize("rel", ["/", "/store.sqlite", "/store.sqlite-wal", "/store.sqlite-shm", "/.layout.lock",
                                 "/heads/.kernel-locks/x", "/.verification-backfill.json", "/items/a.json.lock"])
def test_raw_workspace_files_are_never_served(rel):
    assert page_surface.never_served_data(rel) == (rel != "/")


@pytest.mark.parametrize("rel", ["/index.json", "/vindex.json", "/items/version/ab/cd.json", "/h5/run.h5"])
def test_the_files_the_page_reads_are_still_served(rel):
    assert not page_surface.never_served_data(rel)


def test_no_directory_is_listed():
    pytest.importorskip("clang.cindex", reason="the serve's handler needs libclang, as the studio installs it")
    from lineinfo_split.serve.handler import LiveHandler

    class Stub:
        sent = None

        def send_error(self, code, message=None):
            self.sent = code
    stub = Stub()
    assert LiveHandler.list_directory(stub, "/") is None and stub.sent == 404


def test_the_app_policy_allows_only_its_own_scripts_and_no_framing(monkeypatch):
    # the ISA viewer's address comes from the serve's status, which needs the whole serve
    monkeypatch.setattr(csp, "_viewer_origin", lambda host=None: " http://127.0.0.1:8765")
    policy = dict(d.strip().split(" ", 1) for d in csp.policy("/index.html", ["abc="]).split(";"))
    assert policy["script-src"] == "'self' 'sha256-abc='"
    assert "unsafe-inline" not in policy["script-src"] and "unsafe-eval" not in policy["script-src"]
    assert policy["frame-ancestors"] == "'none'" and policy["object-src"] == "'none'"
    assert policy["base-uri"] == "'none'"


def test_reports_and_uploaded_files_run_sandboxed_or_download():
    assert csp.policy("/data/items/run/x/report.html").startswith("sandbox ") and csp.sandboxed("/reports/x.html")
    assert csp.download_only("/data/items/x/page.js", "text/javascript")
    assert csp.download_only("/data/projects/p/page.html", "text/html")
    assert not csp.download_only("/app.js", "text/javascript")


KEY = "k" * 43


def test_a_request_carries_the_launch_key_in_its_header_or_its_cookie():
    name = launch_key.cookie_name(KEY)
    assert launch_key.carried(headers(X_KScope_Launch_Key=KEY), KEY)
    assert launch_key.carried(headers(Cookie=f"other=1; {name}={KEY}"), KEY)
    assert not launch_key.carried(headers(Cookie=f"{name}={KEY}x"), KEY)
    assert not launch_key.carried(headers(Cookie=f"cx_launch_other={KEY}"), KEY)
    assert not launch_key.carried(headers(X_KScope_Launch_Key="nope", Cookie="a=b"), KEY)
    assert not launch_key.carried(headers(), KEY)


def test_the_launch_cookie_stays_out_of_scripts_and_other_sites():
    value = launch_key.cookie_header(KEY)
    assert value.startswith(f"{launch_key.cookie_name(KEY)}={KEY};")
    assert {"HttpOnly", "SameSite=Strict", "Path=/"} <= {part.strip() for part in value.split(";")}


def test_the_keyed_address_moves_on_to_the_same_address_without_the_key():
    assert launch_key.from_query(launch_key.keyed_url("/", KEY), KEY) == "/"
    assert launch_key.from_query(f"/index.html?name=k&launch_key={KEY}", KEY) == "/index.html?name=k"
    assert launch_key.from_query(f"//evil.example/?launch_key={KEY}", KEY) == "/"
    assert launch_key.from_query("/?launch_key=wrong", KEY) is None and launch_key.from_query("/", KEY) is None
    assert b'url=/index.html?name=k&amp;x=1"' in launch_key.landing_page("/index.html?name=k&x=1")


def test_a_key_file_that_cannot_be_read_lets_nobody_in(tmp_path, monkeypatch):
    monkeypatch.delenv(launch_key.ENV, raising=False)
    assert launch_key.configured() is None
    monkeypatch.setenv(launch_key.ENV, str(tmp_path / "missing"))
    assert launch_key.configured() not in (None, "")
    made = launch_key.make(tmp_path / "launch-key")
    monkeypatch.setenv(launch_key.ENV, str(tmp_path / "launch-key"))
    assert launch_key.configured() == made and (tmp_path / "launch-key").stat().st_mode & 0o077 == 0


class _Sent:
    """The parts of a handler that _launch_key_or_refused touches, recording what it sends."""

    def __init__(self, path, **named):
        self.path, self.command, self.headers = path, "GET", headers(Host="127.0.0.1:8764", **named)
        self.status, self.sent_headers, self.body, self.close_connection = None, {}, b"", False
        self.wfile = self

    def write(self, data):
        self.body += data

    def send_response(self, code):
        self.status = code

    def send_header(self, name, value):
        self.sent_headers[name] = value

    def end_headers(self):
        pass

    def _send_json(self, code, payload, send_body=True):
        self.status, self.body = code, payload


@pytest.mark.parametrize("keyed", [False, True])
def test_the_studio_answers_only_requests_with_its_launch_key(tmp_path, monkeypatch, keyed):
    pytest.importorskip("clang.cindex", reason="the serve's handler needs libclang, as the studio installs it")
    from lineinfo_split.serve.handler import LiveHandler

    monkeypatch.delenv("KSCOPE_ACTOR_TOKENS_JSON", raising=False)
    if keyed:
        key = launch_key.make(tmp_path / "launch-key")
        monkeypatch.setenv(launch_key.ENV, str(tmp_path / "launch-key"))
    else:
        monkeypatch.delenv(launch_key.ENV, raising=False)
    gate = LiveHandler._launch_key_or_refused
    plain = _Sent("/api/status")
    assert gate(plain) is not keyed
    if not keyed:
        return
    assert plain.status == 401 and plain.body["code"] == "launch_key_needed"
    assert gate(_Sent("/api/status", X_KScope_Launch_Key=key))
    assert gate(_Sent("/api/status", Cookie=f"{launch_key.cookie_name(key)}={key}"))
    opened = _Sent(launch_key.keyed_url("/", key))
    assert gate(opened) is False and opened.status == 200
    assert opened.sent_headers["Set-Cookie"] == launch_key.cookie_header(key) and b'url=/"' in opened.body
