"""What the local studio (KernelScope's serve) refuses: requests made for another site's name or from another site's
page, directory listings and raw workspace files, and the content security policy of its pages."""
from __future__ import annotations

from email.message import Message

import pytest

from lineinfo_split.serve import csp, page_surface, principal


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
