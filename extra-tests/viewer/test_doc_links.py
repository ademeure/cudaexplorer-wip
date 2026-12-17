"""The About page's link to the metrics doc (app/xray.js "docs/METRICS.md") resolves: the server answers
/docs/METRICS.md from sass-isa/docs (http.py _DOC_PATHS) and nothing else under docs/, and the link is
relative, so behind a /viewer/ mount it stays inside the mount."""
import io
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
ISA = ROOT / "sass-isa"
VIEWER = ISA / "viewer"


@pytest.fixture()
def http(monkeypatch):
    monkeypatch.syspath_prepend(str(ISA))
    from viewer.server import http as VHT
    return VHT


class FakeHandler:
    """The parts of a request handler that _send_doc writes to."""

    def __init__(self, repo_dir):
        self.app = SimpleNamespace(repo_dir=str(repo_dir))
        self.wfile = io.BytesIO()
        self.status, self.headers, self.json = None, {}, None

    def send_response(self, code):
        self.status = code

    def send_header(self, name, value):
        self.headers[name] = value

    def end_headers(self):
        pass

    def _send_json(self, obj, code=200, head_only=False):
        self.status, self.json = code, obj


def test_the_metrics_doc_is_served_from_the_repo(http):
    assert http._DOC_PATHS == {"/docs/METRICS.md": ("docs", "METRICS.md")}
    h = FakeHandler(ISA)
    http.Handler._send_doc(h, http._DOC_PATHS["/docs/METRICS.md"])
    assert h.status == 200 and h.headers["Content-Type"] == "text/markdown; charset=utf-8"
    assert h.wfile.getvalue() == (ISA / "docs" / "METRICS.md").read_bytes()


def test_a_tree_without_the_doc_gets_a_404(http, tmp_path):
    h = FakeHandler(tmp_path)
    http.Handler._send_doc(h, ("docs", "METRICS.md"))
    assert h.status == 404 and "ships no docs/METRICS.md" in h.json["error"]


@pytest.mark.tree_scan
def test_the_pages_link_it_relatively():
    js = "\n".join(f.read_text() for f in (VIEWER / "app.js", *sorted((VIEWER / "app").glob("*.js"))))
    links = re.findall(r'href="([^"]*METRICS\.md)"', js)
    assert links and set(links) == {"docs/METRICS.md"}


def test_the_doc_names_no_unshipped_arch():
    text = (ISA / "docs" / "METRICS.md").read_text()
    assert "sm_107" not in text and "/Users/" not in text and "/mnt/" not in text


def test_every_doc_the_viewer_serves_is_in_the_fast_image_and_open_to_preview_visitors(monkeypatch):
    """The fast Modal image drops */docs, and the public preview hides the viewer's docs/ folder, so each doc of
    _DOC_PATHS must be kept by name in both, or the About page's link answers 404 there."""
    monkeypatch.syspath_prepend(str(ISA))
    monkeypatch.syspath_prepend(str(ROOT / "studio/cloud"))
    from viewer.server import http as VHT
    import _app_image
    import door_preview
    for url, rel in VHT._DOC_PATHS.items():
        repo_path = "sass-isa/" + "/".join(rel)
        assert (ROOT / repo_path).is_file(), repo_path
        assert _app_image._fast_repo_cut(repo_path) is None, f"the fast image drops {repo_path}"
        assert door_preview.isa_visitor_get(url), f"the public preview refuses {url}"
    # the folder's other files stay out of both
    assert _app_image._fast_repo_cut("sass-isa/docs/OTHER.md") == "docs"
    assert not door_preview.isa_visitor_get("/docs/OTHER.md")
