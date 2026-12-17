"""The User Guide (webui/guide.html) and the pair page (webui/pair.html) hold together: every picture,
stylesheet and in-page link they name exists, each picture declares its true shape (so the page does not
jump while it loads), and the two pages link to each other. Static: no serve and no browser."""
import re
import struct
from html.parser import HTMLParser
from pathlib import Path

WEBUI = Path(__file__).resolve().parents[2] / "studio" / "kernelscope" / "webui"


class _Page(HTMLParser):
    """The ids, references, in-page links and pictures of a page. Script bodies are not markup."""

    def __init__(self):
        super().__init__()
        self.ids, self.refs, self.frags, self.imgs = [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])
        for key in ("src", "href", "poster"):
            v = (a.get(key) or "").strip()
            if v.startswith("#"):
                self.frags.append(v[1:])
            elif v and not re.match(r"^[a-z][a-z0-9+.-]*:", v, re.I):
                self.refs.append(v)
        if tag == "img":
            self.imgs.append(a)


def _parse(text):
    page = _Page()
    page.feed(text)
    return page


def _png_size(path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", path
    return struct.unpack(">II", head[16:24])


def _problems(page, root):
    """Every broken reference, missing size or misdeclared shape on a page."""
    out = []
    ids = set(page.ids)
    out += [f"duplicate id {i!r}" for i in sorted(ids) if page.ids.count(i) > 1]
    out += [f"#{f} names no element" for f in page.frags if f and f not in ids]
    for ref in page.refs:
        path, _, frag = ref.partition("#")
        path = path.split("?")[0]
        if path and not (root / path).exists():
            out.append(f"{path} does not exist")
    for img in page.imgs:
        src = img.get("src", "")
        path = root / src
        if not src.endswith(".png") or not path.exists():
            continue
        try:
            w, h = int(img["width"]), int(img["height"])
        except (KeyError, ValueError):
            out.append(f"{src}: no numeric width and height")
            continue
        pw, ph = _png_size(path)
        if abs(w / h - pw / ph) > 0.01 * (pw / ph):
            out.append(f"{src}: declared {w}x{h}, the file is {pw}x{ph}")
    return out


def _read(name):
    return _parse((WEBUI / name).read_text(encoding="utf-8"))


def test_the_checks_catch_each_kind_of_break(tmp_path):
    """The positive control: a page broken every way the checks look for."""
    (tmp_path / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
                                       + struct.pack(">II", 800, 400) + b"\x08\x02\x00\x00\x00")
    page = _parse('<div id="a"></div><div id="a"></div><a href="#nowhere">x</a>'
                  '<img src="missing.png" width="1" height="1"><img src="pic.png" width="800" height="800">'
                  '<img src="pic.png"><a href="https://example.org/">ok</a><a href="#a">ok</a>')
    got = "\n".join(_problems(page, tmp_path))
    for want in ("duplicate id 'a'", "#nowhere", "missing.png does not exist", "declared 800x800",
                 "no numeric width"):
        assert want in got, (want, got)
    assert "example.org" not in got


def test_every_reference_in_the_guide_and_the_pair_page_resolves():
    for name, pictures in (("guide.html", 10), ("pair.html", 6)):
        page = _read(name)
        assert len(page.imgs) >= pictures, name          # it parsed the page
        assert _problems(page, WEBUI) == [], name


def test_the_guide_and_the_pair_page_link_each_other():
    guide, pair = _read("guide.html"), _read("pair.html")
    for src, dst, dst_name in ((guide, pair, "pair.html"), (pair, guide, "guide.html")):
        links = [r for r in src.refs if r.split("#")[0] == dst_name]
        assert links, f"no link to {dst_name}"
        assert [r for r in links if "#" in r and r.split("#", 1)[1] not in dst.ids] == []


def test_the_pair_page_says_what_gpu_runs_cost_and_how_to_stop_them():
    text = (WEBUI / "pair.html").read_text(encoding="utf-8")
    assert 'id="costs"' in text and "costs money" in text and "switch off" in text
