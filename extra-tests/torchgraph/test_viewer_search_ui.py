"""The viewer's search in a real browser: the match count, Prev/Next, the lazy match list, and
scripts/refresh_viewer_html.py, which gives a saved page the current viewer."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.fx import symbolic_trace

from torch_graph.visualizer import GraphVisualizer

RELUS = 60


class ManyRelus(nn.Module):
    def forward(self, x):
        for _ in range(RELUS):
            x = torch.relu(x) + 1
        return x


def _refresh_module():
    path = Path(__file__).resolve().parents[2] / "torchgraph" / "scripts" / "refresh_viewer_html.py"
    spec = importlib.util.spec_from_file_location("refresh_viewer_html", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def page_html():
    return GraphVisualizer(symbolic_trace(ManyRelus())).to_html(title="search <test>")


@pytest.fixture(scope="module")
def page(page_html, open_viewer):
    return open_viewer(page_html)


def _count(page):
    return page.inner_text("#search-count")


def _centred(page):
    return page.evaluate("Math.abs(selectedNode.x + selectedNode.w / 2 - camX - W / 2) < 1e-6"
                         " && Math.abs(selectedNode.y + selectedNode.h / 2 - camY - H / 2) < 1e-6")


def test_search_steps_through_the_matches(page):
    assert not page.is_visible("#search-nav")
    page.fill("#search", "relu")
    assert _count(page) == f"{RELUS} matches"

    page.press("#search", "Enter")
    assert _count(page) == f"1 of {RELUS}"
    assert page.evaluate("selectedNode.name") == "relu"
    assert _centred(page)
    assert "relu" in page.inner_text("#node-info")

    page.press("#search", "Enter")
    assert _count(page) == f"2 of {RELUS}"
    assert page.evaluate("selectedNode.name") == "relu_1"

    page.press("#search", "Shift+Enter")
    page.press("#search", "Shift+Enter")     # back past the first match wraps to the last
    assert _count(page) == f"{RELUS} of {RELUS}"
    assert page.evaluate("selectedNode.name") == f"relu_{RELUS - 1}"
    assert _centred(page)

    page.click("#search-next")               # and forward past the last wraps to the first
    assert _count(page) == f"1 of {RELUS}"
    page.press("#search", "Escape")
    page.keyboard.press("n")                 # outside the search box, N and Shift+N step too
    assert _count(page) == f"2 of {RELUS}"
    page.keyboard.press("Shift+N")
    assert _count(page) == f"1 of {RELUS}"


def test_search_list_is_lazy_and_focuses_the_clicked_match(page):
    page.fill("#search", "relu")
    assert not page.is_visible("#search-list")
    page.click("#search-list-btn")
    assert page.is_visible("#search-list")
    rows = page.locator("#search-list .search-row")
    assert 0 < rows.count() < RELUS          # only the rows in view are in the page
    assert "relu" in rows.first.inner_text()

    rows.nth(3).click()
    assert _count(page) == f"4 of {RELUS}"
    assert page.evaluate("selectedNode.name") == "relu_3"
    assert page.locator("#search-list .search-row.current").inner_text().split()[0] == "relu_3"

    for _ in range(40):                      # stepping scrolls the list to the focused row
        page.press("#search", "Enter")
    assert _count(page) == f"44 of {RELUS}"
    current = page.locator("#search-list .search-row.current")
    assert current.inner_text().split()[0] == "relu_43"
    assert current.is_visible()

    page.fill("#search", "no such node")
    assert _count(page) == "no matches"
    assert not page.is_visible("#search-list")
    assert page.is_disabled("#search-next")
    page.fill("#search", "")
    assert not page.is_visible("#search-nav")
    page.evaluate("toggleSearchList()")      # closed again for the next test


def test_search_list_comes_back_whole_after_the_sidebar_was_hidden(page):
    page.fill("#search", "relu")
    page.evaluate("selectedNode = null; updateSearchNav(); toggleSearchList()")
    for _ in range(10):
        page.press("#search", "Enter")
    assert _count(page) == f"10 of {RELUS}"
    page.press("#search", "Escape")          # leave the box, so the letters below are shortcuts
    page.keyboard.press("s")                 # hide the sidebar, step while it is hidden, show it again
    page.keyboard.press("n")
    page.keyboard.press("s")
    assert _count(page) == f"11 of {RELUS}"
    assert page.locator("#search-list .search-row.current").inner_text().split()[0] == "relu_10"
    assert page.locator("#search-list .search-row").count() > 5
    page.evaluate("toggleSearchList()")
    page.fill("#search", "")


def test_search_keys_leave_the_rest_of_the_page_alone(page):
    # this graph has no module groups, so stand in for an isolated one: the page's Escape would end it
    page.evaluate("isolatedGroupKey = 'module:0'")
    page.fill("#search", "relu")
    page.press("#search", "Escape")          # leaves the box and nothing else
    assert page.evaluate("isolatedGroupKey") == "module:0"
    assert page.evaluate("document.activeElement.id") != "search"
    page.evaluate("isolatedGroupKey = null")
    page.keyboard.press("s")                 # hide the sidebar; "/" brings it back with the box focused
    page.keyboard.press("/")
    assert page.evaluate("document.activeElement.id") == "search"
    assert page.is_visible("#sidebar")
    page.fill("#search", "")


def test_next_continues_from_a_selected_node_that_is_not_a_match(page):
    page.fill("#search", "relu")
    page.evaluate("focusNode(NODES.find(n => n.name === 'add_9'))")
    assert page.inner_text("#search-count") == f"{RELUS} matches"
    page.press("#search", "Enter")
    assert page.evaluate("selectedNode.name") == "relu_10"
    page.evaluate("focusNode(NODES.find(n => n.name === 'add_9'))")
    page.press("#search", "Shift+Enter")
    assert page.evaluate("selectedNode.name") == "relu_9"
    page.fill("#search", "")


def test_search_list_reopens_at_the_top_for_a_new_term(page):
    page.fill("#search", "relu")
    page.evaluate("toggleSearchList()")
    page.evaluate("document.getElementById('search-list').scrollTop = 600")
    page.evaluate("toggleSearchList()")      # closed while scrolled down
    page.fill("#search", "add")
    page.evaluate("toggleSearchList()")
    assert page.evaluate("document.getElementById('search-list').scrollTop") == 0
    assert page.locator("#search-list .search-row").first.inner_text().split()[0] == "add"
    page.evaluate("toggleSearchList()")
    page.fill("#search", "")


def test_search_list_made_while_the_sidebar_was_hidden_opens_at_the_top(page):
    page.evaluate("selectedNode = null; draw()")   # no pick, so nothing scrolls the list to a current row
    page.fill("#search", "relu")
    page.evaluate("toggleSearchList()")
    page.evaluate("document.getElementById('search-list').scrollTop = 600")
    # a new term while the sidebar is hidden, as a script on the page can set one
    page.evaluate("""() => { toggleSidebar(); const box = document.getElementById('search');
        box.value = 'add'; box.dispatchEvent(new Event('input')); toggleSidebar(); }""")
    assert page.evaluate("document.getElementById('search-list').scrollTop") == 0
    assert page.locator("#search-list .search-row").first.inner_text().split()[0] == "add"
    page.evaluate("toggleSearchList()")
    page.fill("#search", "")


def test_wheel_zoom_keeps_the_point_under_the_cursor(page):
    page.evaluate("fitView()")
    box = page.locator("#canvas").bounding_box()
    x, y = box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.7
    page.mouse.move(x, y)
    before = page.evaluate(f"screenToWorld({x}, {y})")
    for dy in (-100, -100, 100):
        zoom = page.evaluate("zoom")
        page.mouse.wheel(0, dy)
        page.wait_for_timeout(50)
        assert page.evaluate("zoom") != zoom      # the wheel reached the canvas
        after = page.evaluate(f"screenToWorld({x}, {y})")
        assert abs(after[0] - before[0]) < 1e-6 and abs(after[1] - before[1]) < 1e-6, (before, after)
    page.evaluate("fitView()")


def test_search_counts_only_what_the_view_shows(page):
    page.fill("#search", "x")                # the placeholder x is the graph's only match for "x"
    shown = page.evaluate("NODES.filter(n => n._visible && _matchesSearch(n)).length")
    hidden = page.evaluate("NODES.filter(n => !n._visible && _matchesSearch(n)).length")
    assert page.evaluate("searchMatches.length") == shown
    assert ("hidden by the view options" in _count(page)) == (hidden > 0)
    page.fill("#search", "")


def test_refresh_keeps_a_saved_page_values(page_html):
    refresh = _refresh_module()
    fields = refresh.read_fields(page_html)
    assert [field[0] for field in refresh.FIELDS] == list(fields)
    assert fields["title"] == "search &lt;test&gt;"
    assert fields["fw_data_json"].startswith('{"nodes": [')
    assert fields["bw_data_json"] == fields["opt_data_json"] == "null"
    assert refresh.refresh(page_html) == page_html

    # a page saved by an older viewer: other code around the same values
    older = page_html.replace('<div id="search-nav">', '<div id="search-nav" hidden>').replace(
        "function stepSearch(dir) {", "function stepSearchOld(dir) {")
    assert older != page_html
    assert refresh.refresh(older) == page_html

    with pytest.raises(ValueError, match="no title field"):
        refresh.read_fields("<html>not a viewer page</html>")


def _with_bundles(page_html, js, css):
    """The page as visualizer.py writes it with an embedded h5web bundle (js and css inlined)."""
    refresh = _refresh_module()
    fields = dict(refresh.read_fields(page_html), h5web_bundle_js=f"<script>{js}</script>",
                  h5web_bundle_css=f"<style>{css}</style>", h5web_enabled="true",
                  embedded_h5_json='{"forward": {"gzip": true, "data": "AAAA"}}')
    # put them into the page visualizer.py wrote, where its empty bundles and H5 values stand
    html = page_html
    for before, after in (
            ("</style>\n\n</head>", f"</style>\n{fields['h5web_bundle_css']}\n</head>"),
            ("</script>\n\n\n<script type=\"module\">\nconst H5WEB_ENABLED = false;\nconst EMBEDDED_H5 = null;",
             f"</script>\n\n{fields['h5web_bundle_js']}\n<script type=\"module\">\n"
             f"const H5WEB_ENABLED = true;\nconst EMBEDDED_H5 = {fields['embedded_h5_json']};")):
        assert html.count(before) == 1, before
        html = html.replace(before, after)
    return refresh, fields, html


def test_refresh_reads_bundles_that_hold_its_delimiters(page_html):
    # third-party bundles may hold any text, even a copy of what the template writes after them
    js = ('const fake = `\n<script type="module">\nconst H5WEB_ENABLED = false;\n'
          'const EMBEDDED_H5 = null;\nwindow.H5_NODE_MAPS = {};\n`;')
    refresh, fields, html = _with_bundles(page_html, js, ".x { color: red }")
    assert refresh.read_fields(html) == fields
    assert refresh.refresh(html) == html
    # the CSS bundle comes before the page body, so a copy of the body's opening there is refused
    css = '/* \n</head>\n<body>\n<div id="outer">\n */ .x { color: red }'
    _, _, html = _with_bundles(page_html, js, css)
    with pytest.raises(ValueError, match="more than once"):
        refresh.read_fields(html)


def test_refresh_refuses_a_misread(page_html):
    refresh = _refresh_module()
    broken = page_html.replace(";\nconst BW_DATA = ", ";\nconst BW_DATA = {oops", 1)
    with pytest.raises(ValueError, match="bw_data_json is not JSON"):
        refresh.read_fields(broken)


def test_refresh_keeps_carriage_returns(page_html, tmp_path):
    refresh = _refresh_module()
    src = tmp_path / "in" / "graph.html"
    src.parent.mkdir()
    with open(src, "w", newline="") as f:
        f.write(page_html.replace("search &lt;test&gt;", "first\rsecond"))
    assert refresh.main([str(tmp_path / "out"), str(src)]) == 0
    with open(tmp_path / "out" / "graph.html", newline="") as f:
        assert "<title>first\rsecond</title>" in f.read()


def test_refresh_refuses_before_writing_anything(page_html, tmp_path):
    refresh = _refresh_module()
    a, b = tmp_path / "a" / "graph.html", tmp_path / "b" / "graph.html"
    for path, title in ((a, "A"), (b, "B")):
        path.parent.mkdir()
        path.write_text(page_html.replace("search &lt;test&gt;", title))
    with pytest.raises(SystemExit, match="never overwritten|share a file name"):
        refresh.main([str(b.parent), str(a), str(b)])
    upper = tmp_path / "c" / "GRAPH.html"     # one name to a disk that ignores case
    upper.parent.mkdir()
    upper.write_text(page_html)
    with pytest.raises(SystemExit, match="share a file name"):
        refresh.main([str(tmp_path / "out"), str(a), str(upper)])
    assert "<title>B</title>" in b.read_text()      # the saved page B is untouched
    c = tmp_path / "c" / "other.html"
    c.write_text(page_html)
    bad = tmp_path / "c" / "zzz.html"
    bad.write_text("<html>not a viewer page</html>")
    with pytest.raises(SystemExit, match="nothing written"):
        refresh.main([str(tmp_path / "out"), str(c), str(bad)])
    assert not (tmp_path / "out").exists()


def test_refresh_refuses_a_stray_copy_of_a_declaration(page_html):
    refresh = _refresh_module()
    stale = "/* an older graph:\nconst FW_DATA = {\"nodes\": []};\nconst BW_DATA = null; */"
    page = page_html.replace("\nconst FW_DATA = ", "\n" + stale + "\nconst FW_DATA = ", 1)
    with pytest.raises(ValueError, match="ambiguous"):
        refresh.read_fields(page)


def test_refresh_never_writes_through_a_link_to_a_saved_page(page_html, tmp_path):
    refresh = _refresh_module()
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    a.write_text(page_html.replace("search &lt;test&gt;", "A"))
    b.write_text(page_html.replace("search &lt;test&gt;", "B"))
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.html").symlink_to(b)           # a symlink to another saved page
    with pytest.raises(SystemExit, match="never overwritten"):
        refresh.main([str(out), str(a), str(b)])
    (out / "a.html").unlink()
    os.link(a, out / "a.html")               # a hard link to the page itself
    with pytest.raises(SystemExit, match="never overwritten"):
        refresh.main([str(out), str(a)])
    assert "<title>B</title>" in b.read_text() and "<title>A</title>" in a.read_text()
    (out / "a.html").unlink()
    (out / "a.html").symlink_to(tmp_path / "elsewhere.html")   # a link to anything else is replaced
    assert refresh.main([str(out), str(a)]) == 0
    assert not (out / "a.html").is_symlink() and not (tmp_path / "elsewhere.html").exists()


def test_refresh_writes_nothing_when_a_page_changes_during_the_run(page_html, tmp_path, monkeypatch):
    refresh = _refresh_module()
    a, b, c = tmp_path / "a.html", tmp_path / "b.html", tmp_path / "c.html"
    for path, title in ((a, "A"), (b, "B"), (c, "C")):
        path.write_text(page_html.replace("search &lt;test&gt;", title))
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.html").write_text("an earlier result")
    real_refresh = refresh.refresh

    def refresh_then_break_c(page, template=None):   # c is overwritten by something else, right after
        if "<title>B</title>" in page:               # b was refreshed and before c is read
            c.write_text("<html>half written</html>")
        return real_refresh(page, template)
    monkeypatch.setattr(refresh, "refresh", refresh_then_break_c)
    with pytest.raises(SystemExit, match="nothing written"):
        refresh.main([str(out), str(a), str(b), str(c)])
    assert (out / "a.html").read_text() == "an earlier result"
    assert sorted(p.name for p in out.iterdir()) == ["a.html"]
    with pytest.raises(SystemExit, match="nothing written"):     # nor folders it made
        refresh.main([str(tmp_path / "new" / "deeper" / "out"), str(c)])
    assert not (tmp_path / "new").exists()
    (out / "a.html").chmod(0o600)                    # an existing result keeps its mode
    monkeypatch.setattr(refresh, "refresh", real_refresh)
    assert refresh.main([str(out), str(a)]) == 0
    assert (out / "a.html").stat().st_mode & 0o777 == 0o600


def test_refresh_temporary_files_never_touch_what_is_there(page_html, tmp_path):
    refresh = _refresh_module()
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    a.write_text(page_html.replace("search &lt;test&gt;", "A"))
    b.write_text(page_html.replace("search &lt;test&gt;", "B"))
    out = tmp_path / "out"
    out.mkdir()
    for name in (".a.html.refreshing", ".refreshing-a.html"):    # links where a fixed temp name might be
        (out / name).symlink_to(b)
    assert refresh.main([str(out), str(a)]) == 0
    assert "<title>B</title>" in b.read_text()
    assert "<title>A</title>" in (out / "a.html").read_text() and not (out / "a.html").is_symlink()
    (out / "b.html").mkdir()                  # a destination that is a directory is refused up front
    with pytest.raises(SystemExit, match="is a directory"):
        refresh.main([str(out), str(a), str(b)])
    assert sorted(p.name for p in out.iterdir()) == [".a.html.refreshing", ".refreshing-a.html", "a.html", "b.html"]


def test_refresh_out_dir_through_a_symlink_and_dotdot(page_html, tmp_path):
    refresh = _refresh_module()
    a = tmp_path / "a.html"
    a.write_text(page_html)
    (tmp_path / "real" / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real" / "child")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "a.html").write_text("unrelated")
    # alias/.. is real, as the kernel resolves it, not tmp_path
    assert refresh.main([str(tmp_path / "alias" / ".." / "results"), str(a)]) == 0
    assert (tmp_path / "real" / "results" / "a.html").exists()
    assert (tmp_path / "results" / "a.html").read_text() == "unrelated"
