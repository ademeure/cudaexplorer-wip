"""The viewer's dependency view in a real browser: a pick shows what the picked node depends on, what
depends on it and what has no path to or from it, counted by op kind and for the picked node's exact
operation, with the search's matches as a row of their own."""
import pytest
import torch
import torch.nn as nn
from torch.fx import symbolic_trace

from torch_graph.visualizer import GraphVisualizer


class TwoBranches(nn.Module):
    """mm -> relu -> mm_2 -> add -> matmul, with mm_1 -> relu_1 -> add on the side.
    So mm_2 depends on mm and relu, add and matmul depend on mm_2, and mm_1 and relu_1 have no path to
    or from it. mm and matmul are two operations of one legend kind (Matrix). The inputs x and w1..w4
    are hidden by default, as is the output node."""
    def forward(self, x, w1, w2, w3, w4):
        a = torch.relu(torch.mm(x, w1))
        b = torch.relu(torch.mm(x, w2))
        c = torch.mm(a, w3)
        return torch.matmul(c + b, w4)


@pytest.fixture(scope="module")
def page(open_viewer):
    return open_viewer(GraphVisualizer(symbolic_trace(TwoBranches())).to_html(title="deps"))


@pytest.fixture(autouse=True)
def nothing_picked(page):
    """Each test starts with no pick, an empty search, the default view options and the view on."""
    page.evaluate("""() => {
        selectedNode = null; showNodeInfo(null); showDeps = true;
        document.getElementById('showDeps').checked = true;
        searchTerm = ''; document.getElementById('search').value = ''; refreshSearchMatches();
        isolatedGroupNodes = null; isolatedGroupKey = null;
        showParams = false; document.getElementById('showParams').checked = false;
        hideOutput = true; document.getElementById('hideOutput').checked = true;
        layout(); fitView();
        if (document.activeElement) document.activeElement.blur();   // so the letter keys are shortcuts
    }""")
    yield


def _pick(page, name):
    page.evaluate(f"focusNode(NODES.find(n => n.name === {name!r}))")


def _relations(page):
    """{node name: 'up' | 'down' | 'none' | 'picked'} from the page's own walk."""
    return page.evaluate("""() => depRel && Object.fromEntries(NODES.map(n =>
        [n.name, ['none', 'up', 'down', 'picked'][depRel[n.id]]]))""")


def _table(page):
    """{row label: [it depends on, depend on it, neither]} as the panel shows them, in its order."""
    return page.evaluate("""() => [...document.querySelectorAll('.deps-table tr')].slice(1)
        .map(tr => [...tr.cells].map(td => td.innerText.trim())).map(c => [c[0], c.slice(1)])""")


def _list(page):
    return [row.split()[0] for row in page.locator("#deps-list .search-row").all_inner_texts()]


def _faded(page, name):
    return page.evaluate(f"_depFaded(NODES.find(n => n.name === {name!r}))")


def test_a_pick_shows_what_it_depends_on(page):
    assert not page.is_visible("#deps-panel")
    _pick(page, "mm_2")
    assert _relations(page) == {
        "x": "up", "w1": "up", "w2": "none", "w3": "up", "w4": "none",
        "mm": "up", "relu": "up", "mm_1": "none", "relu_1": "none",
        "mm_2": "picked", "add": "down", "matmul": "down", "output": "down"}
    info = page.inner_text("#deps-info")
    assert ("mm_2 depends on 2 nodes (1 directly), 2 depend on it (1 directly),"
            " and 2 have no path to or from it.") in info
    assert "These counts leave out the 6 hidden nodes." in info
    # the exact operation first (mm alone), then the kinds (Matrix holds mm and matmul)
    assert _table(page) == [
        ["Same operation as mm_2 (mm)", ["1", "0", "1"]],
        ["Matrix (matmul, linear)", ["1", "1", "1"]],
        ["Activation (relu, gelu)", ["1", "0", "1"]],
        ["Other", ["0", "1", "0"]]]
    # the list opens on the picked node's own operation, upstream
    assert page.inner_text(".deps-caption") == "Same operation as mm_2 (mm): 1 that mm_2 depends on"
    assert _list(page) == ["mm"]
    assert page.is_visible(".deps-legend")
    assert _faded(page, "mm_1") and not _faded(page, "mm") and not _faded(page, "matmul")

    page.click(".deps-table tr:nth-child(3) td:nth-child(3) .deps-cell")
    assert page.inner_text(".deps-caption") == "Matrix (matmul, linear): 1 that depends on mm_2"
    assert _list(page) == ["matmul"]
    page.click(".deps-table tr:nth-child(2) td:nth-child(4) .deps-cell")
    assert page.inner_text(".deps-caption") == "Same operation as mm_2 (mm): 1 with no path to or from mm_2"
    assert _list(page) == ["mm_1"]
    assert page.locator(".deps-cell.current").inner_text() == "1"
    assert page.locator(".deps-table tr:nth-child(2) td:nth-child(3) .deps-cell").count() == 0   # a 0 is not a link


def test_a_pick_on_the_canvas_and_a_click_on_empty_space(page):
    page.evaluate("zoom = 1; focusNode(NODES.find(n => n.name === 'relu_1')); selectedNode = null; draw()")
    box = page.locator("#canvas").bounding_box()
    x, y = page.evaluate("""() => { const n = NODES.find(n => n.name === 'relu_1');
        return [(n.x + n.w / 2 - camX - W / 2) * zoom + W / 2, (n.y + n.h / 2 - camY - H / 2) * zoom + H / 2]; }""")
    page.mouse.click(box["x"] + x, box["y"] + y)
    assert page.evaluate("selectedNode.name") == "relu_1"
    assert page.is_visible("#deps-panel")
    assert ("relu_1 depends on 1 node (1 directly), 2 depend on it (1 directly),"
            " and 3 have no path to or from it.") in page.inner_text("#deps-info")
    assert page.inner_text(".deps-caption") == "Same operation as relu_1 (relu): none that relu_1 depends on"
    assert not page.is_visible("#deps-list")
    page.mouse.click(box["x"] + box["width"] - 3, box["y"] + 3)    # the top right corner holds no node
    assert page.evaluate("selectedNode") is None
    assert not page.is_visible("#deps-panel")
    assert not page.is_visible(".deps-legend")
    assert _relations(page) is None


def test_the_search_matches_are_a_row_of_their_own_and_never_fade(page):
    page.fill("#search", "relu")
    _pick(page, "mm_2")
    table = _table(page)
    assert table[0] == ['Matches for "relu"', ["1", "0", "1"]]
    assert table[1][0] == "Same operation as mm_2 (mm)"
    assert page.inner_text(".deps-caption") == 'Matches for "relu": 1 that mm_2 depends on'
    assert _list(page) == ["relu"]
    assert not _faded(page, "relu_1")          # a match with no path to the pick keeps its brightness
    page.fill("#search", "mm")                 # a new term opens the list on its row again
    assert page.inner_text(".deps-caption") == 'Matches for "mm": 1 that mm_2 depends on'
    assert _list(page) == ["mm"]
    assert not _faded(page, "mm_1")
    page.fill("#search", "")
    assert page.inner_text(".deps-caption") == "Same operation as mm_2 (mm): 1 that mm_2 depends on"
    assert _faded(page, "mm_1")


def test_a_list_row_centres_its_node_and_keeps_the_pick(page):
    _pick(page, "matmul")
    assert _table(page)[0] == ["Same operation as matmul (matmul)", ["0", "0", "0"]]
    assert page.inner_text(".deps-caption") == "Same operation as matmul (matmul): none that matmul depends on"
    assert not page.is_visible("#deps-list")
    page.click(".deps-table tr:nth-child(3) td:nth-child(2) .deps-cell")
    assert page.inner_text(".deps-caption") == "Matrix (matmul, linear): 3 that matmul depends on"
    assert _list(page) == ["mm", "mm_1", "mm_2"]
    page.locator("#deps-list .search-row").nth(1).click()
    assert page.evaluate("selectedNode.name") == "matmul"
    assert page.evaluate("""() => { const n = NODES.find(n => n.name === 'mm_1');
        return Math.abs(n.x + n.w / 2 - camX - W / 2) < 1e-6 && Math.abs(n.y + n.h / 2 - camY - H / 2) < 1e-6; }""")
    assert page.locator("#deps-list .search-row.current").inner_text().split()[0] == "mm_1"


def test_the_view_options_change_the_counts(page):
    _pick(page, "matmul")
    page.check("#showParams")
    info = page.inner_text("#deps-info")
    assert "matmul depends on 11 nodes (2 directly), 0 depend on it, and 0 have no path to or from it." in info
    assert "These counts leave out the 1 hidden node." in info
    assert ["Inputs and parameters", ["5", "0", "0"]] in _table(page)
    page.uncheck("#hideOutput")
    info = page.inner_text("#deps-info")
    assert ("matmul depends on 11 nodes (2 directly), 1 depends on it (1 directly),"
            " and 0 have no path to or from it.") in info
    assert "leave out" not in info


def test_an_input_has_no_same_operation_row(page):
    page.check("#showParams")
    _pick(page, "w2")
    assert [label for label, _ in _table(page)] == [
        "Matrix (matmul, linear)", "Activation (relu, gelu)", "Other", "Inputs and parameters"]
    assert page.inner_text(".deps-caption") == "Inputs and parameters: none that w2 depends on"
    page.fill("#search", "relu")               # during a search the list opens on the matches, for an input too
    assert page.inner_text(".deps-caption") == 'Matches for "relu": none that w2 depends on'


class NamedOutput(nn.Module):
    """A module named OUTPUT, whose label reads like the output node's."""
    def __init__(self):
        super().__init__()
        self.OUTPUT = nn.ReLU()

    def forward(self, x):
        return self.OUTPUT(x)


class NamedRelu(nn.Module):
    """A module named relu, called before torch.relu."""
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x):
        return torch.relu(self.relu(x))


def test_only_operations_share_an_operation(open_viewer):
    p = open_viewer(GraphVisualizer(symbolic_trace(NamedOutput())).to_html(title="deps"))
    p.uncheck("#hideOutput")
    p.evaluate("focusNode(NODES.find(n => n.op === 'call_module'))")
    assert p.evaluate("NODES.filter(n => n.target.split('\\n')[0] === 'OUTPUT').length") == 2
    same_op = _table(p)[0]
    assert same_op[0].startswith("Same operation as ") and same_op[0].endswith(" (OUTPUT)")
    assert same_op[1] == ["0", "0", "0"]
    p.close()
    # a module named relu and torch.relu read alike, but a module call is not a function call
    p = open_viewer(GraphVisualizer(symbolic_trace(NamedRelu())).to_html(title="deps"))
    p.evaluate("focusNode(NODES.find(n => n.op === 'call_module'))")
    assert p.evaluate("NODES.filter(n => n.target.split('\\n')[0] === 'relu').length") == 2
    assert _table(p)[0] == ["Same operation as relu (relu)", ["0", "0", "0"]]
    p.close()


def test_a_pick_the_view_options_hide_is_counted_as_hidden(page):
    page.check("#showParams")
    _pick(page, "x")
    page.uncheck("#showParams")                # x, w1..w4 and the output node are hidden now
    assert page.evaluate("selectedNode._visible") is False
    info = page.inner_text("#deps-info")
    assert "x depends on 0 nodes, 7 depend on it (2 directly), and 0 have no path to or from it." in info
    assert "These counts leave out the 6 hidden nodes." in info
    # the pick's own kind keeps its row, with nothing shown in it, so the caption names a row of the table
    assert ["Inputs and parameters", ["0", "0", "0"]] in _table(page)
    assert page.inner_text(".deps-caption") == "Inputs and parameters: none that x depends on"


class ParamChain(nn.Module):
    """w -> transpose -> mm. With the parameters hidden, transpose is hidden with w."""
    def forward(self, x, w):
        return torch.mm(x, w.transpose(0, 1))


def test_directly_skips_hidden_nodes_whatever_the_edge_options(open_viewer):
    p = open_viewer(GraphVisualizer(symbolic_trace(ParamChain())).to_html(title="deps"))
    p.check("#showParams")
    _pick(p, "w")
    p.uncheck("#showParams")                   # the pick and the transpose after it are hidden now
    sentence = "w depends on 0 nodes, 1 depends on it (1 directly), and 0 have no path to or from it."
    assert sentence in p.inner_text("#deps-info")
    p.uncheck("#simplifiedView")               # no option joins edges through hidden nodes any more
    p.uncheck("#mergeTransposeMatmul")
    assert p.evaluate("!_edgesSkipHiddenNodes()")
    info = p.inner_text("#deps-info")
    assert sentence in info
    assert "These counts leave out the 4 hidden nodes." in info
    p.close()


def test_a_row_that_leaves_the_table_takes_the_list_with_it(page):
    page.check("#showParams")
    _pick(page, "matmul")
    page.locator(".deps-table tr", has_text="Inputs and parameters").locator("td:nth-child(2) .deps-cell").click()
    assert page.inner_text(".deps-caption") == "Inputs and parameters: 5 that matmul depends on"
    page.uncheck("#showParams")
    assert "Inputs and parameters" not in [label for label, _ in _table(page)]
    assert page.inner_text(".deps-caption") == "Same operation as matmul (matmul): none that matmul depends on"


class ViewsAround(nn.Module):
    """relu -> view -> mm -> view -> sigmoid. The simplified view hides both views and draws relu -> mm and
    mm -> sigmoid."""
    def forward(self, x, w):
        y = torch.mm(torch.relu(x).view(4, 4), w)
        return torch.sigmoid(y.view(16))


def test_directly_means_no_shown_node_between(open_viewer):
    p = open_viewer(GraphVisualizer(symbolic_trace(ViewsAround())).to_html(title="deps"))
    _pick(p, "mm")
    assert p.evaluate("drawEdges.map(e => NODES[e.source].name + ' -> ' + NODES[e.target].name).sort()") == [
        "mm -> sigmoid", "relu -> mm"]
    assert ("mm depends on 1 node (1 directly), 1 depends on it (1 directly),"
            " and 0 have no path to or from it.") in p.inner_text("#deps-info")
    p.uncheck("#simplifiedView")               # the views are shown now, between mm and its neighbours
    assert ("mm depends on 2 nodes (1 directly), 2 depend on it (1 directly),"
            " and 0 have no path to or from it.") in p.inner_text("#deps-info")
    p.close()


class Chain(nn.Module):
    def forward(self, x):
        for _ in range(40):
            x = torch.relu(x)
        return x


def test_a_list_made_while_the_sidebar_was_hidden_fills_when_it_shows(open_viewer):
    chain = open_viewer(GraphVisualizer(symbolic_trace(Chain())).to_html(title="chain"))
    chain.evaluate("toggleSidebar(); focusNode(NODES.find(n => n.name === 'relu_39')); toggleSidebar()")
    assert chain.inner_text(".deps-caption") == "Same operation as relu_39 (relu): 39 that relu_39 depends on"
    assert chain.locator("#deps-list .search-row").count() > 5
    # a new list made while the sidebar is hidden opens at its top, wherever the last one was scrolled
    chain.evaluate("document.getElementById('deps-list').scrollTop = 300")
    assert chain.evaluate("document.getElementById('deps-list').scrollTop") == 300
    chain.evaluate("toggleSidebar(); focusNode(NODES.find(n => n.name === 'relu_35')); toggleSidebar()")
    assert chain.evaluate("document.getElementById('deps-list').scrollTop") == 0
    assert _list(chain)[0] == "relu"
    chain.close()


def test_d_and_the_checkbox_turn_the_view_off_and_on(page):
    _pick(page, "mm_2")
    page.keyboard.press("d")
    assert not page.is_checked("#showDeps")
    assert not page.is_visible("#deps-panel")
    assert _relations(page) is None
    page.keyboard.press("d")
    assert page.is_visible("#deps-panel")
    page.uncheck("#showDeps")
    assert not page.is_visible("#deps-panel")
    assert not _faded(page, "mm_1")
    page.check("#showDeps")
    assert page.inner_text(".deps-caption") == "Same operation as mm_2 (mm): 1 that mm_2 depends on"


def test_every_page_opens_with_the_view_on(page):
    page.uncheck("#showDeps")
    page.reload()                              # a browser may restore the box unchecked; the page does not
    assert page.is_checked("#showDeps")
    assert page.evaluate("showDeps") is True
    _pick(page, "mm_2")
    assert page.is_visible("#deps-panel")


def test_a_box_restored_unchecked_is_set_from_the_page_default(open_viewer):
    # stands in for a browser that restores the box unchecked, which a reload may or may not do
    html = GraphVisualizer(symbolic_trace(TwoBranches())).to_html(title="deps")
    unchecked = html.replace('id="showDeps" checked', 'id="showDeps"')
    assert unchecked != html
    p = open_viewer(unchecked)
    assert p.is_checked("#showDeps")
    p.close()


def test_every_wording_of_the_panel(page):
    summary = page.evaluate("""() => [[0, 0, 0, 0, 0], [1, 1, 1, 1, 0], [2, 2, 2, 0, 2], [1234, 5, 0, 12, 5]]
        .map(([u, d, n, du, dd]) => { const total = [], direct = [];
            total[DEP_UP] = u; total[DEP_DOWN] = d; total[DEP_NONE] = n; direct[DEP_UP] = du; direct[DEP_DOWN] = dd;
            return _depSummary("mm", total, direct); })""")
    assert summary == [
        "mm depends on 0 nodes, 0 depend on it, and 0 have no path to or from it.",
        "mm depends on 1 node (1 directly), 1 depends on it (0 directly), and 1 has no path to or from it.",
        "mm depends on 2 nodes (0 directly), 2 depend on it (2 directly), and 2 have no path to or from it.",
        "mm depends on 1,234 nodes (12 directly), 5 depend on it (5 directly), and 0 have no path to or from it."]
    assert page.evaluate("[1, 2, 1234].map(_depHiddenLine)") == [
        "These counts leave out the 1 hidden node.",
        "These counts leave out the 2 hidden nodes.",
        "These counts leave out the 1,234 hidden nodes."]
    captions = page.evaluate("""() => [DEP_UP, DEP_DOWN, DEP_NONE].flatMap(dir =>
        [0, 1, 2].map(count => _depCaption(0, dir, count, 'mm')))""")
    assert captions == [
        "Matrix (matmul, linear): none that mm depends on",
        "Matrix (matmul, linear): 1 that mm depends on",
        "Matrix (matmul, linear): 2 that mm depends on",
        "Matrix (matmul, linear): none that depend on mm",
        "Matrix (matmul, linear): 1 that depends on mm",
        "Matrix (matmul, linear): 2 that depend on mm",
        "Matrix (matmul, linear): none with no path to or from mm",
        "Matrix (matmul, linear): 1 with no path to or from mm",
        "Matrix (matmul, linear): 2 with no path to or from mm"]
    assert page.evaluate("_depRowLabel(KIND_INPUT)") == "Inputs and parameters"


class PastThePick(nn.Module):
    """relu -> clone -> sigmoid -> add, with relu -> add going past clone. The simplified view hides clone
    and draws relu -> sigmoid for the path through it."""
    def forward(self, x):
        a = torch.relu(x)
        return torch.sigmoid(torch.clone(a)) + a


def test_only_the_edges_through_the_pick_stay_bright(page, open_viewer):
    def drawn(p):
        """{drawn edge: whether it stays bright}."""
        return p.evaluate("""() => Object.fromEntries(drawEdges.map(e =>
            [NODES[e.source].name + ' -> ' + NODES[e.target].name, _onDepPath(e.source, e.target)]))""")
    _pick(page, "mm_2")
    assert drawn(page) == {"mm -> relu": True, "relu -> mm_2": True, "mm_2 -> add": True,
                           "add -> matmul": True, "mm_1 -> relu_1": False, "relu_1 -> add": False}
    p = open_viewer(GraphVisualizer(symbolic_trace(PastThePick())).to_html(title="deps"))
    p.uncheck("#simplifiedView")
    _pick(p, "clone")
    assert drawn(p) == {"relu -> clone": True, "clone -> sigmoid": True, "sigmoid -> add": True,
                        "relu -> add": False}
    # the pick, now hidden, lies on the path that relu -> sigmoid stands for, but not on relu -> add
    p.check("#simplifiedView")
    assert p.evaluate("selectedNode.name === 'clone' && !selectedNode._visible")
    assert drawn(p) == {"relu -> sigmoid": True, "sigmoid -> add": True, "relu -> add": False}
    p.close()


class NothingShown(nn.Module):
    """A graph of one node, the output, which the default view options hide."""
    def forward(self):
        return None


def test_a_graph_with_nothing_shown_clears_the_view(open_viewer):
    p = open_viewer(GraphVisualizer(symbolic_trace(TwoBranches())).to_html(
        title="deps", backward_source=symbolic_trace(NothingShown())))
    _pick(p, "mm_2")
    assert p.is_visible("#deps-panel")
    p.click('.graph-tab[data-graph="backward"]')
    assert p.evaluate("selectedNode === null && NODES.length > 0 && NODES.every(n => !n._visible)")
    assert not p.is_visible("#deps-panel")
    assert p.evaluate("depRel === null && depNear === null")
    p.close()


def test_the_legend_kinds_are_the_colours_visualizer_gives(page):
    from torch_graph.visualizer import _OP_CATEGORY_KEYWORDS, _semantic_op_color
    legend = page.evaluate("OP_KINDS")
    assert [c for c, _ in legend] == [color for _, color, _ in _OP_CATEGORY_KEYWORDS] + [_semantic_op_color("")]
    assert page.locator("#legend-kinds .legend-item").count() == len(legend)


def test_an_isolated_group_counts_as_hidden(page):
    page.evaluate("""() => { isolatedGroupNodes = new Set(['mm', 'relu', 'mm_2'].map(s => NODES.find(n => n.name === s).id));
        isolatedGroupKey = 'module:0'; layout(); focusNode(NODES.find(n => n.name === 'mm_2')); }""")
    info = page.inner_text("#deps-info")
    assert "mm_2 depends on 2 nodes (1 directly), 0 depend on it, and 0 have no path to or from it." in info
    assert "These counts leave out the 10 hidden nodes." in info


def test_the_fixed_words(page):
    _pick(page, "mm_2")
    assert page.text_content("#deps-info h3") == "Dependencies"     # the CSS shows it in capitals
    assert page.evaluate("[...document.querySelectorAll('.deps-table th')].map(th => th.innerText)") == [
        "Kind", "It depends on", "Depend on it", "Neither"]
    assert [t.strip() for t in page.locator(".deps-legend").all_inner_texts()] == [
        "Blue ring: the picked node depends on this node",
        "Dashed pink ring: this node depends on the picked node",
        "Without a search, the nodes with no path to or from the picked node are faded."]
    assert page.inner_text("label[for=showDeps]") == "Show dependencies of the picked node"
    assert "| D: dependencies |" in page.inner_text("#help")


def test_a_search_term_is_shown_as_typed(page):
    page.fill("#search", 'M"<b>')
    _pick(page, "mm_2")
    assert _table(page)[0][0] == 'Matches for "M"<b>"'
    assert page.inner_text(".deps-caption") == 'Matches for "M"<b>": none that mm_2 depends on'


def test_shift_d_turns_the_view_off_too(page):
    _pick(page, "mm_2")
    page.keyboard.press("Shift+D")
    assert not page.is_checked("#showDeps")
    assert page.locator("#deps-list .search-row").count() == 0     # a hidden list keeps no rows
    page.keyboard.press("d")
    assert page.is_checked("#showDeps")
