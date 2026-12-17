import copy
import pytest
from torch_graph.ir_json import _all_nodes, _annotate_backward_users_by_name


@pytest.mark.parametrize(("section", "names"), [
    ({}, []),
    ({"placeholders": [{"name": "p1"}, {"name": "p2"}]}, ["p1", "p2"]),
    ({"nodes": [{"name": "n1"}, {"name": "n2"}]}, ["n1", "n2"]),
    ({"placeholders": [{"name": "ph"}], "nodes": [{"name": "n1"}]}, ["ph", "n1"]),
    ({"placeholders": [{"name": "p"}]}, ["p"]),
    ({"nodes": [{"name": "n"}]}, ["n"]),
    ({"placeholders": [{"name": "p"}], "nodes": []}, ["p"]),
])
def test_node_view_is_ordered_fresh_and_shallow(section, names):
    section = copy.deepcopy(section)
    before = copy.deepcopy(section)
    result = _all_nodes(section)
    assert [node["name"] for node in result] == names
    result.append({"name": "extra"})
    assert section == before
    # A fresh list must still expose the original dictionaries for annotation.
    if names:
        source = (section.get("placeholders") or section["nodes"])[0]
        assert result[0] is source
        result[0]["user_count"] = 99
        assert source["user_count"] == 99


@pytest.mark.parametrize(("forward", "backward", "expected"), [
    ([{"name": "mm_result"}], ["mm_result"], [{"name": "mm_result", "backward_users": ["mm_result"]}]),
    ([{"name": "primals_1"}], ["tangents_1"], [{"name": "primals_1"}]),
    ([{"name": "other"}], ["no_match_here"], [{"name": "other"}]),
    ([{"name": "x", "backward_users": ["x"]}], ["x"], [{"name": "x", "backward_users": ["x"]}]),
    ([{"name": "x", "backward_users": ["existing"]}], ["x"], [{"name": "x", "backward_users": ["existing", "x"]}]),
    ([{"name": "a"}, {"name": "b"}], ["a", "b"], [{"name": "a", "backward_users": ["a"]}, {"name": "b", "backward_users": ["b"]}]),
    ([{"name": "my_tangent_thing"}], ["my_tangent_thing"], [{"name": "my_tangent_thing"}]),
])
def test_backward_links(forward, backward, expected):
    forward = copy.deepcopy(forward)
    _annotate_backward_users_by_name(forward, [{"name": name} for name in backward])
    assert forward == expected
