"""scripts/op_costs.py's guard on a scratch serve's environment: the harness drops every SASS_ and KBOX_MCP_ variable
it inherits, so a round whose config sets neither SASS_SCHED_DATA nor KBOX_MCP_OFFLINE would run on the shared
scheduler folder and the live KernelBox boundary. It refuses that unless the config says the live defaults are meant,
and it names what each serve will use."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "studio" / "kernelscope" / "scripts" / "op_costs.py"


@pytest.fixture
def oc():
    spec = importlib.util.spec_from_file_location("op_costs_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_serve_on_the_live_defaults_is_refused_unless_asked_for(oc, monkeypatch):
    # what a caller exports never reaches the serve, so it does not count
    monkeypatch.setenv("SASS_SCHED_DATA", "/exported/sched")
    monkeypatch.setenv("KBOX_MCP_OFFLINE", "1")
    assert not {"SASS_SCHED_DATA", "KBOX_MCP_OFFLINE"} & set(oc.serve_env({}, {}))
    with pytest.raises(oc.Stop, match=r"round r1's serve would use the live defaults.*config's \"env\""):
        oc.serve_setup({"env": {}}, {"tag": "r1"})
    # values the serve reads as unset (a blank folder) or as online ("0", "off", "no", "false", blank) count as unset
    for env in ({"KBOX_MCP_OFFLINE": "0"}, {"KBOX_MCP_OFFLINE": " Off "}, {"KBOX_MCP_OFFLINE": "no"},
                {"KBOX_MCP_OFFLINE": "false", "SASS_SCHED_DATA": "  "}, {"KBOX_MCP_OFFLINE": ""}):
        with pytest.raises(oc.Stop):
            oc.serve_setup({"env": env}, {"tag": "r1"})
    assert "live default" in oc.serve_setup({"env": {}, "live_defaults": True}, {"tag": "r1"})
    # either one set in the config's env or the round's lets the serve start, and the line says what it uses
    assert oc.serve_setup({"env": {"SASS_SCHED_DATA": "/s", "KBOX_MCP_OFFLINE": "1"}}, {"tag": "r1"}) == \
        "scheduler folder /s, KernelBox offline"
    assert oc.serve_setup({}, {"tag": "r1", "env": {"KBOX_MCP_OFFLINE": "1"}}) == \
        "scheduler folder ~/stall_data (the live default), KernelBox offline"
    assert oc.serve_setup({"env": {"SASS_SCHED_DATA": "/s"}}, {"tag": "r1"}) == \
        "scheduler folder /s, KernelBox the configured boundary (the live default)"
