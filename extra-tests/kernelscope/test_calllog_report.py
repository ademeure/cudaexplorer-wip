"""scripts/calllog_report.py: a call log (serve/calllog.py) summarised by op, transport and
client, with outcomes, p50/p95 ms, refusal codes, calls per day and MCP sessions."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

REPORT = os.path.join(os.path.dirname(__file__), "..", "..", "studio", "kernelscope", "scripts", "calllog_report.py")


def _rec(day, op, transport, ms, outcome="ok", **kw):
    return dict({"time": f"{day}T10:00:00Z", "op": op, "transport": transport, "ms": ms,
                 "outcome": outcome, "actor": "agent:a"}, **kw)


def test_the_report_summarises_a_rotated_log(tmp_path):
    d = tmp_path / ".calllog"
    d.mkdir()
    old = [_rec("2026-10-13", "sassrun", "mcp", ms, tool="run", client="claude-code")
           for ms in (100, 200, 300, 400)]
    new = [_rec("2026-10-14", "sassrun", "mcp", 5000, "pending", tool="run",
                client="claude-code"),
           _rec("2026-10-14", "recompile", "ui", 1200, client="browser", actor="human:owner"),
           _rec("2026-10-14", "trace_list", "http", 3, "refused", code="unknown_key",
                client="curl"),
           _rec("2026-10-14", "initialize", "mcp", 1, client="claude-code")]
    (d / "calls-20261013T235959000000Z.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in old))
    odd = {"time": "2026-10-14T11:00:00Z", "op": ["trace_list"]}       # a field of the wrong type
    (d / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new + [odd]) + '{"torn')
    out = subprocess.run([sys.executable, REPORT, "--json", str(d)], capture_output=True,
                         text=True, timeout=60, check=True).stdout
    rep = json.loads(out)
    assert rep["calls"] == 8 and rep["skipped"] == 2 and rep["files"] == 2
    assert (rep["first"], rep["last"]) == ("2026-10-13T10:00:00Z", "2026-10-14T10:00:00Z")
    run = next(g for g in rep["by_op"]
               if (g["op"], g["transport"], g["client"]) == ("sassrun", "mcp", "claude-code"))
    assert run["calls"] == 5 and run["outcomes"] == {"ok": 4, "pending": 1}
    assert (run["p50_ms"], run["p95_ms"]) == (300, 5000)
    assert run["tools"] == {"run": 5}
    assert rep["refusals"] == [{"outcome": "refused", "code": "unknown_key", "op": "trace_list",
                                "transport": "http", "calls": 1}]
    assert rep["by_day"] == [
        {"day": "2026-10-13", "calls": 4, "transports": {"mcp": 4}},
        {"day": "2026-10-14", "calls": 4, "transports": {"http": 1, "mcp": 2, "ui": 1}}]
    assert rep["by_actor"] == [{"actor": "agent:a", "transport": "mcp", "calls": 6},
                               {"actor": "agent:a", "transport": "http", "calls": 1},
                               {"actor": "human:owner", "transport": "ui", "calls": 1}]
    assert rep["mcp_clients"] == [{"client": "claude-code", "actor": "agent:a", "sessions": 1}]
    text = subprocess.run([sys.executable, REPORT, str(d)], capture_output=True, text=True,
                          timeout=60, check=True).stdout
    assert "sassrun" in text and "claude-code" in text and "unknown_key" in text, text
    assert "2026-10-14" in text, text


def _report_module():
    spec = importlib.util.spec_from_file_location("calllog_report", REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_log_that_rotates_or_prunes_while_read_is_read_again(tmp_path, monkeypatch, capsys):
    mod = _report_module()
    d = tmp_path / ".calllog"
    d.mkdir()
    seg = d / "calls-20261013T000000000000Z.jsonl"
    seg.write_text(json.dumps(_rec("2026-10-13", "sassrun", "mcp", 5)) + "\n")
    live = d / "calls.jsonl"
    live.write_text("".join(json.dumps(_rec("2026-10-14", "ktime", "mcp", ms)) + "\n"
                            for ms in (1, 2)))
    real, moves = mod.read, []

    def read_while_the_serve_writes(files):
        if not moves:                            # a rotation lands between the listing and the read
            moves.append(True)
            live.rename(d / "calls-20261014T120000000000Z.jsonl")
            live.write_text(json.dumps(_rec("2026-10-14", "plan", "ui", 3)) + "\n")
        elif len(moves) == 1:                    # then a prune
            moves.append(True)
            seg.unlink()
        return real(files)

    monkeypatch.setattr(mod, "read", read_while_the_serve_writes)
    assert mod.main(["--json", str(d)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["calls"] == 3 and rep["files"] == 2, rep
