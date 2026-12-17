"""serve/reply_columns.py: the SASS pane's column answers a phase A reply carries (docs/perf/EDIT_LOOP.md section 14).

The page keeps each answer under the key of the request it would send itself, so these tests hold the serve's side
to that request: the rows the pane reads (the hidden tail cut), the bodies it posts, and the ncu column's digest of
the rows as ncusource.js writes it. The page's side and the equality of each answer with the page's own request's
are checked in a browser by studio/kernelscope/scripts/check_edit_loop_page.py.
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from lineinfo_split.serve import listing_src, reply_columns
from lineinfo_split.serve.validate import Refusal

ROOT = Path(__file__).resolve().parents[2]
NCUSOURCE = ROOT / "studio" / "kernelscope" / "webui" / "ncusource.js"


def _rows(n=6):
    rows = [{"label": ".L_x_0"}]
    for i in range(n):
        rows.append({"idx": i, "addr": 16 * i, "ic": f"0x{i + 0xA0:x}", "sass": f"IADD3 R{i}, R1, 0x{i:x}, RZ ;"})
    return rows


def _flow(n=6):
    return {"rw": [[[], []] for _ in range(n)], "regs": [], "blocks": [[0, n]], "edges": [], "ctrl": [0] * n}


def _reply(rows, flow, key="fast_slice"):
    return {"ok": True, "name": "k", "arch": "sm_120a", "phase_a_stages": {"op_total_ms": 1},
            key: {"arch": "sm_120a", "functions": {"f": {"split_insns": rows, "flow": flow}}}}


@pytest.fixture
def ops(monkeypatch):
    seen = {}

    def op(name, answer):
        def fn(cfg, body):
            seen[name] = body
            return answer(body) if callable(answer) else answer
        return fn
    from lineinfo_split.serve import pipe_ops, profile_read_ops, sass_pane_ops
    monkeypatch.setattr(sass_pane_ops, "op_sass_pane", op("sass_pane", (200, {"ok": True, "n": 7})))
    monkeypatch.setattr(pipe_ops, "op_sass_pipe", op("sass_pipe", (200, {"ok": True, "head": True})))
    monkeypatch.setattr(profile_read_ops, "_op_profile_source",
                        op("profile_source", (200, {"ok": False, "code": "no_matching_profile"})))
    monkeypatch.delenv("KSCOPE_REPLY_COLUMNS", raising=False)
    return seen


ASK = {"function": "f", "sass_pane": True, "sass_pipe": {"head": 100, "mem_cycles": 30}, "profile_source": True}


def test_ask_shape():
    assert reply_columns.ask_error(None) is None
    assert reply_columns.ask_error(ASK) is None
    assert "object" in reply_columns.ask_error([1])
    assert "takes" in reply_columns.ask_error(dict(ASK, extra=1))
    assert "function" in reply_columns.ask_error({"sass_pane": True})
    assert "sass_pipe" in reply_columns.ask_error(dict(ASK, sass_pipe={"rows": [0, 1]}))


def test_answers_the_requests_the_pane_would_send(ops):
    rows, flow = _rows(), _flow()
    reply = _reply(rows, flow)
    reply_columns.attach(None, ASK, reply)
    L = listing_src.of_rows("k", "f", "sm_120a", 0, "phase_a", rows, flow)
    assert ops["sass_pane"] == listing_src.pane_body(L)
    # 6 rows under a head of 100: the head would cover the listing whole, so the whole answer is asked, as sassbank.js
    want = dict(listing_src.post_body(L), format="json", mem_cycles=30)
    assert ops["sass_pipe"] == want
    assert ops["profile_source"]["sass_sha256"] == reply_columns._identity_sha(rows)
    cols = reply["columns"]
    assert cols["function"] == "f" and cols["sass_pane"] == {"ok": True, "n": 7}
    # a refusal in words is an answer the ncu column reads (no_matching_profile), with the digest it answers for
    assert cols["profile_source"]["code"] == "no_matching_profile"
    assert cols["profile_source"]["sass_sha256"] == ops["profile_source"]["sass_sha256"]
    assert isinstance(reply["phase_a_stages"]["columns_ms"], float)


def test_head_when_the_listing_is_longer(ops):
    rows, flow = _rows(150), _flow(150)
    reply_columns.attach(None, ASK, _reply(rows, flow, key="fast_view"))
    assert ops["sass_pipe"]["head"] == 100


def test_a_failed_column_is_left_out(ops, monkeypatch):
    from lineinfo_split.serve import pipe_ops, sass_pane_ops

    def refuse(cfg, body):
        raise Refusal((400, {"ok": False}))
    monkeypatch.setattr(sass_pane_ops, "op_sass_pane", refuse)
    monkeypatch.setattr(pipe_ops, "op_sass_pipe", lambda cfg, body: (409, {"ok": False}))
    reply = _reply(_rows(), _flow())
    reply_columns.attach(None, ASK, reply)
    assert set(reply["columns"]) == {"function", "profile_source"}


def test_nothing_without_an_ask_a_view_or_the_switch(ops, monkeypatch):
    for ask, reply in ((None, _reply(_rows(), _flow())),
                       (dict(ASK, function="g"), _reply(_rows(), _flow())),
                       (ASK, dict(_reply(_rows(), _flow()), ok=False))):
        reply_columns.attach(None, ask, reply)
        assert "columns" not in reply
    monkeypatch.setenv("KSCOPE_REPLY_COLUMNS", "0")
    reply = _reply(_rows(), _flow())
    reply_columns.attach(None, ASK, reply)
    assert "columns" not in reply and not ops


def test_identity_digest_is_ncusource_s():
    rows = _rows() + [{"idx": 6, "addr": 0x10A0, "ic": "0X00ABCDEF", "sass": "EXIT ;"}]
    pairs = [[r["addr"], r["ic"][2:].lower().rjust(32, "0")] for r in rows if "label" not in r]
    want = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    assert reply_columns._identity_sha(rows) == want
    assert reply_columns._identity_sha([{"idx": 0, "ic": "0x1"}]) is None      # a row with no address: no digest
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the page's own identityOf is not run")
    js = ("const m = require(process.argv[1]); const c = require('crypto');"
          "const id = m.identityOf(JSON.parse(process.argv[2]));"
          "process.stdout.write(c.createHash('sha256').update(id).digest('hex'));")
    got = subprocess.run([node, "-e", js, str(NCUSOURCE), json.dumps(rows)], capture_output=True, text=True,
                         timeout=60, check=True).stdout
    assert got == want


def test_no_analyses_for_a_cuda_only_arch(ops, monkeypatch):
    from lineinfo_split.serve import validate
    monkeypatch.setattr(validate, "advanced_arch_refusal", lambda op, *archs: (409, {"ok": False}))
    reply = _reply(_rows(), _flow())
    reply_columns.attach(None, ASK, reply)
    assert "sass_pane" not in ops and "sass_pipe" not in ops
    assert set(reply["columns"]) == {"function", "profile_source"}
