"""Generated forwards free dead intermediates without weakening verification.

A generated forward() that binds every intermediate to a local and never
frees one costs, at run time, the sum of every tensor the graph produces —
tens of GB for a whole transformer layer.  ``free_dead_locals`` emits
``del`` at each local's last FX read, and ``record_locals_hook`` emits a
verification checkpoint immediately before it, so the verifier still sees
every intermediate — at its last use instead of after forward() returns.

The reference was cloned at PRODUCTION time
(``RecordingInterpreter.run_node``), so last-use comparison is if anything
closer to what was recorded.  These tests pin the three things that could
silently go wrong: values must actually be released (not just renamed),
values still needed must never be freed, and a corrupted intermediate that
gets freed early must still FAIL.
"""
import re
import subprocess
import sys
import weakref

import torch

from torch_graph.export import (capture_aten_graphs, export_aten_program,
                                export_graph_to_python)


class _Chain(torch.nn.Module):
    """Long chain of fresh tensors: every intermediate but the last is dead
    as soon as the next one is produced."""

    def forward(self, x):
        h = x
        for _ in range(16):
            h = torch.relu(h @ h + 1.0)
        return h.sum()


class _LongLived(torch.nn.Module):
    """``a`` is read once at the very start and once at the very end — a
    del plan that frees it at first use raises NameError."""

    def forward(self, x):
        a = x * 2.0
        h = a
        for _ in range(24):
            h = torch.relu(h + 1.0)
        return h + a


def _gen(module, example, **kw):
    torch.manual_seed(0)
    torch._dynamo.reset()
    _, capture = capture_aten_graphs(module, example, run_backward=False,
                                     record_real_tensors=True)
    assert len(capture.forward_graphs) == 1
    gm = capture.forward_graphs[0].graph_module
    code = export_graph_to_python(gm, fn_name="forward",
                                  named_intermediates=False, **kw)
    ns = {"torch": torch, "aten": torch.ops.aten}  # the artifact prelude's shorthand
    exec(compile(code, "<gen>", "exec"), ns)  # noqa: S102 - generated code is the unit under test
    return code, ns, capture


def test_dead_intermediates_are_released_before_forward_returns():
    code, ns, capture = _gen(_Chain(), torch.randn(32, 32),
                             record_locals_hook=True, free_dead_locals=True)
    assert re.search(r"^    del \w+", code, re.M), code[:2000]

    refs: dict[str, weakref.ref] = {}
    alive_at_end: dict[str, bool] = {}

    def rec(loc, names=None):
        if names is None:
            for k, wr in refs.items():
                alive_at_end[k] = wr() is not None
            return
        for n in names:
            v = loc.get(n)
            if isinstance(v, torch.Tensor):
                refs[n] = weakref.ref(v)

    ns["_tg_record"] = rec
    inputs = capture.forward_real_inputs
    out = ns["forward"](*inputs)
    assert isinstance(out, (tuple, torch.Tensor))

    assert refs, "no checkpoint ever fired — del batches were not emitted"
    still_alive = [k for k, v in alive_at_end.items() if v]
    assert alive_at_end, "final flush never ran"
    # This is the whole point: the tensors handed over at a checkpoint are
    # gone by the time forward() returns, so peak memory is the live set.
    assert not still_alive, (
        f"{len(still_alive)}/{len(alive_at_end)} freed locals were still "
        f"alive at the end: {still_alive[:8]}")
    # ...and freed near their last use, not all in one batch before `return`:
    # most of the body's intermediates must be covered by a `del`.
    assigns = len(re.findall(r"^    \w+(?:\s*:\s*'[^']*')?\s*=\s", code, re.M))
    freed = sum(len(m.split(",")) for m in
                re.findall(r"^    del (.+)$", code, re.M))
    assert freed >= assigns // 2, (
        f"only {freed} of {assigns} locals are freed — the del plan is not "
        f"tracking last use")


def test_values_read_later_are_never_freed():
    x = torch.randn(16, 16)
    code, ns, capture = _gen(_LongLived(), x, free_dead_locals=True)
    assert re.search(r"^    del \w+", code, re.M)
    # No hook armed: a standalone consumer still runs the dels.
    got = ns["forward"](*capture.forward_real_inputs)
    got = got[0] if isinstance(got, tuple) else got
    with torch.no_grad():
        want = _LongLived()(x)
    assert torch.equal(got, want)


def test_harness_reports_every_intermediate_with_dels(tmp_path):
    torch.manual_seed(0)
    torch._dynamo.reset()
    _, capture = capture_aten_graphs(_Chain(), torch.randn(32, 32),
                                     run_backward=False,
                                     record_real_tensors=True)
    py = tmp_path / "chain.py"
    export_aten_program(capture, str(py), skip_weight_stubs=False)
    src = py.read_text()
    assert re.search(r"^    del \w+", src, re.M), "no dels in the artifact"
    assert "StreamVerifier" in src

    r = subprocess.run([sys.executable, str(py), "--cpu"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    m = re.search(r"Forward intermediates: (\d+)/(\d+) match, (\d+) missing",
                  r.stdout)
    assert m, r.stdout
    ok, total, missing = (int(g) for g in m.groups())
    assert ok == total and total > 0 and missing == 0, r.stdout


def test_ambiguous_local_is_reported_missing_not_matched():
    """Two recorded keys sharing one generated local must FAIL, not pass.

    Name derivation seeds its used-name set with every node name so this
    cannot arise, but if it ever did, resolving both keys against whatever
    the local holds would report a match for an intermediate that was never
    checked — the one outcome that makes "0 missing" a lie.
    """
    from torch_graph._tensor_compare import StreamVerifier

    good, bad = torch.ones(4), torch.zeros(4)
    ref = {"a": good.clone(), "b": bad.clone(), "c": good.clone()}
    # 'a' and 'b' both land on the local 'shared'; 'c' is unambiguous
    v = StreamVerifier(ref, {"a": "shared", "b": "shared", "c": "c"},
                       atol=0.0, rtol=0.0)
    v({"shared": good, "c": good}, None)
    assert v.total == 1 and v.ok == 1        # only 'c' was resolvable
    assert v.missing == 2                    # 'a' and 'b' stay pending
    assert v.pending == {"a", "b"}


def test_release_recordings_frees_what_del_cannot():
    """`del capture` does not free the recordings.

    dynamo/aot keep the compiled artifacts past torch._dynamo.reset(), and
    both the fw_compiler and the boxed recording runner close over the
    capture — measured on a DSV4-Flash Block, 1 AtenCapture and 10 AtenGraph
    stayed reachable through `_make_recording_runner.<locals>._recording`,
    pinning 13.2 GB.  release_recordings() drops the tensors explicitly.
    """
    import gc

    torch.manual_seed(0)
    torch._dynamo.reset()
    _, capture = capture_aten_graphs(_Chain(), torch.randn(128, 128),
                                     run_backward=False,
                                     record_real_tensors=True)
    recorded = capture.forward_intermediates
    assert recorded and len(recorded) > 5
    wrs = [weakref.ref(t) for t in recorded.values()
           if isinstance(t, torch.Tensor)]
    assert len(wrs) > 5
    del recorded

    freed = capture.release_recordings()
    assert freed > 0
    assert capture.forward_intermediates is None
    assert capture.forward_real_inputs is None
    assert capture.per_frag_fw_intermediates == []
    # the graphs themselves must survive — only the recordings go
    assert capture.forward_graphs

    gc.collect()
    alive = [w for w in wrs if w() is not None]
    assert not alive, f"{len(alive)}/{len(wrs)} recorded tensors still alive"


def test_corrupting_an_early_freed_intermediate_still_fails(tmp_path):
    """A value freed at its last use is still verified there.

    Revert probe for the streaming redesign: pick a name the generated code
    actually ``del``s, corrupt it AT PRODUCTION, and the harness must fail.
    (Corrupting it *after* its last read would be unobservable by
    construction — it has no remaining reader and no reference survives.)
    """
    torch.manual_seed(0)
    torch._dynamo.reset()
    _, capture = capture_aten_graphs(_Chain(), torch.randn(32, 32),
                                     run_backward=False,
                                     record_real_tensors=True)
    py = tmp_path / "chain.py"
    export_aten_program(capture, str(py), skip_weight_stubs=False)
    lines = py.read_text().splitlines()

    freed = []
    for ln in lines:
        m = re.match(r"^    del (.+)$", ln)
        if m:
            freed += [n.strip() for n in m.group(1).split(",")]
    assert freed, "nothing was freed — this probe would be vacuous"

    target = None
    for i, ln in enumerate(lines):
        m = re.match(r"^    (\w+)(?:\s*:\s*'[^']*')?\s*=\s(?:torch\.ops\.)?aten\.", ln)
        if m and m.group(1) in freed:
            target = (i, m.group(1))
            break
    assert target, "no freed intermediate had a plain aten assignment"
    i, name = target
    lines.insert(i + 1, f"    {name} = {name} + 1.0  # injected corruption")
    py.write_text("\n".join(lines) + "\n")

    r = subprocess.run([sys.executable, str(py), "--cpu"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode != 0, f"corruption of {name} verified as PASS:\n{r.stdout}"
    assert "FAIL" in r.stdout, r.stdout
    # Corrupting at production also perturbs the outputs, so a nonzero exit
    # alone proves nothing. Require a real intermediate mismatch.
    m = re.search(r"Forward intermediates: (\d+)/(\d+) match", r.stdout)
    assert m, r.stdout
    ok, total = int(m.group(1)), int(m.group(2))
    assert ok < total, (
        f"outputs failed but StreamVerifier reported every intermediate as "
        f"matching ({ok}/{total}) — the freed value {name} was not checked:\n"
        f"{r.stdout}")
