"""KernelBox starts each GPU call as a SYNC call, whose reply may carry about 1.9 MiB inline, where a
spawned call's caps at 8 KiB (kernelbox._gpu_client._start_call, kernelbox.result_spill._limits).
Offline: the starter, the Modal Function and the FunctionCalls are doubles, and no test makes an RPC.

The release's warm run also asks for a zlib-packed reply (``accept_zlib``), which only a spawned
call's reply can need; the tests below check that the two keywords fall back together when an older
GPU app refuses one of them."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import modal
import pytest

from kernelbox import _gpu_client as gc
from kernelbox import _modal_committer as committer
from kernelbox import result_spill as rs

ITEM = {"plan": {"steps": [{"kernel": 0, "params": []}]}, "outputs": ["float32;n=16"],
        "cubins": ["AA=="], "func_names": ["k"]}
OK = json.dumps({"ok": True, "timings": {}})


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The task store at tmp_path, mounted, with a reload hook that does nothing."""
    monkeypatch.setenv("KBOX_ONE_OFF_FILE_ROOT", str(tmp_path))
    monkeypatch.setattr(gc, "_result_ref_reload_hook", lambda: None)
    return tmp_path


class _FakeFunction:
    """Stands in for modal.Function (patched in by ``_sync_path``), so _start_call takes its SYNC
    path for it."""


def _sync_path(monkeypatch, started: list, get=None):
    """SYNC calls through a starter that records (args, keywords) and gives fc-sync-<n>, with a
    fresh router-wide latch."""
    monkeypatch.setattr(gc, "_ModalFunction", _FakeFunction)
    monkeypatch.setattr(gc, "_SPAWN_ONLY_UNTIL", [0.0])
    monkeypatch.setattr(gc, "_SYNC_STARTER", [
        lambda fn, args, kw: started.append((args, kw)) or f"fc-sync-{len(started)}"])
    monkeypatch.setattr(gc.modal.FunctionCall, "from_id", staticmethod(
        lambda call_id: SimpleNamespace(hydrate=lambda: SimpleNamespace(object_id=call_id,
                                                                        get=get))))


def _trusted_route(monkeypatch, spawn):
    """TrustedGpu.run_batch of a GPU app of the router's own deploy, whose method is ``spawn``."""
    monkeypatch.setattr(gc, "_wait_gpu_app", lambda context: None)
    monkeypatch.setattr(gc.gpu_app_state, "own_build_ready", lambda: True)
    monkeypatch.setattr(gc, "_posture_cls",
                        lambda *a, **k: (lambda: SimpleNamespace(run_batch=spawn)))


def _binding_error(name: str, data_format: str):
    """What Modal raises at get() when the GPU app's method takes no keyword ``name``: the
    TypeError itself under pickle, a RemoteError of its repr under cbor."""
    from modal.exception import RemoteError
    binding = TypeError(f"TrustedGpu.run_batch() got an unexpected keyword argument '{name}'")
    return binding if data_format == "pickle" else RemoteError(repr(binding))


# ── result_spill: the budget a call carries chooses its cap ─────────────────


@pytest.mark.parametrize("budget, limits", [
    (None, (7600, 8192)), (1000, (1000, 8192)), (8192, (8192, 8192)),
    (True, (7600, 8192)), (-5, (7600, 8192)), ("9000", (7600, 8192)),
    (rs.SYNC_SPILL_BUDGET_BYTES, (rs.SYNC_SPILL_BUDGET_BYTES, rs.SYNC_INLINE_MAX_BYTES)),
    (10 ** 9, (rs.SYNC_SPILL_BUDGET_BYTES, rs.SYNC_INLINE_MAX_BYTES)),
])
def test_a_budget_chooses_its_calls_cap(budget, limits):
    """Only a budget past 8 KiB, which the router sends with a SYNC call alone, lifts the cap to
    a SYNC call's 2 MiB, and never past the margin below it."""
    assert rs._limits(budget) == limits


def test_the_default_budget_stays_under_a_spawned_calls_cap(monkeypatch):
    """KBOX_RESULT_SPILL_BYTES past 8 KiB never makes a spawned call's reply a SYNC call's."""
    monkeypatch.setattr(rs, "SPILL_BUDGET_BYTES", 50_000)
    assert rs._limits(None) == (8192, 8192)


def test_a_sync_calls_budget_keeps_a_megabyte_inline_and_writes_nothing(root):
    """A 1 MB reply stays inline under a SYNC call's budget, and nothing is written. Past the
    budget the spill works as for a spawned call, largest first, and its reply fits the 2 MiB cap."""
    budget = rs.SYNC_SPILL_BUDGET_BYTES
    big = json.dumps({"ok": True, "data": "m" * 1_000_000})
    assert not rs.would_spill([big], budget=budget)
    assert rs.spill_results([big], budget=budget) == [big]
    assert not (root / "returns").exists() or not list((root / "returns").iterdir())
    huge = json.dumps({"ok": True, "data": "h" * budget})
    assert rs.would_spill([huge, big], budget=budget)
    out = rs.spill_results([huge, big], budget=budget)
    assert rs.parse_ref(out[0]) and out[1] == big
    assert rs._serialized_size(out) <= rs.SYNC_INLINE_MAX_BYTES
    assert rs.resolve_results(out) == [huge, big]


def test_a_sync_replys_spill_mark_is_judged_by_its_own_cap(root):
    """A SYNC reply that spilled one string and keeps 50 KB inline is past 8 KiB, so its warm
    spill's end mark fits only under the call's own cap; under the 8 KiB cap it would go
    unmarked, and the router would count the spill's commit as Modal's return."""
    budget = rs.SYNC_SPILL_BUDGET_BYTES
    out = rs.spill_results(["h" * (budget + 10), "s" * 50_000], budget=budget)
    assert rs.parse_ref(out[0]) and out[1] == "s" * 50_000
    assert rs.mark_spill_end(out, 150.0) == out
    split = {"hold_s": 0.0, "write_s": 0.5, "commit_s": 1.0}
    marked = rs.mark_spill_end(out, 150.0, split=split, cap=rs.SYNC_INLINE_MAX_BYTES)
    assert rs.spill_end_epoch(marked) == 150.0 and rs.spill_split(marked) == split


def test_a_warm_reply_within_a_sync_budget_leaves_as_it_is_even_when_zlib_is_accepted(root):
    """A warm run's 50 KB reply is past a spawned call's budget, so a spawned call packs it
    (inline_zlib); under a SYNC call's budget it leaves as the plain list, with no spill and no
    commit (the hold release reads no committer when none was made)."""
    reply = [json.dumps({"ok": True, "data": "z" * 50_000}), OK]
    packed = committer._spill_reply(reply, accept_zlib=True)
    assert isinstance(packed, dict) and packed["kind"] == rs.INLINE_KIND
    assert rs.unpack_inline_zlib(packed) == reply
    assert committer._spill_reply(reply, budget=rs.SYNC_SPILL_BUDGET_BYTES,
                                  accept_zlib=True) == reply
    assert not (root / "returns").exists() or not list((root / "returns").iterdir())


# ── _gpu_client: the SYNC start and its fallbacks ─────────────────────────────


def test_a_sync_call_carries_the_reply_budget_and_a_spawn_none(monkeypatch):
    """The budget goes exactly with a SYNC call, so a container never returns past the cap of the
    call it serves; without the private method the call is spawned, as before."""
    started, spawned = [], []

    class Fn(_FakeFunction):
        def spawn(self, *args, **kw):
            spawned.append((args, kw))
            return "spawned"
    _sync_path(monkeypatch, started)
    fc = gc._start_call(Fn(), ("p",), {"start_by": 1.0}, sync=True)
    assert fc.object_id == "fc-sync-1" and not spawned
    assert started == [(("p",), {"start_by": 1.0, "reply_budget": rs.SYNC_SPILL_BUDGET_BYTES})]
    assert gc._start_call(Fn(), ("p",), {"start_by": 1.0}, sync=False) == "spawned"
    monkeypatch.setattr(gc, "_SYNC_STARTER", [None])      # a client without the private method
    assert gc._start_call(Fn(), ("p", "vol"), {}, sync=True) == "spawned"
    assert spawned == [(("p",), {"start_by": 1.0}), (("p", "vol"), {})] and len(started) == 1


def test_a_warm_run_starts_as_a_sync_call_with_both_new_keywords(monkeypatch):
    """TrustedGpu.run_batch of the router's own build: one SYNC call that asks for a packed reply
    before it names its budget, so a GPU app older than both refuses accept_zlib first."""
    started = []
    _sync_path(monkeypatch, started, get=lambda timeout=None: [OK])

    class Fn(_FakeFunction):
        def spawn(self, *args, **kw):
            raise AssertionError("a SYNC call was expected")
    _trusted_route(monkeypatch, Fn())
    out = gc.run_batch_on_modal_gpu([ITEM], posture="trusted", gpu_type="H100", timeout=100)
    assert out[0]["ok"] is True
    assert [list(kw) for _args, kw in started] == [
        ["start_by", "spawned_at", "accept_zlib", "reply_budget"]]


@pytest.mark.parametrize("data_format", ["pickle", "cbor"])
def test_an_older_gpu_app_that_refuses_the_budget_gets_the_call_again_as_a_spawn(
        monkeypatch, capsys, data_format):
    """A GPU app that takes start_by and accept_zlib but refuses reply_budget at the binding gets
    the call once more, spawned, with its deadline and the packed reply it can still send. The
    latch holds, so the next dispatch is spawned at once."""
    started, spawned = [], []

    def refuse(timeout=None):
        raise _binding_error("reply_budget", data_format)
    _sync_path(monkeypatch, started, get=refuse)

    class Fn(_FakeFunction):
        def spawn(self, payloads, *a, **kw):
            spawned.append(kw)
            return SimpleNamespace(object_id="fc-spawn", get=lambda timeout=None: [OK])
    _trusted_route(monkeypatch, Fn())
    for _ in range(2):
        out = gc.run_batch_on_modal_gpu([ITEM], posture="trusted", gpu_type="H100", timeout=100)
        assert out[0]["ok"] is True
    assert [set(kw) for _args, kw in started] == [
        {"start_by", "spawned_at", "accept_zlib", "reply_budget"}]
    assert [set(kw) for kw in spawned] == [{"start_by", "spawned_at", "accept_zlib"}] * 2
    assert "sent again as a spawned call, with its deadline" in capsys.readouterr().err


def test_a_refused_budget_spawns_the_routers_calls_only_for_a_while(monkeypatch, capsys):
    """One refusal during a rollback latched spawn for the router's whole life, so every later GPU
    call lost the SYNC reply path until the router restarted, even once the new build served again."""
    started, spawned, shift = [], [], [0.0]

    def get(timeout=None):
        if len(started) == 1:
            raise _binding_error("reply_budget", "pickle")
        return [OK]
    _sync_path(monkeypatch, started, get=get)
    from module_clock import Clock
    real = gc.time.monotonic
    monkeypatch.setattr(gc, "time", Clock(monotonic=lambda: real() + shift[0]))

    class Fn(_FakeFunction):
        def spawn(self, payloads, *a, **kw):
            spawned.append(kw)
            return SimpleNamespace(object_id="fc-spawn", get=lambda timeout=None: [OK])
    _trusted_route(monkeypatch, Fn())
    run = lambda: gc.run_batch_on_modal_gpu([ITEM], posture="trusted", gpu_type="H100", timeout=100)
    assert run()[0]["ok"] and run()[0]["ok"]                    # refused, sent again spawned; then spawned
    assert len(started) == 1 and len(spawned) == 2
    shift[0] = 3600.0                                           # the rollback is long over
    assert run()[0]["ok"]
    assert len(started) == 2 and len(spawned) == 2              # a SYNC call again
    assert "router spawns its GPU calls for the next" in capsys.readouterr().err


@pytest.mark.parametrize("data_format", ["pickle", "cbor"])
def test_a_gpu_app_older_than_packed_replies_is_spawned_without_either_keyword(
        monkeypatch, capsys, data_format):
    """A GPU app that refuses accept_zlib predates reply_budget too: the call goes again spawned,
    with its deadline and neither keyword, and later calls are spawned (each asks for a packed
    reply once, as before SYNC calls)."""
    started, spawned = [], []

    def refuse(timeout=None):
        raise _binding_error("accept_zlib", data_format)
    _sync_path(monkeypatch, started, get=refuse)

    class Fn(_FakeFunction):
        def spawn(self, payloads, *a, **kw):
            spawned.append(kw)
            get = ((lambda timeout=None: [OK]) if "accept_zlib" not in kw else refuse)
            return SimpleNamespace(object_id=f"fc-spawn-{len(spawned)}", get=get)
    _trusted_route(monkeypatch, Fn())
    for _ in range(2):
        out = gc.run_batch_on_modal_gpu([ITEM], posture="trusted", gpu_type="H100", timeout=100)
        assert out[0]["ok"] is True
    assert len(started) == 1 and gc._spawn_only()
    deadline, packed = {"start_by", "spawned_at"}, {"start_by", "spawned_at", "accept_zlib"}
    assert [set(kw) for kw in spawned] == [deadline, packed, deadline]
    assert "takes no accept_zlib" in capsys.readouterr().err


def test_a_starter_that_fails_like_a_changed_client_spawns_from_then_on(monkeypatch, capsys):
    started, spawned = [], []

    def broken(fn, args, kw):
        started.append(kw)
        raise AttributeError("'_Function' object has no attribute '_call_function_nowait'")
    _sync_path(monkeypatch, started)
    monkeypatch.setattr(gc, "_SYNC_STARTER", [broken])

    class Fn(_FakeFunction):
        def spawn(self, *args, **kw):
            spawned.append(kw)
            return "spawned"
    assert gc._start_call(Fn(), ("p",), {"start_by": 1.0}, sync=True) == "spawned"
    assert gc._start_call(Fn(), ("p",), {"start_by": 2.0}, sync=True) == "spawned"
    assert len(started) == 1 and spawned == [{"start_by": 1.0}, {"start_by": 2.0}]
    assert "spawns its GPU calls from now on" in capsys.readouterr().err


def test_the_starter_translates_the_function_but_not_the_arguments():
    """spawn translates no input (synchronizer.no_input_translation), so the SYNC starter must
    not either: the harness's modal.Volume reaches the container as the blocking Volume, whose
    commit() it calls without awaiting. The stand-in Function records what the starter hands
    Modal's private call."""
    seen = {}

    class Fn:
        async def hydrate(self):
            seen["hydrated"] = True

        async def _call_function_nowait(self, args, kwargs, invocation_type):
            seen.update(args=args, kwargs=kwargs, invocation_type=invocation_type)
            return SimpleNamespace(function_call_id="fc-sync")
    volume = modal.Volume.from_name("kbox-test-never-created")     # lazy: no RPC
    start = gc._look_up_sync_starter()
    assert start(Fn(), (["{}"], volume), {"reply_budget": 5}) == "fc-sync"
    assert seen["hydrated"] and seen["args"][1] is volume and type(volume) is modal.Volume
    assert seen["kwargs"] == {"reply_budget": 5}
    from modal_proto import api_pb2
    assert seen["invocation_type"] == api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC


def test_the_starter_hands_modal_its_own_function_object(monkeypatch):
    """The Function itself is translated to Modal's _Function, whose hydrate and
    _call_function_nowait are coroutines; a blocking modal.Function there would break every SYNC
    call. Both are stubbed on the class, and from_name is lazy."""
    from modal._functions import _Function
    seen = {}

    async def hydrate(self, client=None):
        seen["hydrated"] = type(self)
        return self

    async def call(self, args, kwargs, function_call_invocation_type, from_spawn_map=False):
        seen["called"] = type(self)
        return SimpleNamespace(function_call_id="fc-sync")
    monkeypatch.setattr(_Function, "hydrate", hydrate)
    monkeypatch.setattr(_Function, "_call_function_nowait", call)
    fn = modal.Function.from_name("kbox-test-never-deployed", "f")     # lazy: no RPC
    assert gc._look_up_sync_starter()(fn, (["{}"],), {}) == "fc-sync"
    assert seen == {"hydrated": _Function, "called": _Function}


@pytest.mark.parametrize("error", ["InternalFailure", "OutputExpiredError"])
def test_a_lost_reply_fails_in_words(error):
    """Modal's "Server has lost track of input", or an output that expired (a message-less
    OutputExpiredError, Modal's own TimeoutError), is a failure that says the result was lost,
    never an empty success or another wait."""
    from modal import exception

    def lost(timeout=None):
        raise (exception.InternalFailure("Server has lost track of input")
               if error == "InternalFailure" else exception.OutputExpiredError())
    with pytest.raises(RuntimeError, match="Modal lost GPU call fc-lost or its reply .*no result "
                                           "came back"):
        gc._get_modal_call_with_progress(SimpleNamespace(object_id="fc-lost", get=lost),
                                         context="t", timeout=10)


def test_this_modal_client_has_the_private_call_the_sync_starter_uses():
    """The pinned Modal client has it. A client without it makes the router spawn, and the
    deploy warns (kernelbox.deploy._check_sync_calls)."""
    assert gc._look_up_sync_starter() is not None


def test_every_gpu_method_takes_the_reply_budget():
    tree = ast.parse(Path(gc.__file__).with_name("modal_sandbox.py").read_text())
    methods = {f"{c.name}.{f.name}": [a.arg for a in f.args.args + f.args.kwonlyargs]
               for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
               for f in c.body
               if isinstance(f, ast.FunctionDef) and f.name in ("run_batch", "profile_batch")}
    assert set(methods) >= {"OneOffGpuEvaluator.run_batch", "OneOffGpuEvaluator.profile_batch",
                            "HarnessGpuEvaluator.run_batch", "TrustedGpu.run_batch",
                            "TrustedGpu.profile_batch"}
    assert all("reply_budget" in args for args in methods.values()), methods


def test_every_gpu_method_hands_its_reply_budget_to_the_spill():
    """A method that took reply_budget but spilled under the default budget would spill a SYNC
    reply past 7,600 bytes and lose the gain, so every spill a GPU method makes names the budget."""
    tree = ast.parse(Path(gc.__file__).with_name("modal_sandbox.py").read_text())
    spills = {}
    for c in ast.walk(tree):
        if not isinstance(c, ast.ClassDef):
            continue
        for f in c.body:
            if isinstance(f, ast.FunctionDef) and f.name in ("run_batch", "profile_batch"):
                for call in ast.walk(f):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                            and call.func.id in ("spill_results", "_spill_reply")):
                        budget = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
                        spills.setdefault(f"{c.name}.{f.name}", []).append(budget.get("budget"))
    assert set(spills) >= {"OneOffGpuEvaluator.run_batch", "OneOffGpuEvaluator.profile_batch",
                           "HarnessGpuEvaluator.run_batch", "TrustedGpu.run_batch",
                           "TrustedGpu.profile_batch"}, spills
    assert all(b == ["reply_budget"] * len(b) for b in spills.values()), spills
