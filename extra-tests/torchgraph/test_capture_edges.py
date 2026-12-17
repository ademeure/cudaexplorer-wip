#!/usr/bin/env python3
"""Pinning tests for seven edge cases of the capture cache:

1. HIGH  install_from_file buffer gate: export_aten_program now writes the
         .meta mutation-layout sidecar, and install_from_file gained
         num_mutations=/mutated_buffers= escape-hatch kwargs.
2. MED   dynamic variant keys: int 0/1 always value-keyed; ints BAKED by
         dynamo (control flow) get value-keyed post-capture (guard
         refinement) so replay never serves the wrong branch.
3. MED   guard_spec participates in the cache FILENAME (digest), so distinct
         guard variants no longer clobber one file (cross-process ping-pong);
         _variant_legacy_suffix now has a real purpose.
4. MED   objects are keyed by stable content spec, not address-bearing
         default repr(); unspecable objects bypass capture (warn + eager);
         NaN canonicalized.
5. MED   a .py without a valid .meta is moved aside (.py.orphaned) before
         recapture — user files are never destroyed in place.
6. LOW   older caches (no guard/source-hash fields) are invalidated
         once with a LOUD (non-verbose-gated) log line.
7. LOW   _model_forward_source_hash documents its best-effort forward-body
         scope (helper edits don't invalidate).

All tests are CPU-only.
"""

import importlib
import json
import logging
import math
import os
import sys
import textwrap

import pytest

import torch
import torch.nn as nn

import torch_graph.auto_install as ai
import torch_graph._ai_keys as _ai_keys
from torch_graph.export import capture_aten_graphs, export_aten_program

@pytest.fixture(autouse=True)
def _isolated_auto_install(tmp_path, capture_state):
    ai._config = ai.AutoInstallConfig(cache_dir=str(tmp_path / "cache"), verbose=False,
        force_recapture=False, verify_steps=0, capture_optimizer=False, replay_optimizer=False)
    ai.patch()

def _cache_pys(tmp_path, prefix=""):
    cache = tmp_path / "cache"
    if not cache.exists():
        return []
    return sorted(
        f for f in os.listdir(cache)
        if f.endswith(".py") and f.startswith(prefix)
    )

class BufModel(nn.Module):
    """Linear + read-only buffer (causal-mask/RoPE-cache shape of model)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("mask", torch.ones(4))

    def forward(self, x):
        return (self.lin(x) * self.mask).sum()

class TestInstallFromFileBufferGate:

    def _export(self, tmp_path, model):
        out, cap = capture_aten_graphs(model, torch.randn(2, 4))
        p = tmp_path / "manual_export.py"
        export_aten_program(cap, str(p), include_test_harness=False,
                            skip_weight_stubs=False)
        return p

    def test_export_writes_meta_sidecar(self, tmp_path):
        p = self._export(tmp_path, BufModel())
        meta_path = p.with_suffix(".meta")
        assert meta_path.exists(), "export_aten_program must write .meta"
        meta = json.loads(meta_path.read_text())
        assert meta["num_mutations"] == 0
        assert meta["mutated_buffers"] == []
        assert "mask" in meta["primal_names"]
        assert meta["exported_by"] == "export_aten_program"

    def test_manual_roundtrip_readonly_buffer(self, tmp_path):
        """The documented capture → export → install_from_file workflow."""
        m = BufModel()
        p = self._export(tmp_path, m)
        m2 = BufModel()
        m2.load_state_dict(m.state_dict())
        ai.install_from_file(m2, p, validate=False)
        x = torch.randn(3, 4)
        expected = (m.lin(x) * m.mask).sum()
        assert torch.allclose(m2(x), expected)

    def test_no_layout_raises_for_buffer_models(self, tmp_path):
        m = BufModel()
        p = self._export(tmp_path, m)
        p.with_suffix(".meta").unlink()
        m2 = BufModel()
        with pytest.raises(RuntimeError, match="mutation layout"):
            ai.install_from_file(m2, p, validate=False)

    def test_escape_hatch_kwargs(self, tmp_path):
        m = BufModel()
        p = self._export(tmp_path, m)
        p.with_suffix(".meta").unlink()
        m2 = BufModel()
        m2.load_state_dict(m.state_dict())
        ai.install_from_file(m2, p, validate=False, num_mutations=0)
        x = torch.randn(3, 4)
        assert torch.allclose(m2(x), (m.lin(x) * m.mask).sum())

    def test_no_buffers_no_meta_still_works(self, tmp_path):
        class Plain(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(x).sum()

        m = Plain()
        p = self._export(tmp_path, m)
        p.with_suffix(".meta").unlink()
        m2 = Plain()
        m2.load_state_dict(m.state_dict())
        ai.install_from_file(m2, p, validate=False)  # warns, no raise
        x = torch.randn(3, 4)
        assert torch.allclose(m2(x), m.lin(x).sum())

    def test_export_meta_mutated_buffers_batchnorm(self, tmp_path):
        class BN(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(4)
                self.lin = nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(self.bn(x)).sum()

        m = BN()
        m.train()
        out, cap = capture_aten_graphs(m, torch.randn(8, 4))
        p = tmp_path / "bn_export.py"
        export_aten_program(cap, str(p), include_test_harness=False,
                            skip_weight_stubs=False)
        meta = json.loads(p.with_suffix(".meta").read_text())
        assert meta["num_mutations"] > 0
        assert len(meta["mutated_buffers"]) == meta["num_mutations"]
        buffer_names = {n for n, _ in m.named_buffers()}
        assert set(meta["mutated_buffers"]) <= buffer_names

class BranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x, n):
        y = self.lin(x)
        return y.sum() + 100 if n == 0 else y.sum() - 100

class TestBakedIntDispatch:

    def test_int_zero_one_always_value_keyed(self):
        x = torch.randn(2, 4)
        k0 = ai._variant_key((x, 0), {}, True, True)
        k1 = ai._variant_key((x, 1), {}, True, True)
        k5 = ai._variant_key((x, 5), {}, True, True)
        assert k0 != k1
        assert k0 != k5
        assert k1 != k5

    def test_control_flow_int_correct_replay(self, tmp_path):
        """A model whose control flow on an int once replayed the wrong branch silently."""
        torch.manual_seed(0)
        m = BranchModel()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        for n in (0, 5, 7):
            got = c(x, n)
            want = m.forward(x, n)
            assert torch.allclose(got, want), (
                f"wrong branch replayed for n={n}: {got} vs eager {want}"
            )
        # Replay (cache-hit) path, not just capture:
        assert torch.allclose(c(x, 5), m.forward(x, 5))
        # Each baked value got its own cache file (no clobbering):
        assert len(_cache_pys(tmp_path, "BranchModel")) == 3

    def test_dynamic_size_int_no_variant_explosion(self, tmp_path):
        """Genuine dynamic ints (SymInt inputs) share ONE capture."""
        class MulN(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def forward(self, x, n):
                return (self.lin(x) * n).sum()

        torch.manual_seed(0)
        m = MulN()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        for n in (3, 9, 12):
            assert torch.allclose(c(x, n), m.forward(x, n))
        assert len(_cache_pys(tmp_path, "MulN")) == 1, (
            "value-keying must not explode variants for SymInt-dynamic ints"
        )

    def test_refinement_marker_cross_process(self, tmp_path):
        """A fresh proxy (≈ new process) loads baked-int variants from disk
        without recapturing — the base-path marker carries the refinement."""
        torch.manual_seed(0)
        m = BranchModel()
        m.train()
        c1 = torch.compile(m)
        x = torch.randn(2, 4)
        c1(x, 5)
        cache = tmp_path / "cache"
        files = {f: (cache / f).stat().st_mtime_ns
                 for f in os.listdir(cache) if f.endswith(".py")}
        assert files, "expected a captured variant on disk"
        # Fresh proxy: empty in-memory refinement registry.
        c2 = torch.compile(m)
        assert torch.allclose(c2(x, 5), m.forward(x, 5))
        for f, mtime in files.items():
            assert (cache / f).stat().st_mtime_ns == mtime, (
                f"{f} was re-captured by a fresh proxy (marker not honored)"
            )

class ModeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x, mode):
        y = self.lin(x)
        return y.sum() + 1 if mode == "add" else y.sum() * 2

class TestGuardSpecFilenames:

    def test_distinct_guard_variants_get_distinct_files(self, tmp_path):
        x = torch.randn(2, 4)
        k_add = ai._variant_key((x, "add"), {}, True, True)
        k_mul = ai._variant_key((x, "mul"), {}, True, True)
        assert k_add != k_mul
        assert ai._variant_suffix(k_add) != ai._variant_suffix(k_mul), (
            "guard variants must not share one cache filename"
        )

    def test_legacy_suffix_is_digest_free_fallback(self):
        x = torch.randn(2, 4)
        key = ai._variant_key((x, "add"), {}, True, True)
        legacy = ai._variant_legacy_suffix(key)
        assert legacy != ai._variant_suffix(key), (
            "_variant_legacy_suffix must differ for guarded keys "
            "(it is the pre-digest filename fallback, not dead code)"
        )
        assert legacy == "2a_train"

    def test_no_cross_process_recapture_ping_pong(self, tmp_path):
        torch.manual_seed(0)
        m = ModeModel()
        m.train()
        c1 = torch.compile(m)
        x = torch.randn(2, 4)
        assert torch.allclose(c1(x, "add"), m.forward(x, "add"))
        assert torch.allclose(c1(x, "mul"), m.forward(x, "mul"))
        files = _cache_pys(tmp_path, "ModeModel")
        assert len(files) == 2, f"expected 2 variant files, got {files}"
        cache = tmp_path / "cache"
        mtimes = {f: (cache / f).stat().st_mtime_ns for f in files}
        # Fresh proxy (≈ new process): both variants must LOAD, not recapture.
        c2 = torch.compile(m)
        assert torch.allclose(c2(x, "add"), m.forward(x, "add"))
        assert torch.allclose(c2(x, "mul"), m.forward(x, "mul"))
        for f, mtime in mtimes.items():
            assert (cache / f).stat().st_mtime_ns == mtime, (
                f"{f} was overwritten — recapture ping-pong is back"
            )

class Cfg:
    """Deliberately no custom __repr__ (default repr embeds the address)."""

    def __init__(self, scale):
        self.scale = scale

class SlotsCfg:
    __slots__ = ("scale",)

    def __init__(self, scale):
        self.scale = scale

class CfgModel(nn.Module):
    """Object arg steering a BAKED branch via a bool attribute.

    (A float attribute would be lifted into the graph as a tensor input,
    which hits the pre-existing loud replay crash for lifted object attrs —
    out of scope here; bool attrs are specialized/baked, so replay
    correctness depends entirely on the dispatch key, which is what this
    fix changes.)
    """

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x, cfg):
        y = self.lin(x)
        return y.sum() + 1 if cfg.scale else y.sum() - 1

class TestObjectArgKeys:

    def test_equal_content_objects_share_key(self):
        x = torch.randn(2, 4)
        k1 = ai._variant_key((x, Cfg(2.0)), {}, True, True)
        k2 = ai._variant_key((x, Cfg(2.0)), {}, True, True)
        assert k1 == k2, "equal-content objects must key identically"
        k3 = ai._variant_key((x, Cfg(3.0)), {}, True, True)
        assert k1 != k3, "different content must key differently"

    def test_no_per_call_recapture_for_fresh_equal_objects(self, tmp_path):
        torch.manual_seed(0)
        m = CfgModel()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        for _ in range(3):
            got = c(x, Cfg(True))  # fresh object every call
            assert torch.allclose(got, m.forward(x, Cfg(True)))
        assert len(_cache_pys(tmp_path, "CfgModel")) == 1, (
            "fresh equal-content objects must not recapture per call"
        )
        proxy = c
        assert len(proxy._variants) == 1, (
            "address-keyed objects grew _variants unboundedly"
        )
        # Content steers dispatch: a different-content object must NOT
        # silently replay the True-branch graph (the id-reuse wrongness).
        assert torch.allclose(c(x, Cfg(False)), m.forward(x, Cfg(False)))
        assert len(proxy._variants) == 2

    def test_unspecable_object_bypasses_capture(self, tmp_path, caplog):
        torch.manual_seed(0)
        m = CfgModel()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        with caplog.at_level(logging.WARNING, logger="torch_graph.auto_install"):
            got = c(x, SlotsCfg(True))
        assert torch.allclose(got, m.forward(x, SlotsCfg(True)))
        assert not _cache_pys(tmp_path, "CfgModel"), (
            "unspecable object args must bypass capture entirely"
        )
        assert any("no stable content fingerprint" in r.message
                   for r in caplog.records)

    def test_nan_spec_self_equal(self):
        s1 = _ai_keys._model_variant_arg_spec(float("nan"), True)
        s2 = _ai_keys._model_variant_arg_spec(float("nan"), True)
        assert s1 == s2
        assert {s1: "hit"}.get(s2) == "hit"
        # And survives a JSON round-trip (meta guard comparison):
        assert json.loads(json.dumps(ai._json_compatible(s1))) == \
            ai._json_compatible(s2)
        # Non-NaN floats still key by value:
        assert _ai_keys._model_variant_arg_spec(2.5, True) != \
            _ai_keys._model_variant_arg_spec(3.5, True)

    def test_dict_arg_content_keyed(self):
        d1 = {"a": Cfg(1.0)}
        d2 = {"a": Cfg(1.0)}
        assert _ai_keys._model_variant_arg_spec(d1, True) == \
            _ai_keys._model_variant_arg_spec(d2, True)

class TestOrphanInsteadOfOverwrite:

    def test_meta_less_user_file_preserved(self, tmp_path, caplog):
        torch.manual_seed(0)
        m = BufModel()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        c(x)
        files = _cache_pys(tmp_path, "BufModel")
        assert len(files) == 1
        cache = tmp_path / "cache"
        py = cache / files[0]
        sentinel = "# USER SENTINEL — must never be destroyed\n"
        py.write_text(sentinel)
        py.with_suffix(".meta").unlink()  # now meta-less = "user-created"
        # Fresh proxy → load path → quarantine + recapture
        c2 = torch.compile(m)
        with caplog.at_level(logging.WARNING, logger="torch_graph.auto_install"):
            c2(x)
        orphans = [f for f in os.listdir(cache) if f.endswith(".orphaned")]
        assert orphans, "meta-less .py must be moved aside, not destroyed"
        orphan_text = (cache / orphans[0]).read_text()
        assert orphan_text == sentinel, "orphaned file content must survive"
        # Recapture produced a fresh, loadable file at the original path:
        assert py.exists()
        assert py.read_text() != sentinel
        assert any("preserved" in r.message for r in caplog.records)

class TestLegacyMetaInvalidation:

    def test_legacy_meta_recaptured_with_loud_log(self, tmp_path, caplog):
        torch.manual_seed(0)
        m = BufModel()
        m.train()
        c = torch.compile(m)
        x = torch.randn(2, 4)
        c(x)
        cache = tmp_path / "cache"
        files = _cache_pys(tmp_path, "BufModel")
        meta_path = (cache / files[0]).with_suffix(".meta")
        meta = json.loads(meta_path.read_text())
        # Simulate an older sidecar: neither staleness field is present.
        meta.pop("variant_guard_spec", None)
        meta.pop("forward_source_hash", None)
        meta_path.write_text(json.dumps(meta))
        ai._legacy_meta_invalidation_logged = False
        c2 = torch.compile(m)
        with caplog.at_level(logging.WARNING, logger="torch_graph.auto_install"):
            assert torch.allclose(c2(x), m.forward(x))
        new_meta = json.loads(meta_path.read_text())
        assert "forward_source_hash" in new_meta, (
            "legacy cache must be re-captured (meta rewritten with new fields)"
        )
        loud = [r for r in caplog.records
                if "pre-upgrade caches are re-captured once" in r.message
                or "re-captured once" in r.message]
        assert loud, "legacy invalidation must log loudly (not verbose-gated)"

class TestForwardSourceHashScope:

    def test_docstring_documents_best_effort_scope(self):
        doc = ai._model_forward_source_hash.__doc__
        assert "est-effort" in doc
        assert "HELPER" in doc or "helper" in doc
        assert "clearing the cache" in doc.lower() or "rm -rf" in doc

    def test_helper_edit_does_not_change_hash(self, tmp_path):
        mod_path = tmp_path / "helper_hash_mod.py"
        template = textwrap.dedent("""
            import torch
            import torch.nn as nn

            class HelperModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lin = nn.Linear(4, 4)

                def _helper(self, y):
                    return y * {factor}

                def forward(self, x):{fwd_comment}
                    return self._helper(self.lin(x)).sum()
        """)
        sys.path.insert(0, str(tmp_path))
        try:
            mod_path.write_text(template.format(factor=2, fwd_comment=""))
            import linecache
            mod = importlib.import_module("helper_hash_mod")
            h1 = ai._model_forward_source_hash(mod.HelperModel())
            # Edit the HELPER only → hash must NOT change (documented gap)
            mod_path.write_text(template.format(factor=3, fwd_comment=""))
            linecache.clearcache()
            mod = importlib.reload(mod)
            h2 = ai._model_forward_source_hash(mod.HelperModel())
            assert h1 == h2, "helper-body edits are documented as NOT hashed"
            # Edit forward itself → hash MUST change
            mod_path.write_text(template.format(
                factor=3, fwd_comment="\n        # touched"))
            linecache.clearcache()
            mod = importlib.reload(mod)
            h3 = ai._model_forward_source_hash(mod.HelperModel())
            assert h3 != h2, "forward-body edits must change the hash"
        finally:
            sys.path.remove(str(tmp_path))
            sys.modules.pop("helper_hash_mod", None)

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
