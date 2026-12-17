"""Pins the sched_cache sidecar identity rules."""

# The sidecar binds the rw_synth tier the process really loaded, not an
# env guess. A stale sidecar is negative-memoized under the same key.

import gzip
import json
import os
import tempfile
import unittest
from unittest import mock

import artifact_io
import analyze_deps
import sass_rw
import sched_cache

_CTRL = (7 << 46) | (7 << 49)   # wrtdb=readb=7, everything else 0


def _write_synth(path, key="ZZT|RR|2"):
    art = {"_meta": {"narrow_audit": "pass", "arch": "sm_103a",
                     "rules_sha256": sass_rw._rules_sha256()},
           "specs": {key: {"0.0,1.0": [[0, 0, 1, 0, 1],
                                       [1, 0, 0, 2, 1]]}}}
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                           mtime=0) as f:
            f.write(json.dumps(art).encode())
    return path


class SidecarBindingTest(unittest.TestCase):

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        td = self.td.name
        self.chunk_path = os.path.join(td, "chunk_00000.pkl")
        self.chunk = [{"texts": ["MOV R4, R5", "ZZT R8, R16"],
                       "his": [_CTRL, _CTRL]}]
        artifact_io.dump_pickle_atomic(self.chunk, self.chunk_path)
        self.learned = os.path.join(td, "learned.json")
        with open(self.learned, "w") as f:
            json.dump({}, f)
        self.syn_a = _write_synth(os.path.join(td, "syn_a.json.gz"))
        self.syn_b = _write_synth(os.path.join(td, "syn_b.json.gz"),
                                  key="ZZU|RR|2")
        # Isolate the module state, because another test may have loaded a
        # tier, and restore it afterwards.
        self._save = (sass_rw.SYNTH, sass_rw.LEARNED,
                      sass_rw.SYNTH_BARRIERS,
                      sched_cache._SYNTH_PATH, sched_cache._LEARNED_PATH)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in (sass_rw.SYNTH_ENV, "SCHED_CACHE_REQUIRED",
                    "SCHED_CACHE_REQUIRE_BOUND_SYNTH"):
            os.environ.pop(var, None)
        sass_rw.clear_synth()
        sass_rw.LEARNED = {}
        sass_rw.RW_GEN += 1
        sched_cache._SYNTH_PATH = None
        sched_cache._LEARNED_PATH = None
        sched_cache._PAYLOAD_MEMO[:] = [None, None, None]

    def tearDown(self):
        (sass_rw.SYNTH, sass_rw.LEARNED, sass_rw.SYNTH_BARRIERS,
         sched_cache._SYNTH_PATH, sched_cache._LEARNED_PATH) = self._save
        sass_rw.RW_GEN += 1
        sched_cache._PAYLOAD_MEMO[:] = [None, None, None]
        analyze_deps.cls_cache.clear()
        analyze_deps._unknown_cache.clear()

    def _payload(self):
        sched_cache._PAYLOAD_MEMO[:] = [None, None, None]
        return sched_cache._read_payload(self.chunk_path, self.learned)

    def test_autoloaded_synth_invalidates_unsynth_sidecar(self):
        """A sidecar built without the tier goes stale once the process loads it."""
        sched_cache.build_chunk_cache(self.chunk_path, self.learned)
        self.assertIsNotNone(self._payload())        # fresh, no tier
        sass_rw.load_synth(self.syn_a)               # as autoresolve loads it
        self.assertIsNone(self._payload())
        sched_cache.build_chunk_cache(self.chunk_path, self.learned,
                                      force=True)
        payload = self._payload()
        self.assertIsNotNone(payload)
        with open(self.syn_a, "rb") as f:
            blob = f.read()
        import hashlib
        self.assertEqual(payload["synth_sig"],
                         (len(blob), hashlib.sha256(blob).hexdigest()))
        sass_rw.clear_synth()
        self.assertIsNone(self._payload())           # the tier is gone, so stale

    def test_bound_mode_compares_content_when_tier_loaded(self):
        sass_rw.load_synth(self.syn_a)
        sched_cache.build_chunk_cache(self.chunk_path, self.learned)
        os.environ["SCHED_CACHE_REQUIRE_BOUND_SYNTH"] = "1"
        self.assertIsNotNone(self._payload())        # the same tier is fresh
        sass_rw.load_synth(self.syn_b)               # another tier
        self.assertIsNone(self._payload())
        # With no tier loadable in-process, bound mode needs only a
        # non-null builder-side binding.
        sass_rw.clear_synth()
        self.assertIsNotNone(self._payload())

    def test_stale_sidecar_negative_memoized(self):
        """A stale payload is read from disk once per identity, not once per kernel."""
        sass_rw.load_synth(self.syn_a)
        sched_cache.build_chunk_cache(self.chunk_path, self.learned)
        sass_rw.load_synth(self.syn_b)   # the sidecar is stale now
        cpath = sched_cache.cache_path(self.chunk_path)
        real = artifact_io.load_pickle
        reads = []

        def counting(path, *a, **kw):
            p = os.fspath(path)
            if os.path.basename(p).startswith(
                    os.path.basename(cpath).split(".")[0]) \
                    and ".schedcache" in p:
                reads.append(p)
            return real(path, *a, **kw)

        sched_cache._PAYLOAD_MEMO[:] = [None, None, None]
        with mock.patch.object(sched_cache.artifact_io, "load_pickle",
                               side_effect=counting):
            for ki in range(2):   # two kernels' worth of calls
                inv = sched_cache.load_kernel_invariants(
                    self.chunk_path, 0, chunk=self.chunk,
                    learned=self.learned)
                self.assertEqual(inv["source"], "live")
        self.assertEqual(len(reads), 1)

    def test_learned_binding_is_content_based(self):
        sched_cache.build_chunk_cache(self.chunk_path, self.learned)
        self.assertIsNotNone(self._payload())
        # the same bytes with a new mtime must stay fresh
        st = os.stat(self.learned)
        os.utime(self.learned, ns=(st.st_mtime_ns + 10**9,
                                   st.st_mtime_ns + 10**9))
        self.assertIsNotNone(self._payload())
        # different bytes of the same length must go stale
        with open(self.learned, "w") as f:
            f.write("{ }"[:st.st_size].ljust(st.st_size))
        self.assertIsNone(self._payload())
