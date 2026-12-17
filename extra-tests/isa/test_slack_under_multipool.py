import collections
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import sched_pool
import slack_under


def _run_pool(observed):
    """sched_pool.run_pool inline: record the workers and jobs, and hand the
    results back out of order, as a dynamic pool would."""
    def run(function, jobs, workers):
        jobs = list(jobs)
        observed["workers"] = workers
        observed["jobs"] = jobs
        return [function(job) for job in reversed(jobs)]
    return run


class SlackUnderMultiPoolTests(unittest.TestCase):
    def test_only_arches_in_two_selected_jobs_share_floors(self):
        jobs = [
            (0, "split", True, (slack_under.KERNELS, {0, 2})),
            (0, "split", True, (slack_under.KERNELS, {1})),
            (1, "stride", True, (2, {1})),
        ]
        chunks = {"split": ["sm_100", "sm_100a", "sm_90a", "sm_120a"],
                  "stride": ["sm_90a", "sm_120a", "sm_90a", "sm_120a"]}

        def load(path):
            return [{"arch": arch} for arch in chunks[path]]

        with mock.patch.object(slack_under.artifact_io, "load_pickle", side_effect=load) as read:
            self.assertEqual(list(slack_under._shared_arches(jobs)), ["sm_100a"])
            self.assertEqual(read.call_count, 2)

    def test_repeated_chunk_dirs_share_one_dynamic_queue_and_report_separately(self):
        observed = {}

        def paths(directory, _suffix):
            return [f"{directory}/a", f"{directory}/b"] if directory == "pool-a" else [
                f"{directory}/c"
            ]

        def work(job):
            pool_index, chunk, _conservative, _keep = job
            # pool-b's chunk holds one under site; pool-a/b holds two, out
            # of order, so the dump's sort is exercised
            sites = {
                "pool-b/c": [{"pool": 1, "chunk": "c", "ki": 0, "i": 4,
                              "nv": 5, "ours": 4, "adj": 1, "depth": 0}],
                "pool-a/b": [{"pool": 0, "chunk": "b", "ki": 2, "i": 9,
                              "nv": 6, "ours": 2, "adj": 0, "depth": 1},
                             {"pool": 0, "chunk": "b", "ki": 1, "i": 3,
                              "nv": 7, "ours": 6, "adj": 1, "depth": 0}],
            }.get(chunk, [])
            return pool_index, collections.Counter(
                n=1, kern=1, exact=1, psum=1, asum=1
            ), sites, {}

        tmp = tempfile.mkdtemp(prefix="slack_under_test_")
        self.addCleanup(shutil.rmtree, tmp, True)
        dump = os.path.join(tmp, "under.jsonl")
        argv = [
            "slack_under.py",
            "--tables", "tables.json",
            "--learned", "learned.json",
            "--chunk-dir", "pool-a",
            "--chunk-dir", "pool-b",
            "--workers", "3",
            "--conservative",
            "--dump", dump,
        ]
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(slack_under.artifact_io, "paths", side_effect=paths),
            mock.patch.object(slack_under, "_work", side_effect=work),
            mock.patch.object(sched_pool, "clamp_workers", side_effect=lambda value: value),
            mock.patch.object(sched_pool, "preload") as preload,
            mock.patch.object(sched_pool, "freeze") as freeze,
            mock.patch.object(sched_pool, "run_pool", side_effect=_run_pool(observed)),
            contextlib.redirect_stdout(output),
        ):
            slack_under.main()

        self.assertEqual(observed["workers"], 3)
        self.assertEqual(
            observed["jobs"],
            [
                # (m, phases): no sampling keeps every kernel
                (0, "pool-a/a", True, (1, frozenset({0}))),
                (0, "pool-a/b", True, (1, frozenset({0}))),
                (1, "pool-b/c", True, (1, frozenset({0}))),
            ],
        )
        preload.assert_called_once_with("tables.json", "learned.json", modes=(True,),
                                        warm_arches=mock.ANY)
        with mock.patch.object(slack_under.artifact_io, "load_pickle",
                               return_value=[{"arch": "sm_100a"}]):
            self.assertEqual(list(preload.call_args.kwargs["warm_arches"]), ["sm_100a"])
        freeze.assert_called_once_with()
        self.assertIn("=== pool pool-a ===\nn=2", output.getvalue())
        self.assertIn("=== pool pool-b ===\nn=1", output.getvalue())
        # the per-site dump: every raw under site, sorted by pool, chunk,
        # kernel and site, one JSON line each, and its count is printed
        self.assertIn("dumped 3 raw under sites to " + dump, output.getvalue())
        rows = [json.loads(line) for line in open(dump)]
        self.assertEqual([(r["pool"], r["chunk"], r["ki"], r["i"]) for r in rows],
                         [(0, "b", 1, 3), (0, "b", 2, 9), (1, "c", 0, 4)])
        self.assertEqual(rows[2], {"pool": 1, "chunk": "c", "ki": 0, "i": 4,
                                   "nv": 5, "ours": 4, "adj": 1, "depth": 0})

    def test_report_fail_closes_each_empty_or_exception_heavy_pool(self):
        self.assertIn("zero kernels", slack_under._report(collections.Counter()))
        failure = slack_under._report(
            collections.Counter(n=100, kern=100, err=1, psum=100, asum=100)
        )
        self.assertIn("1/100 kernels", failure)
