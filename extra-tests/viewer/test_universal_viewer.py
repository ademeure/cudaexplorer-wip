"""scripts/universal_viewer.py: the bundle's evidence checks, a real bundle of a shipped architecture, and the
deploy and smoke logic that runs without systemd."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "universal_viewer.py"
SPEC = importlib.util.spec_from_file_location("universal_viewer", SCRIPT)
UV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UV)
import universal_viewer_bundle as UVB  # noqa: E402  (UV put scripts/ on sys.path)
import universal_viewer_evidence as UVE  # noqa: E402
import universal_viewer_smoke as UVS  # noqa: E402

sys.path.insert(0, str(ROOT / "testing"))
from module_clock import Clock  # noqa: E402  (a fake sleep for the viewer script alone, not for every module)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_json_pair(path: Path, value: object) -> None:
    write_json(path, value)
    path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))


class ArchListTest(unittest.TestCase):
    def test_arch_sort_key_orders_by_number(self) -> None:
        arches = ["sm_120a", "sm_89", "sm_100a", "sm_90a", "sm_90"]
        self.assertEqual(sorted(arches, key=UVE.arch_sort_key),
                         ["sm_89", "sm_90", "sm_90a", "sm_100a", "sm_120a"])

    def test_the_asset_lists_are_the_registry(self) -> None:
        rows = {a.name.removesuffix(".gz"): a for a in UVE._served_assets().rows("arch")
                if a.served is True and a.name != "schema.json"}
        self.assertEqual(set(UVE.ARCH_ASSETS), set(rows))
        self.assertTrue(all(rows[n].required for n in UVE.REQUIRED_ASSETS))
        self.assertIn("reserved_overrides.json", UVE.ARCH_ASSETS)
        self.assertNotIn("reserved_overrides.json", UVE.REQUIRED_ASSETS)
        self.assertTrue(set(UVE.RW_EVIDENCE_ASSETS) <= set(UVE.REQUIRED_ASSETS))
        self.assertTrue(set(UVE.PRIMARY_LINKS) <= set(UVE.ARCH_ASSETS))

    def test_an_unregistered_overrides_sidecar_is_refused(self) -> None:
        with self._tmp() as root:
            write_json(root / "src" / "pipes.json", {"_meta": {"arch": "sm_89"}})
            (root / "out").mkdir()
            copied = UVE.copy_arch_assets(root / "src", "sm_89", root / "out")
            self.assertEqual(set(copied), {"pipes.json"})
            self.assertTrue((root / "out" / "pipes.json.gz").is_file())
            write_json(root / "src" / "reserved_overrides.json", {"overrides": {}})
            unregistered = tuple(n for n in UVE.ARCH_ASSETS if n != "reserved_overrides.json")
            with mock.patch.object(UVE, "ARCH_ASSETS", unregistered), \
                    self.assertRaisesRegex(UVE.ViewerError, "no served_assets row"):
                UVE.copy_arch_assets(root / "src", "sm_89", root / "out")

    def _tmp(self):
        import tempfile
        return _TempPath(tempfile.TemporaryDirectory())


class _TempPath:
    def __init__(self, tmp) -> None:
        self.tmp = tmp

    def __enter__(self) -> Path:
        return Path(self.tmp.__enter__())

    def __exit__(self, *exc) -> None:
        self.tmp.__exit__(*exc)


def tmp_dir() -> _TempPath:
    import tempfile
    return _TempPath(tempfile.TemporaryDirectory())


class ReservedOverridesTest(unittest.TestCase):
    @staticmethod
    def artifact(schema_sha: str) -> dict:
        return {"_meta": {"arch": "sm_100a", "target_schema": {"sha256": schema_sha}},
                "overrides": {"1.OP": [{"start": 24, "len": 8, "value": 255}]}}

    def test_the_sidecar_binds_the_selected_schema(self) -> None:
        with tmp_dir() as root:
            path = root / "reserved_overrides.json"
            write_json(path, self.artifact("a" * 64))
            record = UVE.validate_reserved_overrides(path, "sm_100a", {"variants": {"1.OP": {}}}, "a" * 64)
            self.assertEqual((record["variants"], record["spans"]), (1, 1))
            write_json(path, self.artifact("b" * 64))
            with self.assertRaisesRegex(UVE.ViewerError, "selected schema"):
                UVE.validate_reserved_overrides(path, "sm_100a", {"variants": {"1.OP": {}}}, "a" * 64)
            write_json(path, self.artifact("a" * 64))
            with self.assertRaisesRegex(UVE.ViewerError, "absent variant"):
                UVE.validate_reserved_overrides(path, "sm_100a", {"variants": {}}, "a" * 64)


class CohortArtifactTest(unittest.TestCase):
    def setUp(self) -> None:
        self.schemas = {
            "sm_100a": {"variants": {"1.BAR": {"base_name": "BAR"}, "2.SHARED": {"base_name": "SHARED"}}},
            "sm_120a": {"variants": {"1.FOO": {"base_name": "FOO"}, "2.SHARED": {"base_name": "SHARED"}}},
        }
        self.hashes = {"sm_100a": "1" * 64, "sm_120a": "2" * 64}

    @staticmethod
    def unprobed(*sources: str) -> dict:
        return {"status": "unprobed", "source_arches": list(sources), "probes": [],
                "counts": {"probed": 0, "same_mnemonic": 0, "oracle_refuses": 0, "decodes_as": {}}}

    def payload(self) -> dict:
        return {
            "_meta": {
                "format": UVE.XARCH_FORMAT,
                "generator": "tools/reconcile_cross_arch.py",
                "oracle": "nvdisasm",
                "oracle_version": "Cuda compilation tools, release 13.5",
                "arches": ["sm_120a", "sm_100a"],       # producer order need not be numeric
                "schema_sha256": dict(self.hashes),
            },
            "mnemonics": {
                "BAR": {"sm_100a": {"status": "present", "variant_count": 1}, "sm_120a": self.unprobed("sm_100a")},
                "FOO": {"sm_100a": self.unprobed("sm_120a"), "sm_120a": {"status": "present", "variant_count": 1}},
                "SHARED": {"sm_100a": {"status": "present", "variant_count": 1},
                           "sm_120a": {"status": "present", "variant_count": 1}},
            },
        }

    def validate(self, root: Path, payload: dict, name: str = "xarch_verdicts.json"):
        write_json(root / name, payload)
        return UVE.validate_cohort_artifact(root / name, self.schemas, self.hashes)

    def test_an_exact_verdict_matrix_is_admitted_with_provenance(self) -> None:
        with tmp_dir() as root:
            raw, record = self.validate(root, self.payload())
        self.assertTrue(raw)
        self.assertEqual((record["mnemonics"], record["schema_sha256"]), (3, self.hashes))

    def test_a_mnemonic_the_rebind_dropped_needs_no_row(self) -> None:
        payload = self.payload()
        payload["mnemonics"].pop("FOO")
        payload["_meta"]["rebound"] = {"dropped_mnemonics": ["FOO"]}
        with tmp_dir() as root:
            _raw, record = self.validate(root, payload)
        self.assertEqual(record["mnemonics"], 2)

    def test_adjudication_may_bind_fewer_selected_schemas(self) -> None:
        meta = {"format": "sass-isa-xarch-adjudication-v1", "generator": "g", "oracle": "nvdisasm",
                "schema_sha256": {"sm_120a": self.hashes["sm_120a"]}}
        with tmp_dir() as root:
            _raw, record = self.validate(root, {"_meta": meta, "rows": []}, "xarch_adjudication.json")
            self.assertEqual(record["schema_sha256"], {"sm_120a": self.hashes["sm_120a"]})
            write_json(root / "xarch_verdicts.json", self.payload())
            self.assertEqual(UVB.select_cohort_artifacts(root, [], self.hashes),
                             [root / "xarch_adjudication.json", root / "xarch_verdicts.json"])

    def test_modifier_evidence_must_bind_every_selected_schema(self) -> None:
        meta = {"format": "sass-isa-modifier-xarch-evidence-v1", "generator": "g", "oracle": "nvdisasm",
                "schema_sha256": {"sm_120a": self.hashes["sm_120a"]}}
        with tmp_dir() as root, self.assertRaisesRegex(UVE.ViewerError, "schema hashes"):
            self.validate(root, {"_meta": meta, "claims": []}, "modifier_xarch_evidence.json")

    def test_a_broken_verdict_matrix_is_refused(self) -> None:
        cases = {
            "schema hashes do not match": lambda p: p["_meta"]["schema_sha256"].pop("sm_100a"),
            "arches do not exactly match": lambda p: p["_meta"]["arches"].remove("sm_100a"),
            "mnemonic union does not match": lambda p: p["mnemonics"].pop("FOO"),
            "does not cover exact cohort": lambda p: p["mnemonics"]["FOO"].pop("sm_100a"),
            "invalid status": lambda p: p["mnemonics"]["FOO"]["sm_100a"].__setitem__("status", "maybe"),
            "inconsistent evidence": lambda p: p["mnemonics"]["FOO"]["sm_100a"]["counts"].__setitem__("probed", 1),
            "wrong present count": lambda p: p["mnemonics"]["FOO"]["sm_120a"].__setitem__("variant_count", 2),
            "known oracle version": lambda p: p["_meta"].__setitem__("oracle_version", "unknown"),
            "does not declare format": lambda p: p["_meta"].__setitem__("format", "other"),
        }
        for message, mutate in cases.items():
            payload = self.payload()
            mutate(payload)
            with self.subTest(message), tmp_dir() as root, self.assertRaisesRegex(UVE.ViewerError, message):
                self.validate(root, payload)

    def test_the_adjudication_and_modifier_artifacts_bind_the_cohort(self) -> None:
        for name, fmt, body in (
                ("xarch_adjudication.json", "sass-isa-xarch-adjudication-v1", {"rows": []}),
                ("modifier_xarch_evidence.json", "sass-isa-modifier-xarch-evidence-v1", {"claims": []})):
            meta = {"format": fmt, "generator": "g", "oracle": "nvdisasm", "schema_sha256": dict(self.hashes),
                    "status": "complete", "claims": 0, "verified": 0, "failed": 0}
            with self.subTest(name), tmp_dir() as root:
                _raw, record = self.validate(root, {"_meta": meta, **body}, name)
                self.assertEqual(record["format"], fmt)
                meta["schema_sha256"]["sm_120a"] = "f" * 64
                with self.assertRaisesRegex(UVE.ViewerError, "schema hashes"):
                    self.validate(root, {"_meta": meta, **body}, name)

    def test_modifier_claims_must_agree_with_their_meta(self) -> None:
        claims = [{"status": "verified"}, {"status": "rejected"}]
        meta = {"format": "sass-isa-modifier-xarch-evidence-v1", "generator": "g", "oracle": "nvdisasm",
                "schema_sha256": dict(self.hashes), "status": "incomplete", "claims": 2, "verified": 1, "failed": 1}
        with tmp_dir() as root:
            _raw, record = self.validate(root, {"_meta": meta, "claims": claims}, "modifier_xarch_evidence.json")
            self.assertEqual((record["status"], record["claims"], record["verified"], record["failed"]),
                             ("incomplete", 2, 1, 1))
        cases = {"a complete file with a failed claim": {"status": "complete"},
                 "a verified count the claims do not hold": {"verified": 2, "failed": 0},
                 "no status": {"status": None}}
        for message, change in cases.items():
            with self.subTest(message), tmp_dir() as root, \
                    self.assertRaisesRegex(UVE.ViewerError, "claims disagree with its _meta"):
                self.validate(root, {"_meta": {**meta, **change}, "claims": claims}, "modifier_xarch_evidence.json")

    def test_one_in_the_tree_for_other_schemas_is_left_out(self) -> None:
        with tmp_dir() as root:
            write_json(root / "xarch_verdicts.json", self.payload())
            self.assertEqual(UVB.select_cohort_artifacts(root, [], self.hashes), [root / "xarch_verdicts.json"])
            self.assertEqual(UVB.select_cohort_artifacts(root, [], {"sm_100a": "1" * 64}), [])


class WitnessTest(unittest.TestCase):
    def artifact(self) -> dict:
        default = {"contract": UVE.WITNESS_CONTRACT, "vk": "1.FOO", "ic_hex": "0" * 32,
                   "schema_sass": "FOO ;", "oracle_sass": "FOO ;"}
        return {"_meta": {"arch": "sm_120a", "schema_sha256": "a" * 64, "nvdisasm_sha256": "b" * 64,
                          "witness_certification": {"contract": UVE.WITNESS_CONTRACT, "defaults": 1}},
                "vks": {"1.FOO": {"default": default}, "2.BAR": {}}}

    def test_certified_defaults_are_counted_and_bound(self) -> None:
        with tmp_dir() as root:
            path = root / "witnesses.json"
            write_json(path, self.artifact())
            info = UVE.validate_witness(path, "sm_120a", "a" * 64)
            self.assertEqual((info["certified_defaults"], info["defaults"], info["vks"]), (True, 1, 2))
            with self.assertRaisesRegex(UVE.ViewerError, "different schema"):
                UVE.validate_witness(path, "sm_120a", "c" * 64)
            bad = self.artifact()
            bad["vks"]["1.FOO"]["default"]["oracle_sass"] = "BAR ;"
            write_json(path, bad)
            with self.assertRaisesRegex(UVE.ViewerError, "malformed certified default"):
                UVE.validate_witness(path, "sm_120a", "a" * 64)
            bad = self.artifact()
            bad["_meta"]["witness_certification"]["defaults"] = 2
            write_json(path, bad)
            with self.assertRaisesRegex(UVE.ViewerError, "totals disagree"):
                UVE.validate_witness(path, "sm_120a", "a" * 64)


class RwEvidenceTest(unittest.TestCase):
    arch, schema_sha = "sm_103a", "a" * 64

    def fixture(self, root: Path) -> tuple[Path, dict, dict, dict]:
        arch_dir = root / self.arch
        schema = {"variants": {"1.FOO": {}, "2.BAR": {}}}
        synth = {
            "_meta": {"format": "rw_synth@3", "arch": self.arch, "schema_sha256": self.schema_sha,
                      "narrow_audit": "pass", "rules_sha256": "b" * 64, "counts": {"keys": 1}},
            "specs": {"FOO|R|1": {"0.0,1.0": [[0, 0, 0, 1, 4]]}},   # a named position may have no row
            "key_list": ["FOO|R|1"],
            "vk_status": {"1.FOO": ["probed", 4, 0], "2.BAR": ["no_witness", 0, 16]},
            "vk_keys": {"1.FOO": [0]},
        }
        write_json_pair(arch_dir / "rw_synth.json", synth)
        annotations = {"_meta": {"arch": self.arch, "schema_sha256": self.schema_sha,
                                 "synth_sha256": hashlib.sha256((arch_dir / "rw_synth.json").read_bytes()).hexdigest()},
                       "1.FOO": {}, "2.BAR": {}}
        write_json_pair(arch_dir / "rw_annotations.json", annotations)
        return arch_dir, schema, synth, annotations

    def test_a_coherent_pair_is_admitted(self) -> None:
        with tmp_dir() as root:
            arch_dir, schema, _synth, _ann = self.fixture(root)
            record = UVE.validate_rw_evidence(arch_dir, self.arch, schema, self.schema_sha)
        self.assertRegex(record["rw_synth_sha256"], r"^[0-9a-f]{64}$")

    def test_a_broken_pair_is_refused(self) -> None:
        synth_cases = {
            "identity": lambda s, a: s["_meta"].__setitem__("schema_sha256", "c" * 64),
            "status": lambda s, a: s["vk_status"]["1.FOO"].__setitem__(0, "maybe"),
            "variant/key": lambda s, a: s["vk_keys"].pop("1.FOO"),
            "spec rows": lambda s, a: s["specs"]["FOO|R|1"]["0.0,1.0"][0].__setitem__(4, "0"),
            "counts": lambda s, a: s["_meta"]["counts"].__setitem__("keys", 2),
            "annotations": lambda s, a: a.pop("2.BAR"),
        }
        for message, mutate in synth_cases.items():
            with self.subTest(message), tmp_dir() as root:
                arch_dir, schema, synth, annotations = self.fixture(root)
                mutate(synth, annotations)
                write_json_pair(arch_dir / "rw_synth.json", synth)
                annotations["_meta"]["synth_sha256"] = hashlib.sha256(
                    (arch_dir / "rw_synth.json").read_bytes()).hexdigest()
                write_json_pair(arch_dir / "rw_annotations.json", annotations)
                with self.assertRaisesRegex(UVE.ViewerError, message):
                    UVE.validate_rw_evidence(arch_dir, self.arch, schema, self.schema_sha)
        with tmp_dir() as root:
            arch_dir, schema, _synth, _ann = self.fixture(root)
            (arch_dir / "rw_synth.json.gz").write_bytes(b"not gzip")
            with self.assertRaisesRegex(UVE.ViewerError, "cannot decompress"):
                UVE.validate_rw_evidence(arch_dir, self.arch, schema, self.schema_sha)


class ShippedBundleTest(unittest.TestCase):
    """A real bundle of the smallest shipped architecture: every evidence check passes on the shipped files, the
    bundle re-verifies, and a changed byte is caught."""

    def test_a_bundle_of_a_shipped_arch_verifies_and_catches_a_change(self) -> None:
        with tmp_dir() as root:
            out = root / "bundle"
            args = UV.parser().parse_args(["bundle", "--out", os.fspath(out), "--arch", "sm_75"])
            try:
                manifest = UVB.build_bundle(args)
                self.assertEqual(manifest["schema_arches"], ["sm_75"])
                self.assertTrue(manifest["schemas"]["sm_75"]["witnesses"]["certified_defaults"])
                self.assertEqual((manifest["modifier_semantics"]["ok"], manifest["modifier_semantics"]["schemas"]), (True, 1))
                self.assertEqual(UVB.read_and_verify_bundle(out)["bundle_id"], manifest["bundle_id"])
                self.assertEqual((out / "viewer" / "pipes.json").resolve(),
                                 (out / "schemas" / "sm_75" / "pipes.json").resolve())
                UVB.unseal(out)
                pipes = out / "schemas" / "sm_75" / "pipes.json"
                pipes.chmod(0o644)
                pipes.write_bytes(pipes.read_bytes() + b" ")
                with self.assertRaisesRegex(UVE.ViewerError, "identity changed: schemas/sm_75/pipes.json"):
                    UVB.read_and_verify_bundle(out)
            finally:
                if out.exists():
                    UVB.unseal(out)
                    shutil.rmtree(out)


    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_a_modifier_projection_that_fails_refuses_the_bundle(self) -> None:
        with tmp_dir() as root:
            (root / "tools").mkdir()
            (root / "tools" / "audit_modifier_semantics.mjs").write_text(
                'console.log(JSON.stringify({ok: false, schemas: 1, errors: ["x: g0: sparse group was factored"]}));'
                " process.exitCode = 1;")
            with self.assertRaisesRegex(UVE.ViewerError, "modifier-semantics check failed.*sparse group"):
                UVB.audit_modifier_semantics(root / "viewer", root / "tools", [root / "schema.json"])


class CohortSmokeTest(unittest.TestCase):
    """The smoke asks each route that serves a cross-architecture file the bundle admitted, and refuses an
    unavailable, unbound or short answer."""
    shas = {"sm_100a": "a" * 64, "sm_120a": "b" * 64}
    admitted = {"xarch_verdicts.json": {"schema_sha256": shas, "mnemonics": 2},
                "modifier_xarch_evidence.json": {"schema_sha256": shas, "claims": 2, "verified": 1}}

    def probe(self, served: dict) -> list:
        checks = []
        def require(ok, name, detail=""):
            checks.append(name)
            if not ok:
                raise UVE.ViewerError(f"smoke failed: {name}: {detail}")
        with mock.patch.object(UVS, "json_request", lambda h, p, m, route, timeout: served[route]):
            UVS.probe_cohort_artifacts({"cohort_artifacts": self.admitted}, "127.0.0.1", 1, 1, require)
        return checks

    def good(self) -> dict:
        return {"/api/xarch_verdicts": {"available": True, "_meta": {"schema_sha256": dict(self.shas)},
                                        "mnemonics": {"FOO": {}, "BAR": {}}},
                "/api/modifier_xarch_evidence": {"available": True, "_meta": {"schema_sha256": dict(self.shas)},
                                                 "claims": [{"status": "verified"}, {"status": "rejected"}]}}

    def test_admitted_files_served_as_bundled_pass(self) -> None:
        self.assertEqual(self.probe(self.good()), [
            "/api/modifier_xarch_evidence serves the admitted modifier_xarch_evidence.json",
            "/api/xarch_verdicts serves the admitted xarch_verdicts.json"])

    def test_an_unavailable_unbound_or_short_answer_fails(self) -> None:
        cases = {
            "xarch_verdicts": lambda d: d["/api/xarch_verdicts"].__setitem__("available", False),
            "xarch_verdicts.json": lambda d: d["/api/xarch_verdicts"]["_meta"]["schema_sha256"].pop("sm_100a"),
            "admitted xarch_verdicts": lambda d: d["/api/xarch_verdicts"]["mnemonics"].pop("FOO"),
            "modifier_xarch_evidence": lambda d: d["/api/modifier_xarch_evidence"]["claims"][1].__setitem__(
                "status", "verified"),
        }
        for message, mutate in cases.items():
            served = self.good()
            mutate(served)
            with self.subTest(message), self.assertRaisesRegex(UVE.ViewerError, message):
                self.probe(served)

    def test_a_bundle_without_them_asks_nothing(self) -> None:
        def require(ok, name, detail=""):
            raise AssertionError(name)
        with mock.patch.object(UVS, "json_request", side_effect=AssertionError("asked")):
            UVS.probe_cohort_artifacts({"cohort_artifacts": {}}, "127.0.0.1", 1, 1, require)
            UVS.probe_cohort_artifacts(None, "127.0.0.1", 1, 1, require)


class DeploymentInputsTest(unittest.TestCase):
    def manifest(self, root: Path) -> dict:
        for arch in ("sm_80", "sm_89"):
            write_json(root / "schemas" / arch / "witnesses.json",
                       {"_meta": {"arch": arch, "schema_sha256": arch[3:] * 4}, "vks": {"1.X": {}}})
        return {"schema_arches": ["sm_80", "sm_89"],
                "schemas": {arch: {"sha256": arch[3:] * 4} for arch in ("sm_80", "sm_89")}}

    def args(self, **kw) -> argparse.Namespace:
        return argparse.Namespace(**{"schema_only_arch": [], "corpus_index": [], "witness": [],
                                     "source_index": [], **kw})

    def test_an_all_schema_only_deployment_needs_no_index(self) -> None:
        with tmp_dir() as root:
            indexes, witnesses, info, sources, owners = UV.resolve_deployment_inputs(
                self.args(schema_only_arch=["sm_80", "sm_89"]), self.manifest(root), root)
        self.assertEqual((indexes, sources, owners), ([], [], {}))
        self.assertEqual(witnesses["sm_89"], root / "schemas" / "sm_89" / "witnesses.json")
        self.assertFalse(info["sm_80"]["certified_defaults"])

    def test_an_arch_without_an_index_must_be_named_schema_only(self) -> None:
        with tmp_dir() as root, self.assertRaisesRegex(UVE.ViewerError, "missing=\\['sm_89'\\]"):
            UV.resolve_deployment_inputs(self.args(schema_only_arch=["sm_80"]), self.manifest(root), root)

    def test_the_deploy_parser_needs_no_index(self) -> None:
        args = UV.parser().parse_args(["deploy", "--bundle", "b", "--port", "28765", "--schema-only-arch", "sm_89"])
        self.assertEqual(args.corpus_index, [])


class DeploymentReadinessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.arches = {"sm_80", "sm_103a"}
        self.arch_payload = {"ok": True, "corpus_warming": False, "archs": [
            {"arch": arch, "capabilities": {"corpus_search": True, "kernel": True}} for arch in sorted(self.arches)]}
        self.corpus_payload = {"ok": True, "meta": {"selected_arches": sorted(self.arches), "index_count": 2,
                                                    "instructions": 123, "federated": True}}

    def test_a_complete_federation_is_admitted(self) -> None:
        UV.validate_deployment_ready(self.arch_payload, self.corpus_payload, self.arches, 2, 123)

    def test_a_missing_capability_or_wrong_identity_is_refused(self) -> None:
        self.corpus_payload["meta"]["instructions"] = 122
        with self.assertRaisesRegex(UVE.ViewerError, "identity mismatch"):
            UV.validate_deployment_ready(self.arch_payload, self.corpus_payload, self.arches, 2, 123)
        self.arch_payload["archs"][0]["capabilities"]["corpus_search"] = False
        with self.assertRaisesRegex(UVE.ViewerError, "lacks required"):
            UV.validate_deployment_ready(self.arch_payload, self.corpus_payload, self.arches, 2, 123)

    def test_a_schema_only_arch_may_not_claim_a_corpus(self) -> None:
        self.corpus_payload["meta"].update({"selected_arches": ["sm_103a"], "index_count": 1, "federated": False})
        with self.assertRaisesRegex(UVE.ViewerError, "overclaim"):
            UV.validate_deployment_ready(self.arch_payload, self.corpus_payload, self.arches, 1, 123, {"sm_103a"})
        self.arch_payload["archs"][1]["capabilities"] = {"corpus_search": False, "kernel": False}
        UV.validate_deployment_ready(self.arch_payload, self.corpus_payload, self.arches, 1, 123, {"sm_103a"})

    def test_a_warming_manifest_is_polled_until_terminal(self) -> None:
        warming = {**self.arch_payload, "corpus_warming": True}
        responses = [(200, {}, json.dumps(warming).encode()), (200, {}, json.dumps(self.arch_payload).encode())]
        active = mock.Mock(return_value=mock.Mock(returncode=0, stdout="active\n", stderr=""))
        with mock.patch.object(UV, "http_request", side_effect=responses) as req, \
                mock.patch.object(UV, "systemctl", active), mock.patch.object(UV, "time", Clock(sleep=lambda s: None)):
            result = UV.wait_for_terminal_arch_manifest("127.0.0.1", 21380, time.monotonic() + 10, "viewer")
        self.assertEqual((result, req.call_count), (self.arch_payload, 2))
        with self.assertRaisesRegex(UVE.ViewerError, "did not finish warming"):
            UV.wait_for_terminal_arch_manifest("127.0.0.1", 21380, time.monotonic() - 1, "viewer")

    def test_an_empty_host_is_published_as_the_loopback_the_viewer_binds(self) -> None:
        with mock.patch.object(UV.socket, "socket", side_effect=AssertionError("asked for the outbound address")):
            self.assertEqual(UV.published_host(""), "127.0.0.1")
            self.assertEqual(UV.published_host("10.1.2.3"), "10.1.2.3")
        with mock.patch.object(UV.socket, "socket", side_effect=OSError("no route")):
            self.assertEqual(UV.published_host("0.0.0.0"), "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
