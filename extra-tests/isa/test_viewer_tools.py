"""The ISA Viewer's maintainer tools that talk to a running viewer: the witness route audit
(sass-isa/tools/audit_witness_endpoint.py) and the single-file static export
(sass-isa/tools/export_static_viewer.py). Neither test starts a viewer."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "sass-isa/tools"
sys.path.append(str(TOOLS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load("audit_witness_endpoint")
EXPORT = load("export_static_viewer")


def test_audit_arch_writes_only_misroutes_and_errors(tmp_path):
    root = tmp_path / "isa"
    output = tmp_path / "reports"
    root.mkdir()
    output.mkdir()
    (root / "schema.json").write_text(
        json.dumps({"variants": {"1.OK_R": {}, "2.WRONG_R": {}, "3.ERROR_R": {}}}))

    def request(_base_url, body):
        if body["vk"] == "3.ERROR_R":
            raise TimeoutError("injected")
        return {"matched": body["vk"] == "1.OK_R", "landed_vk": "99.OTHER_R"}

    summary = AUDIT.audit_arch(root, output, "http://viewer", "sm_103a", request)

    assert summary == {"total": 3, "matched": 1, "unmatched": 2}
    rows = json.loads((output / "witness_endpoint_unmatched_sm_103a.json").read_text())
    assert rows[0] == ["2.WRONG_R", "99.OTHER_R"]
    assert rows[1][0] == "3.ERROR_R"
    assert rows[1][1].startswith("ERR TimeoutError:")


def test_request_adds_arch_only_for_noncanonical_schema(tmp_path):
    root = tmp_path / "isa"
    output = tmp_path / "reports"
    (root / "schemas/sm_90a").mkdir(parents=True)
    output.mkdir()
    (root / "schemas/sm_90a/schema.json").write_text(json.dumps({"variants": {"1.TEST_R": {}}}))
    bodies = []

    AUDIT.audit_arch(root, output, "http://viewer", "sm_90a",
                     lambda _base, body: bodies.append(body) or {"matched": True})

    assert bodies == [{"vk": "1.TEST_R", "arch": "sm_90a"}]


def snapshot(sha="ab" * 32):
    return {"arches": ["sm_103a"], "primary": "sm_103a", "schema": {}, "json": {},
            "attestByMnem": {}, "latency": {}, "routes": {}, "liveMsg": EXPORT.LIVE_MSG,
            "meta": {"sm_103a": {"sha256": sha, "variants": 1}}}


def test_the_banner_names_only_the_bytes_the_viewer_served(tmp_path):
    snap = snapshot()
    status = EXPORT.build_status(snap, ["sm_103a=final:stamped"], ["sm_103a=" + "ab" * 32], [])
    assert status == {"sm_103a": {"tone": "final", "text": "stamped", "sha_checked": True}}
    with pytest.raises(SystemExit, match="REFUSING"):
        EXPORT.build_status(snap, [], ["sm_103a=" + "cd" * 32], [])
    with pytest.raises(SystemExit, match="TONE"):
        EXPORT.build_status(snap, ["sm_103a=green:x"], [], [])

    # gold-clean is claimed only for an attestation of these very bytes
    attest = tmp_path / "corpus_attest.json"
    attest.write_text(json.dumps({"_meta": {"schema_sha256": "ab" * 32, "arch": "sm_103a",
                                            "gold_violations": []}}))
    assert EXPORT.build_status(snap, [], [], [f"sm_103a={attest}"])["sm_103a"]["gold_clean"]
    attest.write_text(json.dumps({"_meta": {"schema_sha256": "cd" * 32, "arch": "sm_103a"}}))
    with pytest.raises(SystemExit, match="not the served schema"):
        EXPORT.build_status(snap, [], [], [f"sm_103a={attest}"])


def test_two_exports_of_the_same_data_are_the_same_bytes():
    assert EXPORT.gzip_b64({"a": [1, 2]}) == EXPORT.gzip_b64({"a": [1, 2]})


@pytest.mark.skipif(not shutil.which("node"), reason="the export parses the page's modules with node")
def test_the_page_inlines_the_real_viewer_front_end(tmp_path):
    out = tmp_path / "viewer.html"
    EXPORT.build_html(snapshot(), str(out))
    page = out.read_text()
    assert '<script type="importmap">' in page
    assert 'id="staticExportBanner"' in page and 'id="measuredLatencyPanel"' in page
    # every module the entry imports is in the map, so the page loads nothing from a server
    imports = json.loads(page.split('<script type="importmap">', 1)[1].split("</script>", 1)[0])
    assert imports["imports"] and all(url.startswith("data:text/javascript;base64,")
                                      for url in imports["imports"].values())
