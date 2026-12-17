"""Every instruction count the SASS Atlas states matches the chapter tables and the schemas."""
import json
import re
from pathlib import Path

from kerneltools import sass_atlas

ROOT = Path(__file__).resolve().parents[2]
ARCHES = ("sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")


def table_rows(text):
    """Mnemonics of the generated family table (rows that start with a backticked name)."""
    block = text.split("<!-- GEN:FAMILY", 1)[1].split("<!-- /GEN", 1)[0]
    return re.findall(r"^\| `([A-Z0-9_]+)`", block, flags=re.M)


def test_stated_counts_match_the_tables_and_schemas():
    index = sass_atlas.chapter_text("00_index")
    titles = {slug: title for slug, title, _aliases in sass_atlas.CHAPTERS}
    every = []
    for slug in sass_atlas.chapter_names():
        text = sass_atlas.chapter_text(slug)
        if "<!-- GEN:FAMILY" not in text:
            continue
        rows = table_rows(text)
        n = len(rows)
        every += rows
        heading, _blank, intro = text.splitlines()[:3]
        assert heading.endswith(f"(`{slug}`, {n} Ops)"), heading
        assert f"covers all {n} " in intro, intro
        assert titles[slug].endswith(f"({n} ops)"), titles[slug]
        assert re.search(rf"^\| \d\d \| `{slug}` \| {n} \|", index, flags=re.M), slug
    assert len(every) == len(set(every)), "a mnemonic is listed in two chapters"
    schemas = set()
    for arch in ARCHES:
        variants = json.loads((ROOT / f"sass-isa/schemas/{arch}/schema.json").read_text())["variants"]
        schemas |= {v["base_name"] for v in variants.values()}
    assert set(every) == schemas
    assert f"all **{len(schemas)} unique base mnemonics**" in index


def test_predicate_data_latency_matches_the_timing_law():
    """The atlas answers ISETP -> SEL with the latency the scheduler's law uses on each Blackwell table."""
    law = json.loads((ROOT / "sass-isa/timing/law.json").read_text())["archs"]
    skim = sass_atlas.skim_data()
    for arch in ("sm_100a", "sm_103a", "sm_120a"):
        data = law[arch]["predicate"]["data"]
        expected = data["value"] if isinstance(data, dict) else data
        answer = sass_atlas._query_pair(skim, "ISETP.GE.AND P0, PT, R1, R2, PT", "SEL R3, R4, R5, P0", arch)
        assert answer["silicon_cy"] == expected, (arch, answer["silicon_cy"], expected)
