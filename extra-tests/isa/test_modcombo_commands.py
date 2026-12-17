"""modcombo's developer subcommands: corpus-scan counts the rows of a row cache that carry a set of
modifiers, and parity-fixture records the engine's answers for the browser mirror's test."""
import json
import struct

import pytest

import modcombo

ROWS = (
    (0x1, "LDG.E.128.STRONG.SYS R4, desc[UR4][R2.64] ;"),
    (0x2, "LDG.E.128 R4, desc[UR4][R2.64] ;"),
    (0x3, "LDG.E.STRONG.SYS R4, desc[UR4][R2.64] ;"),
    (0x4, "FFMA R1, R2.reuse, R3, R4 ;"),
)


def _row_cache(path, rows):
    """A row cache as rowcache_io reads it: a row count, then (lo, hi, text length, text) per row."""
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(rows)))
        for ic, text in rows:
            raw = text.encode()
            f.write(struct.pack("<QQI", ic & (2**64 - 1), ic >> 64, len(raw)) + raw)
    return str(path)


def test_corpus_scan_counts_rows_on_token_boundaries(tmp_path):
    cache = _row_cache(tmp_path / "rows.bin", ROWS)
    res = modcombo.corpus_scan(cache, "E,128,STRONG,SYS")
    assert res["rows_scanned"] == 4 and res["rows_matching"] == 1
    assert res["examples"] == [{"ic_hex": f"{1:032x}", "text": ROWS[0][1]}]
    assert res["rows_per_token"] == {"E": 3, "128": 2, "STRONG": 2, "SYS": 2}
    # rows that carry every token but the named one
    assert res["rows_minus_one_token"]["128"] == 2 and res["rows_minus_one_token"]["STRONG"] == 1


def test_corpus_scan_reads_lowercase_reuse_and_bounds_the_denominator(tmp_path):
    cache = _row_cache(tmp_path / "rows.bin", ROWS)
    assert modcombo.corpus_scan(cache, "REUSE")["rows_matching"] == 1
    capped = modcombo.corpus_scan(cache, "E", max_rows=2)
    assert capped["rows_scanned"] == 2 and capped["rows_matching"] == 2


def test_corpus_scan_command(tmp_path, capsys):
    cache = _row_cache(tmp_path / "rows.bin", ROWS)
    assert modcombo.main(["corpus-scan", "--mods", "E,128", "--row-cache", cache, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rows_matching"] == 2


def test_parity_fixture_records_every_query(tmp_path):
    try:
        schema, schema_path = modcombo._load_schema(modcombo._repo_default(), "sm_103a")
        modcombo.query(schema, "X", mnemonic="LEA")
    except Exception as e:     # the encoder needs the native assembler and viewer store
        pytest.skip(f"sm_103a modifier search unavailable here: {e}")
    out = tmp_path / "parity.json"
    modcombo.write_parity_fixture(schema, "sm_103a", str(out), schema_path)
    fixture = json.loads(out.read_text())
    assert fixture["_meta"]["semantics_version"] == modcombo.SEMANTICS_VERSION
    assert [(q["mods"], q["mnemonic"]) for q in fixture["queries"]] == [
        (q["mods"], q["mnemonic"]) for q in modcombo.PARITY_QUERIES]
    by_query = {(q["mods"], q["mnemonic"]): q for q in fixture["queries"]}
    assert by_query[("X", "LEA")]["hits"]
    # a query no variant supports says why instead of listing hits
    assert "unsatisfiable" in by_query[("E,STRONG,SYS,PRIVATE", None)]
