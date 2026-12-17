"""A modifier witness starts from its variant's known-good encodings (the certified default, then the
generated examples of the arch's witness file) before the schema's base word."""
from pathlib import Path
from types import SimpleNamespace

import pytest

ISA = Path(__file__).resolve().parents[2] / "sass-isa"


@pytest.fixture
def W(monkeypatch):
    for p in (ISA, ISA / "tools"):
        monkeypatch.syspath_prepend(str(p))
    from viewer.server import witness
    return witness


def _file(W, monkeypatch, entries):
    monkeypatch.setattr(W, "_witnesses", lambda app, arch=None: entries if arch == "sm_100a" else {})


def test_seeds_are_the_certified_default_then_the_generated_words(W, monkeypatch):
    _file(W, monkeypatch, {"vk": {"default": {"ic_hex": "0x10", "certified": True},
                                  "generated": ["0x10", "0x20", "not hex", None, "0x30", "0x40", "0x50"]}})
    assert W._witness_seeds(None, "sm_100a", "vk") == [0x10, 0x20, 0x30, 0x40]
    assert W._witness_seeds(None, "sm_100a", "other") == []
    assert W._witness_seeds(None, "sm_120a", "vk") == [], "another arch's file, not this one's"


def test_an_uncertified_default_is_no_seed(W, monkeypatch):
    _file(W, monkeypatch, {"vk": {"default": {"ic_hex": "0x10", "certified": False}, "generated": ["0x20"]}})
    assert W._witness_seeds(None, "sm_100a", "vk") == [0x20]


def test_a_witness_tries_each_seed_before_the_base_word(W, monkeypatch):
    _file(W, monkeypatch, {"vk": {"default": {"ic_hex": "0x10", "certified": True}, "generated": ["0x20"]}})
    tried = []
    monkeypatch.setattr(W, "_modifier_source_ic",
                        lambda app, schema, asm, source, base_ic=None: tried.append((source["schema_key"], base_ic)))
    app = SimpleNamespace(arch_ctx=lambda arch: {"schema": {"variants": {}}, "asm": None})
    got = W._modifier_witness_one(app, {"arch": "sm_100a", "token": "X", "op": "OP", "sources": [
        {"kind": "constant", "schema_key": "vk", "token": "X"}, {"kind": "constant", "schema_key": "bare", "token": "X"}]})
    assert tried == [("vk", 0x10), ("vk", 0x20), ("vk", None), ("bare", None)]
    assert got["status"] == "inconclusive"
