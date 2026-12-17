"""The agent guides both MCP servers serve (kerneltools.guides): each is whole, its maintainer notes stay
out of the served text, and every bracketed record key it cites is one the shipped uarch wiki holds."""
import re
from pathlib import Path

import pytest

from kerneltools import guides

ROOT = Path(__file__).resolve().parents[2]


def _shipped_keys():
    text = "".join(p.read_text(encoding="utf-8")
                   for p in [*ROOT.glob("uarch-wiki/*.md"), *ROOT.glob("agent-wiki/**/*.md")])
    return set(re.findall(r"\b[ER]0\d{3}\b", text))


def test_every_guide_is_served_whole_without_its_maintainer_notes():
    for name in guides.GUIDES:
        text = guides.text(name)
        assert text.startswith("# ") and len(text) > 10_000, name
        assert "<!--" not in text, name


def test_the_served_text_drops_a_maintainer_note():
    assert guides.served("a <!-- why -->\nb") == "a b\n"


@pytest.mark.tree_scan
def test_every_cited_record_ships():
    shipped = _shipped_keys()
    for name in guides.GUIDES:
        raw = (guides.GUIDES_DIR / f"{name}.md").read_text(encoding="utf-8")
        missing = set(re.findall(r"\b[ER]0\d{3}\b", raw)) - shipped
        assert not missing, (name, sorted(missing))
