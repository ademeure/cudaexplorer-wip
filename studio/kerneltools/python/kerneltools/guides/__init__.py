"""Agent guides that both MCP servers serve as help topics: KernelScope's ``help {topic}`` and
KernelBox's ``kbox_help(topic)``. An agent that has only the MCP reads these, never the repo.

Each guide is ``<name>.md`` beside this module. HTML comments in it (``<!-- ... -->``) are notes for
the people who maintain it, such as the record a fact comes from, and are cut from the served text.
"""
from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Optional

GUIDES_DIR = Path(__file__).resolve().parent

#: Each guide's name and the one line a topic list shows for it.
GUIDES = {'sass': 'Editing and scheduling SASS', 'b200': 'Choosing a B200 or B300 target', 'sm100a': 'Tensor memory on Blackwell', 'sm120': 'Working with sm_120a'}

_MAINTAINER_NOTE = re.compile(r"<!--.*?-->\n?", re.S)


def served(raw: str) -> str:
    """A guide's source text as an agent reads it: without its maintainer notes."""
    return _MAINTAINER_NOTE.sub("", raw).strip() + "\n"


@functools.lru_cache(maxsize=None)
def text(name: str) -> str:
    """The served text of guide ``name``."""
    if name not in GUIDES:
        raise KeyError(f"no agent guide {name!r}; guides: {', '.join(GUIDES)}")
    return served((GUIDES_DIR / f"{name}.md").read_text(encoding="utf-8"))


def sass_atlas_chapters():
    """Return the SASS Atlas chapter slugs and `(slug, title, aliases)` metadata."""
    from .. import sass_atlas
    return sass_atlas.CHAPTERS


def sass_atlas_chapter(name: Optional[str] = None) -> str:
    """Return the overview or one chapter of the packaged SASS Instruction Atlas."""
    from .. import sass_atlas
    if not name or name.strip().lower() in ("", "overview", "index", "00_index", "00"):
        return sass_atlas.overview_text()
    return sass_atlas.chapter_text(name)


def sass_atlas_cheat_sheet(arch: Optional[str] = None) -> str:
    """Return the single-file, arch-tailored SASS Atlas cheat sheet for paired folders."""
    from .. import sass_atlas
    return sass_atlas.cheat_sheet_markdown(arch)


def sass_atlas_startup_card(arch: Optional[str] = None) -> str:
    """Return the compact Tier-0 (~350-token) startup card for ``arch``."""
    from .. import sass_atlas
    return sass_atlas.startup_card(arch)


def sass_atlas_recipe(name: Optional[str] = None, arch: Optional[str] = None) -> dict:
    """Query the packaged `kerneltools/sass-recipes@1` Ninja SASS recipe catalog."""
    from .. import sass_atlas
    return sass_atlas.recipe_query(recipe=name, arch=arch)


def isa_skim_query(**kwargs):
    """Query the packaged `sass-isa/isa-skim@2` digest via stdlib only."""
    from .. import sass_atlas
    return sass_atlas.skim_query(**kwargs)


def isa_skim_markdown(result: dict) -> str:
    """Format an `isa_skim_query()` result dictionary as compact Markdown."""
    from .. import sass_atlas
    return sass_atlas.skim_markdown(result)
