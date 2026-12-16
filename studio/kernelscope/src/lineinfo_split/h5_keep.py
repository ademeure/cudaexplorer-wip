"""The workspace's "Keep previous H5" count, read from its settings.json: how many previous runs' .h5
each kernel keeps besides its newest run's (serve/run_h5.py prunes by it). It lives outside the serve
so the launch package can say how long a run's .h5 lasts (launch/roots.py:h5_lifetime_of).
"""
from __future__ import annotations

import json
import os
from typing import Optional

# settings.json key, "Keep previous H5": how many previous runs' .h5 each kernel keeps besides its
# newest run's, a count from 0, or true for every run's, under the person's size limit alone
# (keep_count). Unbounded, the old runs' .h5 would dominate the storage, so the default keeps one,
# and the count is per kernel
KEEP_PREVIOUS_SETTING = "keep_previous_h5"
# the count where none is chosen, or false is stored (the old checkbox off): one previous run, so each
# kernel keeps the .h5 of its two newest runs, as before the count
DEFAULT_KEEP_PREVIOUS = 1
# The largest count a count setting takes: 2**53 - 1, the page's Number.MAX_SAFE_INTEGER, the most it shows
# exactly (webui/settings.js countAccepts). A save past it is refused (serve/run_h5.py _refuse_past_most), and
# a count stored before that refusal reads as this most (bounded), which keeps or saves as much as it did,
# so the page never shows such a count as the default.
MOST_COUNT = 2 ** 53 - 1


def is_count(v, least: int = 0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= least


def bounded(v):
    """A stored setting's value with a count past MOST_COUNT read as MOST_COUNT, and any other value as it is."""
    return MOST_COUNT if is_count(v) and v > MOST_COUNT else v


def settings_of(data_dir: Optional[str]) -> dict:
    """The workspace's settings.json, or {} when it is missing or unreadable."""
    if data_dir:
        try:
            with open(os.path.join(data_dir, "settings.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            pass
    return {}


def ceiling_of(d: dict, key: str):
    """The server's value of ``key`` that a person's serve keeps (``server_values``,
    personal_backend.py:keep_cheaper), a count, or None where there is none: the owner's serve, or
    a ceiling of every value."""
    got = d.get("server_values")
    cap = got.get(key) if isinstance(got, dict) else None
    return bounded(cap) if is_count(cap) else None


def keep_count(data_dir: Optional[str] = None) -> Optional[int]:
    """How many previous runs' .h5 each kernel keeps besides its newest run's, or None for every one:
    the workspace's own count (true is every one; false or none is DEFAULT_KEEP_PREVIOUS), and on a
    person's serve never more than the server's ceiling, so a ceiling that fell below a stored count
    holds at once."""
    d = settings_of(data_dir)
    own = bounded(d.get(KEEP_PREVIOUS_SETTING))
    mine = None if own is True else own if is_count(own) else DEFAULT_KEEP_PREVIOUS
    cap = ceiling_of(d, KEEP_PREVIOUS_SETTING)
    if cap is None:
        return mine
    return cap if mine is None else min(mine, cap)


def keep_limit(data_dir: Optional[str] = None) -> Optional[int]:
    """The most a person's count may be here (their serve's ceiling), or None for no ceiling."""
    return ceiling_of(settings_of(data_dir), KEEP_PREVIOUS_SETTING)
