"""The time stamps the serve writes into records, and how it reads them back.

Every new stamp is UTC with an explicit ``Z`` (``2026-10-18T14:20:05Z``), so a reader in any zone
converts it to its own clock. Older records hold the writing serve's local wall time with no zone,
and nothing says which zone that was, so they keep the reading they always had: this serve's local
time, the same rule the web UI applies to a zone-less stamp.
"""
from __future__ import annotations

import datetime
import re
import time
from typing import Optional

FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# a date and a time to the minute at least: fromisoformat alone also reads a bare date, a week date
# or an hour, and would invent a time for junk metadata
_WHOLE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?(Z|[+-]\d{2}:\d{2})?")


def utc_stamp(t: Optional[float] = None) -> str:
    """The stamp for epoch seconds ``t``, or for now."""
    return time.strftime(FORMAT, time.gmtime(t))


def stamp_epoch(s) -> Optional[float]:
    """Epoch seconds of a stamp: a ``Z`` or an offset names its zone, and a zone-less stamp is
    local time. None for anything that is not an ISO stamp."""
    if not isinstance(s, str) or not _WHOLE.fullmatch(s.strip()):
        return None
    try:
        d = datetime.datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        try:
            return time.mktime(d.timetuple()) + d.microsecond / 1e6
        except (OverflowError, ValueError):
            return None
    return d.timestamp()


def stamp_key(s) -> float:
    """A sort key that orders stamps by the moment they name, whatever their form; unreadable ones
    sort first."""
    t = stamp_epoch(s)
    return t if t is not None else float("-inf")
