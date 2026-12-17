"""The ``stated_ancestors`` fixture, for the tests of ``rsi_core.private_tmp``'s fallback to the user's cache in
every unit (``from tmp_ancestors import stated_ancestors``).

The fallback refuses a cache under any directory, up to /, that another user owns or that others can write without
the sticky bit. A test that makes the fallback succeed puts the cache in its tmp_path, so the rule also meets the
machine's own directories above tmp_path, and under a TMPDIR below a directory another account owns (a shared data disk
mounted by an admin account, say) no such test could pass. With this fixture a test states those directories
instead, and the rule still meets every directory the test builds."""
import os
import stat

import pytest


@pytest.fixture
def stated_ancestors(tmp_path, monkeypatch):
    """Each directory strictly above tmp_path stats as root's, mode 0755, as / does, unless the test states it
    otherwise in the dict this yields ({path: (uid, mode)}). tmp_path, everything in it, and an open file descriptor
    stat as they are."""
    real, top, stated = os.stat, str(tmp_path), {}

    def stat_above(p, *args, **kwargs):
        st = real(p, *args, **kwargs)
        path = None if isinstance(p, int) else os.fspath(p)
        if not isinstance(path, str) or not top.startswith(path.rstrip("/") + "/"):
            return st
        cls, (fields, rest) = st.__reduce__()    # rest: st_mtime_ns, st_blksize and the other unnumbered fields
        fields = list(fields)
        fields[stat.ST_UID], fields[stat.ST_MODE] = stated.get(path, (0, stat.S_IFDIR | 0o755))
        return cls(tuple(fields), rest)
    monkeypatch.setattr(os, "stat", stat_above)
    return stated
