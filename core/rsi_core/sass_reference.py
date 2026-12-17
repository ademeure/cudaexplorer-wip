"""Read the installed inline SASS reference. The standalone installer can load this file alone."""
import json
import os
import stat
from pathlib import Path


def read_sass_reference(path: Path, uid: int, *, require_0444: bool = False) -> bytes:
    """Check the same file whose bytes the front embeds in a script. The installer also checks
    the exact mode it publishes. An unusable reference raises OSError in either reader."""
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=opener) as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file")
        if info.st_uid != uid:
            raise PermissionError("wrong owner")
        if require_0444 and stat.S_IMODE(info.st_mode) != 0o444:
            raise PermissionError("expected mode 0444")
        if info.st_mode & 0o022:
            raise PermissionError("writable by group or others")
        body = source.read()
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise OSError("invalid reference JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise OSError("expected a JSON object with an 'entries' key holding an array")
    return body
