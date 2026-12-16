"""The numeric parts of a personal Studio start that can travel in a status reply."""
from __future__ import annotations

import math

_SECONDS = (
    "image_s", "container_to_app_s", "settings_s", "lease_s", "clocks_s", "volume_reload_s",
    "restore_checks_s", "manifest_s", "manifest_read_s", "prepare_store_s", "path_check_s",
    "unpack_s", "archive_read_s", "archive_wait_s", "archive_verify_s", "archive_decode_s",
    "copy_files_s", "metadata_s", "restore_s", "seed_examples_s",
    "viewer_s", "serves_s", "door_s", "total_s",
)


def _duration(value):
    return type(value) in (int, float) and 0 <= value < 1e9 and math.isfinite(value)


def fields(record) -> dict:
    """Exclude absolute clocks, paths, errors, arbitrary extra fields and non-finite values."""
    if not isinstance(record, dict):
        return {}
    out = {k: record[k] for k in _SECONDS if _duration(record.get(k))}
    for k in ("restored_files", "packed_files", "archive_bytes"):
        if type(record.get(k)) is int and 0 <= record[k] < 1e9:
            out[k] = record[k]
    return out


def report(boot: dict) -> dict:
    """Report overlapping server work as intervals. A restored process may have old clocks."""
    out = fields(boot)
    clock = boot.get("clock")
    if not isinstance(clock, dict):
        return out
    start = clock.get("container_start")
    for key, label in (("image_ready", "image_s"), ("app_ready", "container_to_app_s")):
        end = clock.get(key)
        if (type(start) in (int, float) and type(end) in (int, float)
                and 0 < start <= end < 1e11 and _duration(end - start)):
            out[label] = round(end - start, 4)
    return out
