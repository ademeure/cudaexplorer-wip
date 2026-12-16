"""Caps, aliases and the request refusal every run module shares."""
from __future__ import annotations

import json

# The caps and envelopes are the launch package's (plan_file resolves the same launches).
from ...launch.base import RUN_MAX_TOTAL_BYTES, RUN_DEFAULT_TOL, size_text  # noqa: F401
from ...launch.refusal import bad_request, codeless_refusal, req400  # noqa: F401
from .. import launch_spec as _launch_spec_mod


_RUN_SCHEMA = "lineinfo-split/sassrun@1"


# The per-kernel launch-spec store (serve/launch_spec.py owns the file): every
# successful non-dry run remembers its launch keys, a later request inherits the
# ones it omits, the reply lists them as "stored_launch", and
# "stored_launch": false bypasses read and write.
_LAUNCH_SPEC_INHERITED = _launch_spec_mod.INHERITED_KEYS
_launch_spec_path = _launch_spec_mod.store_path
_load_launch_specs = _launch_spec_mod.load_store
_remember_launch_spec = _launch_spec_mod.remember


def _read_json(path):
    with open(path) as f:
        return json.load(f)
