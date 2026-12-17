#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.3", "zstandard==0.25.0"]
# ///
"""Start the ISA Viewer.

Run `uv run local.py --viewer` from the checkout root. The launcher sets
the import paths and chooses the available tools. For a local assembler,
see docs/local.md. Environment settings are listed in server/config.py.
"""
import importlib.util
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(_HERE))       # sass-isa/: `viewer.server`
from viewer.server.config import canonical_arch as _canonical_arch  # noqa: E402,F401
from viewer.server import config as _config  # noqa: E402
if __name__ == "__main__":
    # Pin every engine name to the checked pinned copy, unless one is already set, before the app
    # loads. rsi_core.paths.sass_bin reads the names at each use, not when a client is imported.
    sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "tools"))
    import pinned_engine as _pinned  # noqa: E402
    _note = _pinned.serve_env()
    if _note:
        print(f"serve.py: {_note}", file=sys.stderr)
if __name__ == "__main__" and "--check-config" in sys.argv:
    raise SystemExit(_config.main(sys.argv[1:]))  # Settings only; no server.
if __name__ == "__main__":
    _spec = importlib.util.spec_from_file_location("viewer_server_app", os.path.join(_HERE, "server", "app.py"))
    _app = sys.modules["viewer_server_app"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_app)
    raise SystemExit(_app.main(sys.argv[1:]))
