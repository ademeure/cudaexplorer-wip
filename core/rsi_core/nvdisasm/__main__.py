"""CLI entry point for ``python3 -m rsi_core.nvdisasm``."""
from __future__ import annotations

import sys

from .parse import _main

if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
