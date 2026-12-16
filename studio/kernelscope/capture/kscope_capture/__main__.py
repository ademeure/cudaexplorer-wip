"""``python -m kscope_capture run script.py …`` / ``push`` / ``hooks``."""
import sys

from .cli import main

sys.exit(main())
