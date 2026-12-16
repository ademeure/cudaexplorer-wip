"""Serve the source build without inheriting evidence for any earlier binary."""
from pathlib import Path
import ruler

SASS_ISA = Path(__file__).resolve().parents[1]


class Refused(RuntimeError):
    pass


def find_pin():
    """This build carries its own engine identity and no separate private pin."""
    return None


def pinned_pair(pin_path):
    raise Refused("only the standalone assembler was compared with the reference engine")


def engine_label(sha, pin_path=None):
    if sha == ruler.GENERATIONS["source"]["sass"]:
        return f"standalone assembler ({sha[:12]})"
    return f"unverified assembler ({sha[:12]})"


def fix_hint(want, served=False):
    return None


def serve_env():
    """The installer sets SASS_SERVE_BIN to the checked executable."""
    return None
