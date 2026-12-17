"""The one rule both the self-host and the gateway tests use for tests that need Linux: a test marked
``@pytest.mark.linux`` is skipped on macOS, with one reason, and runs everywhere else."""
import sys

import pytest

REASON = ("needs Linux: GNU cp and rm, /proc, ss, the 127.0.0.2 loopback address, Landlock or systemd, "
          "which the self-hosted studio and its gateway run on")


def register(config) -> None:
    config.addinivalue_line("markers", f"linux: {REASON}")


def skip_on_macos(items) -> None:
    if sys.platform != "darwin":
        return
    for item in items:
        if item.get_closest_marker("linux") and not item.get_closest_marker("skip"):
            item.add_marker(pytest.mark.skip(reason=REASON))
