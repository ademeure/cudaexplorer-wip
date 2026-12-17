"""Clock: the time module as one module under test sees it, with the test's own clock or sleep in place of some of
its names. It lives in testing/, which every tier leg has on its path (tier.leg_pythonpath); a test
file that also runs another way (a child process, a unit with no tier leg) puts testing/ on sys.path itself.

A test that moves a module's clock, or skips its sleeps, sets a Clock as that module's `time`, so that module alone
reads the fake:

    monkeypatch.setattr(frontdoor, "time", Clock(time=lambda: now + 8 * DAY))
    monkeypatch.setattr(operation_budget, "time", Clock(sleep=sleeps.append))

Replacing `frontdoor.time.time` or `kbox_client.time.sleep` instead replaces the time module's own name, which every
module in the process shares: the module's neighbours, the threads the test starts, the standard library's own waits
(subprocess's) and the test's helpers read the fake too, and a frozen clock stays frozen for as long as the test runs.
The Clock goes on the module that reads the clock or sleeps, which is not always the one the test calls; a test that
means to move two modules' clocks gives each its own Clock. testing/test_time_patches.py keeps the process-wide
replacement out of every unit's tests."""
import time


class Clock:
    """The time module, but for the names given: ``Clock(time=fn)`` answers ``.time()`` with ``fn()``, and ``.sleep``,
    ``.monotonic``, ``.strftime`` and every name not given are the real module's. A name the time module lacks is
    refused, so a misspelt one cannot leave the module on the real clock unnoticed."""

    def __init__(self, **fakes):
        unknown = sorted(set(fakes) - set(dir(time)))
        if unknown:
            raise TypeError(f"the time module has no {unknown}")
        self.__dict__.update(fakes)

    def __getattr__(self, name):
        return getattr(time, name)
