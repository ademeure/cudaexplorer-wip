"""rsi_core.spans: library code marks steps, and only a host that installed a sink records them."""

import contextlib
import time

import pytest

from rsi_core import spans


@pytest.fixture(autouse=True)
def _no_sink():
    """Each test starts with no sink and leaves the one it found, such as the stages collector's, which
    later tests in the same process rely on."""
    found = spans._span, spans._add
    spans.set_sink(None, None)
    yield
    spans.set_sink(*found)


def test_with_no_sink_a_span_is_one_shared_null_context_and_add_does_nothing():
    first, second = spans.span("a"), spans.span("b")
    assert first is second
    with first as got:
        assert got is None
    spans.add("wait", 12.5)


def test_an_installed_sink_sees_every_span_and_wait_by_name():
    seen = []

    @contextlib.contextmanager
    def record(name):
        seen.append(("enter", name))
        yield
        seen.append(("exit", name))

    spans.set_sink(record, lambda name, ms: seen.append(("add", name, ms)))
    with spans.span("outer"):
        with spans.span("inner"):
            spans.add("slot_wait", 3.0)
    assert seen == [("enter", "outer"), ("enter", "inner"), ("add", "slot_wait", 3.0),
                    ("exit", "inner"), ("exit", "outer")]


def test_a_sink_that_raises_never_breaks_the_step_it_times():
    def broken(*_a):
        raise RuntimeError("sink down")

    spans.set_sink(broken, broken)
    ran = []
    with spans.span("step"):
        ran.append(True)
    spans.add("wait", 1.0)
    assert ran == [True]


def test_clearing_the_sink_stops_recording():
    seen = []
    spans.set_sink(lambda name: (seen.append(name), contextlib.nullcontext())[1], None)
    with spans.span("one"):
        pass
    spans.set_sink(None, None)
    with spans.span("two"):
        pass
    assert seen == ["one"]


def test_a_sink_whose_enter_or_exit_raises_neither_fails_the_step_nor_replaces_its_error():
    class Broken:
        def __init__(self, where):
            self.where = where

        def __enter__(self):
            if self.where == "enter":
                raise RuntimeError("enter down")

        def __exit__(self, *exc):
            if self.where == "exit":
                raise RuntimeError("exit down")
            return True                        # a sink that would swallow the step's error

    for where in ("enter", "exit"):
        spans.set_sink(lambda name, w=where: Broken(w), None)
        ran = []
        with spans.span("step"):
            ran.append(where)
        assert ran == [where]
        with pytest.raises(ValueError, match="the step's own"):
            with spans.span("step"):
                raise ValueError("the step's own")


def test_the_steps_cancellation_wins_over_a_sink_whose_exit_raises_a_base_exception():
    import asyncio

    class Closing:
        def __enter__(self):
            pass

        def __exit__(self, *exc):
            raise GeneratorExit

    spans.set_sink(lambda name: Closing(), None)
    with pytest.raises(asyncio.CancelledError):
        with spans.span("step"):
            raise asyncio.CancelledError


def test_with_no_sink_cpu_now_reads_no_clock_and_add_cpu_does_nothing():
    assert spans.cpu_now() is None
    spans.add_cpu("step", None, 10)
    spans.add_cpu("step", 0.0, 10)


def test_add_cpu_reports_the_processs_cpu_over_a_step_at_most_its_wall():
    seen = []
    spans.set_sink(None, lambda name, ms: seen.append((name, ms)))
    since = spans.cpu_now()
    end = time.process_time() + 0.02
    while time.process_time() < end:          # 20 ms of CPU
        pass
    spans.add_cpu("step", since, 1000)
    spans.add_cpu("short", since, 5)          # a row never claims more CPU than its step's wall
    assert [name for name, _ in seen] == ["step:cpu", "short:cpu"]
    assert 20 <= seen[0][1] < 1000 and seen[1][1] == 5


def test_a_cpu_span_asks_its_sink_for_the_cpu_row_and_a_sink_that_cannot_just_times_it():
    asked = []

    @contextlib.contextmanager
    def with_cpu(name, cpu=False):
        asked.append((name, cpu))
        yield

    spans.set_sink(with_cpu, None)
    with spans.span("parse:fresh", cpu=True):
        pass
    with spans.span("parse:deps"):
        pass
    assert asked == [("parse:fresh", True), ("parse:deps", False)]
    timed = []
    spans.set_sink(lambda name: (timed.append(name), contextlib.nullcontext())[1], None)
    ran = []
    with spans.span("parse:fresh", cpu=True):
        ran.append(True)
    assert timed == ["parse:fresh"] and ran == [True]


def test_a_cpu_row_rides_the_wait_sink_so_one_that_raises_never_breaks_the_step():
    def broken(*_a):
        raise RuntimeError("sink down")

    spans.set_sink(None, broken)
    spans.add_cpu("step", spans.cpu_now(), 10)
