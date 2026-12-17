"""standin: a stand-in built from the real class keeps up with it, refuses names the real class lacks,
never runs a descriptor while it is built, and never changes the real class's state."""
import functools
from types import SimpleNamespace

import pytest

from standin import standin, standin_class


class _Pool:
    """A real class with the shapes stand-ins meet: a default, a method that reads an attribute only
    __init__ sets, a property, and an __init__ and __del__ that must never run."""

    workers = 2

    def __init__(self, path):
        raise AssertionError("the stand-in ran the real __init__")

    def __del__(self):
        raise AssertionError("the stand-in ran the real __del__")

    def extra_env(self):
        return {"DIR": self._dir, "WORKERS": str(self.workers)}

    @property
    def size(self):
        return self.workers * 10


def test_an_override_the_real_class_lacks_is_refused():
    with pytest.raises(TypeError) as err:
        standin(_Pool, _dri="/b")
    assert "'_dri'" in str(err.value) and "_Pool" in str(err.value)


def test_an_extra_name_is_accepted_and_methods_read_the_overrides():
    pool = standin(_Pool, extra=("_dir",), _dir="/b")
    assert pool.extra_env() == {"DIR": "/b", "WORKERS": "2"}
    with pytest.raises(AttributeError, match="name it in extra="):
        standin(_Pool).not_a_pool_name


def test_a_property_with_a_side_effect_is_not_run_while_building():
    ran = []

    class Real:
        @property
        def costly(self):
            ran.append("costly")
            return 1

        @property
        def other(self):
            ran.append("other")
            return 2

    s = standin(Real, costly=5)
    assert ran == [], "building the stand-in evaluated a property"
    assert s.costly == 5 and ran == [], "an overridden property still ran"
    assert s.other == 2 and ran == ["other"], "an untouched property should run when read"
    standin_class(Real)
    assert ran == ["other"]


def test_a_new_attribute_on_the_real_class_reaches_the_stand_in():
    # the drift this helper exists to stop: the code under test starts reading an attribute that a
    # later change added to the real class, and a hand-written stand-in does not have it
    class Real:
        gpu = "H100"

        def label(self):
            return self.gpu

    def code_under_test(obj):
        return (obj.label(), obj.gpu_count)

    hand_written = SimpleNamespace(gpu="B200", label=lambda: "B200")
    Real.gpu_count = property(lambda self: 1)   # the land that adds what the code now reads
    with pytest.raises(AttributeError):
        code_under_test(hand_written)
    assert code_under_test(standin(Real, gpu="B200")) == ("B200", 1)

    class Session(standin_class(Real)):
        def __init__(self, gpu):
            self.gpu = gpu

    assert code_under_test(Session("B300")) == ("B300", 1)


def test_a_stand_in_class_body_is_checked_like_overrides():
    with pytest.raises(TypeError, match="'extra_envv'"):
        class _Typo(standin_class(_Pool)):
            def extra_envv(self):
                return {}

    class Workers(standin_class(_Pool, extra=("calls",))):
        calls = 0

        def __init__(self, d):
            self._dir = d

        def extra_env(self):
            Workers.calls += 1
            return {"DIR": self._dir}

    pool = Workers("/b")
    assert pool.extra_env() == {"DIR": "/b"} and Workers.calls == 1
    assert pool.size == 20, "the real property runs against the stand-in's real default"


def test_a_real_method_on_the_stand_in_leaves_the_real_class_state_alone():
    class Registry:
        _live = {}
        _order = []
        _seen = set()

        def register(self, key):
            self._live[key] = 1
            self._order.append(key)
            self._seen.add(key)

    s = standin(Registry)
    s.register("x")
    assert (Registry._live, Registry._order, Registry._seen) == ({}, [], set())
    assert s._live == {"x": 1}


def test_names_that_share_one_container_share_one_copy():
    class Real:
        primary = {}
        alias = primary
        items = []
        more = items

        def put(self, key):
            self.primary[key] = 1
            self.items.append(key)
            return self.alias.get(key), list(self.more)

    assert standin(Real).put("x") == (1, ["x"])
    assert Real.primary == {} and Real.items == []


def test_a_property_that_raises_attribute_error_runs_once_and_names_its_class():
    runs = []

    class Base:
        @property
        def mps_partition(self):
            runs.append(1)
            return self._mps                    # only the real __init__ sets it

    class Real(Base):
        pass

    assert getattr(standin(Real), "mps_partition", None) is None
    assert len(runs) == 1, f"a getattr probe ran the property {len(runs)} times"
    with pytest.raises(AttributeError, match="mps_partition is defined by .*Base, but reading"):
        standin(Real).mps_partition

    class Sub(standin_class(Real, extra=("q",))):
        @property
        def q(self):
            return self._missing

    with pytest.raises(AttributeError, match="q is defined by .*Sub, but reading"):
        Sub().q


def test_a_slot_is_left_out_and_a_probe_gets_its_default():
    class Slotted:
        __slots__ = ("a",)

    assert getattr(standin(Slotted), "a", "default") == "default"
    assert standin(Slotted, a=1).a == 1


def test_methods_false_keeps_getattr_probes_on_their_defaults():
    # code that probes an optional method with a default must keep its default on a partial
    # stand-in, while the real class's values and properties still reach it
    class Real:
        slack = 0

        def report(self):
            return sorted(self._bufs)           # state only the real __init__ sets

        @functools.lru_cache(maxsize=None)
        def cached(self):
            return self._bufs

        later = functools.partialmethod(report)

        def loop(self):
            return self.slack + 1

        @property
        def gpu_count(self):
            return 1

    class Partial(standin_class(Real, methods=False)):
        loop = Real.loop                        # borrowed on purpose

    s = Partial()
    for name in ("report", "cached", "later"):
        assert getattr(s, name, None) is None, name
    assert (s.loop(), s.gpu_count, s.slack) == (1, 1, 0)
    with pytest.raises(AttributeError):
        standin(Real).report()


def test_a_slot_hides_a_base_property_of_the_same_name():
    class Base:
        @property
        def value(self):
            raise AssertionError("the base property ran, but the real class's slot hides it")

    class Real(Base):
        __slots__ = ("value",)

    assert getattr(standin(Real), "value", "dflt") == "dflt"


def test_a_property_patched_onto_a_stand_in_class_keeps_probes_on_their_defaults():
    class Real:
        pass

    Fake = standin_class(Real, extra=("optional",))

    def optional(self):
        raise AttributeError("not set up")

    Fake.optional = property(optional)
    assert getattr(Fake(), "optional", None) is None
    with pytest.raises(AttributeError, match="is defined by"):
        Fake().optional
