"""rsi_core.l2_policy: the L2 state a timed launch starts from and the preparation that makes it,
as KernelBox and KernelScope both read it."""
import pytest

from rsi_core.l2_policy import resolve_l2_mode


@pytest.mark.parametrize('options,expected', [
    ({}, 'memset_read'), ({'l2_dirty': False}, 'memset_read'),
    ({'l2_flush': True}, 'memset_read'), ({'l2_flush': False}, 'none'),
    ({'l2_dirty': True}, 'memset'),
    ({'l2_read_only': False}, 'memset_read'),
    ({'l2_read_only': True}, 'read'),
    *[({'l2_mode': m}, m) for m in ('read','none','memset','memset_read')],
])
def test_policy(options, expected):
    assert resolve_l2_mode(options) == expected


@pytest.mark.parametrize('options', [
    {'l2_mode': 'clean'}, {'l2_mode': True}, {'l2_mode': []},
    {'l2_mode': 'read', 'l2_dirty': False},
    {'l2_read_only': True, 'l2_dirty': True}, {'l2_flush': 'false'},
])
def test_invalid_policy(options):
    with pytest.raises(ValueError):
        resolve_l2_mode(options)


@pytest.mark.parametrize('options,expected', [
    ({}, ('full-clean', 'memset_read')),
    ({'l2_start': 'full-clean'}, ('full-clean', 'memset_read')),
    ({'l2_start': 'full-dirty'}, ('full-dirty', 'memset')),
    ({'l2_start': 'warm'}, ('warm', 'memset_read')),
    ({'l2_start': 'none'}, ('none', 'none')),
    # the l2_mode spellings are l2_start aliases that keep their operation
    ({'l2_start': 'memset_read'}, ('full-clean', 'memset_read')),
    ({'l2_start': 'read'}, ('full-clean', 'read')),
    ({'l2_start': 'memset'}, ('full-dirty', 'memset')),
    # and the old keys report the state they leave
    ({'l2_mode': 'read'}, ('full-clean', 'read')),
    ({'l2_mode': 'memset'}, ('full-dirty', 'memset')),
    ({'l2_flush': False}, ('none', 'none')),
    ({'l2_dirty': True}, ('full-dirty', 'memset')),
])
def test_l2_start_names_the_state_and_its_preparation(options, expected):
    from rsi_core.l2_policy import resolve_l2
    assert resolve_l2(options) == expected
    assert resolve_l2_mode(options) == expected[1]


@pytest.mark.parametrize('options,words', [
    ({'l2_start': 'invalidated'}, "NCU's start state"),
    ({'l2_start': 'clean'}, 'must be one of'),
    ({'l2_start': None}, 'must be one of'),
    ({'l2_start': 'warm', 'l2_mode': 'read'}, 'cannot be combined'),
    ({'l2_start': 'warm', 'l2_dirty': False}, 'cannot be combined'),
])
def test_bad_l2_start_refuses(options, words):
    from rsi_core.l2_policy import resolve_l2, wire_l2_keys
    with pytest.raises(ValueError, match=words):
        resolve_l2(options)
    with pytest.raises(ValueError, match=words):
        wire_l2_keys(options)


def test_l2_start_rides_the_wire():
    from rsi_core.l2_policy import wire_l2_keys
    assert wire_l2_keys({'l2_start': 'warm', 'benchtime': 1}) == {'l2_start': 'warm'}


@pytest.mark.parametrize('start,control', [('invalidated', 'all'), ('none', 'none')])
def test_ncu_takes_its_own_two_start_states(start, control):
    from rsi_core.l2_policy import NCU_L2_START_OF, ncu_cache_control
    assert ncu_cache_control(start) == control
    assert NCU_L2_START_OF[control] == start


@pytest.mark.parametrize('start', ['full-clean', 'full-dirty', 'warm', 'memset_read', 'x', None])
def test_ncu_refuses_the_states_it_cannot_give(start):
    from rsi_core.l2_policy import ncu_cache_control
    with pytest.raises(ValueError, match='under NCU'):
        ncu_cache_control(start)


@pytest.mark.parametrize('bench,prep', [
    ({'l2_mode': 'memset_read', 'l2_prep': 2}, 2),
    ({'l2_mode': 'memset_read'}, 1),         # from before the echo: the plain sweep
    ({'l2_mode': 'memset'}, 1),
    ({'l2_mode': 'none'}, None),             # no prep ran: nothing to differ
    ({'l2_prep': 'fallback', 'median_ms': 1.0}, 'fallback'),
    ({}, None), (None, None),
])
def test_l2_prep_of_reads_the_echo_or_the_old_default(bench, prep):
    from rsi_core.l2_policy import l2_prep_of
    assert l2_prep_of(bench) == prep


def test_a_prep_mismatch_is_one_line_and_only_between_two_preps():
    from rsi_core.l2_policy import l2_prep_mismatch
    assert l2_prep_mismatch(2, 2) is None
    assert l2_prep_mismatch(None, 2) is None and l2_prep_mismatch(1, None) is None
    for a, b in ((1, 2), (2, 'fallback')):
        msg = l2_prep_mismatch(a, b)
        assert msg and 'protocol 10' in msg and '\n' not in msg
        assert str(a) in msg and str(b) in msg


def test_the_default_stays_off_the_wire():
    """The default (l2_dirty false) sends nothing; a legacy key that asks for something else rides
    the wire as written, and a malformed one refuses."""
    from rsi_core.l2_policy import wire_l2_keys as w
    assert w({}) == {} and w({"l2_dirty": False}) == {}
    assert w({"l2_dirty": True}) == {"l2_dirty": True}
    assert w({"l2_flush": False}) == {"l2_flush": False}
    assert w({"l2_mode": "read"}) == {"l2_mode": "read"}
    with pytest.raises(ValueError):
        w({"l2_dirty": 1})
    with pytest.raises(ValueError):
        w({"l2_mode": "read", "l2_dirty": True})
