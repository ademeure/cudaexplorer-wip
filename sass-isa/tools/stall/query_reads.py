"""Record and validate the floor queries a scoped computation actually consumed."""
import contextlib
import contextvars
import functools

_ACTIVE = contextvars.ContextVar('stall_query_reads', default=())
# True while ``current`` asks a recording's queries again: no memo may answer them then
_CHECKING = contextvars.ContextVar('stall_query_reads_checking', default=False)


class _Reads(list):
    def __init__(self):
        super().__init__()
        self.seen = set()


@contextlib.contextmanager
def recording():
    reads = _Reads()
    token = _ACTIVE.set((*_ACTIVE.get(), reads))
    try:
        yield reads
    finally:
        _ACTIVE.reset(token)


def note(reads):
    if not _ACTIVE.get():
        return
    from predict_stall import _memo_arg
    for read in reads:
        function, args, kwargs, answer = read
        try:
            key = (function, id(args[0]), _memo_arg(args[1:]),
                   tuple((name, _memo_arg(value)) for name, value in kwargs.items()),
                   type(answer), answer)
            hash(key)
        except (TypeError, IndexError):
            key = object()
        for outer in _ACTIVE.get():
            if key not in outer.seen:
                outer.seen.add(key)
                outer.append(read)


def tracked(function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        answer = function(*args, **kwargs)
        if _ACTIVE.get():
            note(((function, args, kwargs, answer),))
        return answer
    return call


def checking():
    """Whether ``current`` is asking a recording's queries again in this context."""
    return _CHECKING.get()


def current(reads):
    token = _ACTIVE.set(())
    checking_token = _CHECKING.set(True)
    try:
        for function, args, kwargs, answer in reads:
            try:
                actual = function(*args, **kwargs)
            except Exception:
                return False
            if type(actual) is not type(answer) or actual != answer:
                return False
        return True
    finally:
        _CHECKING.reset(checking_token)
        _ACTIVE.reset(token)


def owner_key(owner):
    """Slot replacements change a bound floor query's meaning; map edits are checked by replay."""
    from barrier_flow import _Snap
    names = set()
    for cls in type(owner).__mro__:
        slots = getattr(cls, '__slots__', ())
        names.update((slots,) if isinstance(slots, str) else slots)
    values = [getattr(owner, name, None) for name in sorted(names)]
    return _Snap((owner, *values))
