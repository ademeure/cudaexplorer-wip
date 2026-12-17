"""Work that a server's calls share, one or a few at a time, waited for on the event loop.

A call that waits for the server's one compile slot (disassemble_kernel), its one SASS edit
(sass_resize, sass_textedit) or one of its places for a SASS read (sass_analyze, sass_reschedule)
waits on the event loop, never on one of the loop's worker threads, which every run's GPU call
needs. It costs nothing while it waits. Every call stands in one line, in the order it came, a call
that finds the slot free included, and only the call whose turn it is goes: when the slot is free,
it runs its attempt on a worker. The call that gives the slot back, or leaves the line, wakes the
next. Each waiting call also looks again every LOOK_S, for a slot whose lock was given back some
other way. A person may keep at most PERSON_MOST_WAITING calls waiting in a Slot's line, the one
whose turn it is not counted.

A Slot is one place, and its turn is the first call's in line. Places are a few, and a call's turn
is the first in line that may take a free one: a caller may take more than its share of them while
no other caller short of its share waits (Places).

One Slot or Places serves the calls of one event loop, the server's.
"""
import asyncio
import collections
import threading
import time

#: How often a waiting call looks at the slot when nothing woke it (s).
LOOK_S = 5.0
#: How many calls one person may keep waiting in a slot's line; one more is refused as busy.
PERSON_MOST_WAITING = 4
#: What an attempt answers when the slot's lock was taken some other way: the call waits again,
#: keeping its place.
TAKEN = object()
#: What Places.run answers when no place came to the call before its wait ran out.
NONE_FREE = object()


class Busy(RuntimeError):
    """A call refused because the work it waits for is taken (its words start "busy:"): a refusal
    (app._outcome), which the caller may send again later, not a failure of the server."""

    code = "busy"


class Slot:
    """``lock``, a threading.Lock held while the work runs on its worker thread, and the line of
    calls that wait for it. ``what`` names it in a busy refusal."""

    def __init__(self, lock: threading.Lock, what: str):
        self.lock = lock
        self.what = what
        self._guard = threading.Lock()            # the line, and the lock's hand-back
        self._line = collections.deque()          # each call's place (asyncio.Event), in order
        self._waiting_by = collections.Counter()  # how many calls each person has waiting
        self._loop = None                         # the loop the line's calls wait on

    def take(self) -> bool:
        """Take the slot if it is free, without waiting: on the worker thread that will use it."""
        return self.lock.acquire(blocking=False)

    def give_back(self) -> None:
        """Give the slot back and wake the first call in line: from any thread."""
        with self._guard:
            self.lock.release()
            loop = self._loop if self._line else None
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._wake_first)
            except RuntimeError:            # the loop has closed: its calls are gone
                pass

    def _wake_first(self) -> None:
        """On the loop: wake the first call in line if the slot is free."""
        with self._guard:
            if self._line and not self.lock.locked():
                self._line[0].set()

    async def run(self, attempt, *, gone, person: "str | None" = None):
        """``attempt()`` on one of the loop's worker threads at this call's turn -> its answer, or
        None once ``gone()``. The attempt takes the slot itself, with take, gives it back with
        give_back, and answers TAKEN if it could not take it. ``person`` names a person (their
        auth._client_key), who may keep at most PERSON_MOST_WAITING calls waiting: one more raises
        Busy. A call stops counting as waiting when its turn comes."""
        place = self._join(person)
        waiting = person
        try:
            while True:
                await self._until_turn(place)
                if waiting is not None:
                    self._stop_waiting(waiting)
                    waiting = None
                if gone():
                    return None
                out = await asyncio.to_thread(attempt)
                if out is not TAKEN:
                    return out
        finally:
            self._leave(place, waiting)

    def _join(self, person) -> asyncio.Event:
        """This call's place at the end of the line, counted as one of ``person``'s waiting calls."""
        with self._guard:
            if person is not None and self._waiting_by[person] >= PERSON_MOST_WAITING:
                raise Busy(
                    f"busy: {PERSON_MOST_WAITING} of your calls already wait for {self.what} on "
                    "this KernelBox; send this one when one of them has answered")
            self._loop = asyncio.get_running_loop()
            place = asyncio.Event()
            self._line.append(place)
            if person is not None:
                self._waiting_by[person] += 1
            return place

    def _stop_waiting(self, person) -> None:
        with self._guard:
            self._waiting_by[person] -= 1
            if not self._waiting_by[person]:
                del self._waiting_by[person]

    async def _until_turn(self, place: asyncio.Event) -> None:
        """Wait until ``place`` is first in line and the slot is free. It stays first until the
        call leaves, so no later call goes before its attempt has taken the slot."""
        while True:
            place.clear()
            with self._guard:
                if self._line[0] is place and not self.lock.locked():
                    return
            try:
                await asyncio.wait_for(place.wait(), LOOK_S)
            except asyncio.TimeoutError:
                pass

    def _leave(self, place: asyncio.Event, waiting) -> None:
        """On the loop: take ``place`` out of the line, stop counting it as ``waiting``'s (a person
        whose call left before its turn), and wake the next call if the slot is free."""
        with self._guard:
            self._line.remove(place)
        if waiting is not None:
            self._stop_waiting(waiting)
        self._wake_first()


class Places:
    """``count`` places for work that runs on the loop's worker threads, and the line of calls
    that wait for one, in the order they came. A key (a caller, its auth._client_key) has a share
    of half the places, at least one. It may take any free place while no other key short of its
    share waits in line, so a server whose callers all share one key (a token without sub-clients,
    a stdio server's caller) uses every place. Once another key short of its share waits, a key at
    or past its share takes no new place, and the next free place goes to the first call in line
    whose key is short of its share, which may be a key that just gave one back. So a call that
    finds every place taken waits for one of them to end, however long that takes. A key may keep
    at most ``count`` calls waiting in line, the one whose turn it is counted; one more is refused
    busy at once. The work
    takes its place on its worker thread and gives it back there, so a call cancelled before its
    thread starts holds none. ``what`` names a place in a busy refusal."""

    def __init__(self, count: int, what: str = "a place"):
        self.count = int(count)
        self.share = max(1, self.count // 2)
        self.most_waiting = self.count
        self.what = what
        self._guard = threading.Lock()            # the places held and the line
        self._held = collections.Counter()        # key -> places its work holds now
        self._line = []                           # (key, asyncio.Event) of each waiting call, in order
        self._loop = None                         # the loop the line's calls wait on

    def _short_keys(self) -> set:
        """Under _guard: the keys in line that hold fewer places than their share."""
        return {key for key, _ in self._line if self._held[key] < self.share}

    def _may_take(self, key, short: set) -> bool:
        """Under _guard: whether ``key`` may take a place now: one is free, and the key holds fewer
        than its share or no other key in line does (``short``, from _short_keys)."""
        return (sum(self._held.values()) < self.count
                and (self._held[key] < self.share or not short - {key}))

    def _turn(self):
        """Under _guard: the place in line of the call whose turn it is, the first one that may
        take a free place, or None."""
        short = self._short_keys()
        return next((place for key, place in self._line if self._may_take(key, short)), None)

    def take(self, key, entry=None) -> bool:
        """Take a place for ``key`` if it may take one, without waiting: on the worker thread that
        will use it. ``entry``, the call's (key, place) in line, leaves the line with it, and the
        call whose turn it is then is woken."""
        with self._guard:
            if not self._may_take(key, self._short_keys()):
                return False
            self._held[key] += 1
            if entry in self._line:
                self._line.remove(entry)
            loop = self._loop if self._line else None
        self._wake_soon(loop)
        return True

    def give_back(self, key) -> None:
        """Give back a place ``key`` holds, and wake the call whose turn it is: from any thread."""
        with self._guard:
            self._held[key] -= 1
            if self._held[key] <= 0:
                del self._held[key]
            loop = self._loop if self._line else None
        self._wake_soon(loop)

    def _wake_soon(self, loop) -> None:
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._wake)
            except RuntimeError:            # the loop has closed: its calls are gone
                pass

    def _wake(self) -> None:
        """On the loop: wake the call whose turn it is."""
        with self._guard:
            place = self._turn()
        if place is not None:
            place.set()

    async def run(self, work, *, key, until: float):
        """``work()`` on one of the loop's worker threads, holding a place for ``key``, at this
        call's turn -> its answer, or NONE_FREE when the turn did not come by ``until``
        (time.monotonic()). Raises Busy at once when ``key`` already keeps most_waiting calls
        waiting in line."""
        entry = (key, asyncio.Event())
        with self._guard:
            waiting = sum(1 for k, _ in self._line if k == key)
            if waiting >= self.most_waiting:
                raise Busy(f"busy: {waiting} of your calls already wait for {self.what} on this "
                           "KernelBox; send this one when one of them has answered")
            self._loop = asyncio.get_running_loop()
            self._line.append(entry)

        def attempt():
            if not self.take(key, entry):
                return TAKEN
            try:
                return work()
            finally:
                self.give_back(key)
        try:
            while True:
                if not await self._until_turn(entry[1], until):
                    return NONE_FREE
                out = await asyncio.to_thread(attempt)
                if out is not TAKEN:
                    return out
                self._wake()                # a place was taken some other way: the turn moves on
        finally:
            self._leave(entry)

    async def _until_turn(self, place: asyncio.Event, until: float) -> bool:
        """Wait until it is ``place``'s turn -> True, or False once ``until`` has passed. A call
        whose turn it is stays in line until its work takes the place, so no later call goes
        before it."""
        while True:
            place.clear()
            with self._guard:
                if self._turn() is place:
                    return True
            left = until - time.monotonic()
            if left <= 0:
                return False
            try:
                await asyncio.wait_for(place.wait(), min(LOOK_S, left))
            except asyncio.TimeoutError:
                pass

    def _leave(self, entry) -> None:
        """On the loop: take ``entry`` out of the line, unless its work took it out, and wake the
        call whose turn it is now."""
        with self._guard:
            if entry in self._line:
                self._line.remove(entry)
        self._wake()
