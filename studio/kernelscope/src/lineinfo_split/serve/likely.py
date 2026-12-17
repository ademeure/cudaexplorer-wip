"""People who are likely the same person, and the limit they share.

The front door sends each person's request a network tag and a browser tag, keyed with a secret
only the door holds, so the serve never learns an address or a cookie. The personal front keeps
each person's latest tag of each kind, with when it was seen, in their activity record. People
whose latest network or browser is the same and current (CURRENT_S) form a group, and a
group's workspaces share one data limit: the front merges their removal candidates oldest first
into one cutoff (``cutoff``), and each backend removes its own candidates at or below it
(serve/usage.py:WorkspaceUsage.set_pool).

All of it is off unless the serve starts with ``KSCOPE_LIKELY_POOL=1`` (``pooling``): by default no
tag is kept with a person or restored and no group forms, so no person is ever linked to another.
The one other reader is the owner's count of active networks (``network_of``), which keeps the
network's tag alone, for an hour and in memory, with no person beside it.
"""
from __future__ import annotations

import hmac
import math
import os
import re
import threading
import time

from .. import box_level

SEEN_HEADER = "X-KScope-Seen"
SEEN_SIG_HEADER = "X-KScope-Seen-Sig"
# "n" for a network, "b" for a browser, then 16 hex digits of the door's keyed HMAC
TAG_RE = re.compile(r"[nb][0-9a-f]{16}")
WHY = {"n": "network", "b": "browser"}
# How long a sighting stays current. Two people on one network are linked while both are active
# there, within the hour, so a cafe or an office links no one who has left it. One browser rarely
# serves two people, so it links them for 12 hours, as long as an idle sign-in lasted before sign-ins became
# two weeks long (studio/cloud/frontdoor.py:SESSION_S).
CURRENT_S = {"n": 3600, "b": 12 * 3600}
MIB = 1024 * 1024
# A stopped backend started for a pass stays up this long, so the removals sent to it apply.
POOL_HOLD_S = 60
PLAN_WAIT_S = 10
CANDIDATES_WAIT_S = 30              # a plan with candidates measures the workspace first
# Stopped serves one pass may start. A pass that needs more keeps the plans it has (a stopped
# serve's plan stands) and goes on a second later, so a large group never starts many at once.
POOL_STARTS = 4
POOL_ENV = "KSCOPE_LIKELY_POOL"


def pooling() -> bool:
    """Whether this serve links people who are likely the same person: only when it started with
    KSCOPE_LIKELY_POOL=1. Off by default (the maintainer, 2026-11-16, on the reported case): a link can be induced from a
    shared network, and then one person's data counts against, and is removed for, another's,
    which a studio whose people sign in does not need. Off, ``signed_tags`` reads no tag,
    ``loaded`` restores none and ``groups`` forms no group, and every link comes through those
    three, so each person keeps their own limit whatever the door sends or an older serve kept."""
    return os.environ.get(POOL_ENV, "").strip() == "1"


def seen_signature(key: bytes, ts: str, user: str, tags: str) -> str:
    """The door's signature over a request's tags, bound to its signed actor and timestamp."""
    return hmac.new(key, f"seen\n{ts}\n{user}\n{tags}".encode(), "sha256").hexdigest()


def signed_tags(headers) -> tuple:
    """The tags a request's person is linked by, or () when this serve links no one (``pooling``)."""
    return _checked_tags(headers) if pooling() else ()


def network_of(headers) -> "str | None":
    """The network's tag alone, for a count that keeps no person beside it
    (activity_log.ActivityLog.seen), or None when the door sent none."""
    return next((tag for tag in _checked_tags(headers) if tag[0] == "n"), None)


def _checked_tags(headers) -> tuple:
    """The tags the door signed for this request's actor, or () when there are none or the
    signature does not check. The actor's own signature, which says the request is fresh, is
    checked where the actor is resolved (principal.py:resolve_actor)."""
    from .principal import ACTOR_HEADER, ACTOR_TS_HEADER
    raw = headers.get(SEEN_HEADER)
    key = os.environ.get("KSCOPE_ACTOR_KEY") or ""
    user, ts = headers.get(ACTOR_HEADER), headers.get(ACTOR_TS_HEADER)
    if not raw or not key or user is None or ts is None:
        return ()
    if not hmac.compare_digest(seen_signature(key.encode(), ts.strip(), user, raw),
                               (headers.get(SEEN_SIG_HEADER) or "").strip()):
        return ()
    tags = raw.split(",")
    if len(tags) > len(WHY) or not all(TAG_RE.fullmatch(t) for t in tags):
        return ()
    return tuple(tags)


def loaded(doc) -> dict:
    """The tags of an activity record; anything malformed counts as no tags. A sighting is never
    later than now, so a record written by hand cannot keep a link current."""
    if not pooling() or not isinstance(doc, dict) or len(doc) > len(WHY):
        return {}
    try:
        ok = all(isinstance(t, str) and TAG_RE.fullmatch(t) and isinstance(s, (int, float))
                 and not isinstance(s, bool) and math.isfinite(s) for t, s in doc.items())
    except OverflowError:                           # an int past a float's range
        return {}
    now = time.time()
    return {t: min(s, now) for t, s in doc.items()} if ok and len({t[0] for t in doc}) == len(doc) else {}


def record(seen: dict, tags, now: float) -> dict:
    """``seen`` after ``tags`` were seen at ``now``: each kind keeps only its latest tag, and a
    tag no longer current goes."""
    kinds = {t[0] for t in tags}
    out = {t: s for t, s in seen.items() if t[0] not in kinds and s + CURRENT_S[t[0]] > now}
    out.update((t, now) for t in tags)
    return out


def groups(seen_by_person: dict, now: float) -> list:
    """The connected sets of two or more people whose latest tag of a kind is the same and current,
    each as {"people": sorted tuple, "why": sorted kinds of the tags that link them}. None at all
    on a serve that links no one (``pooling``)."""
    if not pooling():
        return []
    holders = {}
    for person, seen in seen_by_person.items():
        for tag, when in seen.items():
            if when + CURRENT_S[tag[0]] > now:
                holders.setdefault(tag, []).append(person)
    parent = {}

    def root(p):
        while parent.get(p, p) != p:
            p = parent[p]
        return p
    links = {}
    for tag, people in holders.items():
        if len(people) < 2:
            continue
        first = root(people[0])
        for other in people[1:]:
            parent[root(other)] = first
        links.setdefault(tag, people)
    out = {}
    for tag, people in links.items():
        group = out.setdefault(root(people[0]), {"people": set(), "why": set()})
        group["people"].update(people)
        group["why"].add(WHY[tag[0]])
    return sorted(({"people": tuple(sorted(g["people"])), "why": sorted(g["why"])} for g in out.values()),
                  key=lambda g: g["people"])


def cutoff(plans: dict, limit: int) -> tuple:
    """(the rank at or below which every member removes its candidates so the group fits
    ``limit``, or None; the total after; the bytes still over). ``plans`` maps each member to
    {"usage", "want", "candidates": [[tier, created_ns, kind, id, bytes], ...]} in rank order
    (serve/usage.py:rank, checked_plan). A rank goes whole, and the cutoff never passes the last
    rank of a list that reached its ``want``, which may leave out younger candidates, so it frees
    what the lists said. A member that grew after the excess was measured stops it early there, and
    the next pass goes on."""
    total = sum(p["usage"] for p in plans.values())
    excess = total - limit
    if excess <= 0:
        return None, total, 0
    ends = [tuple(p["candidates"][-1][:2]) for p in plans.values()
            if sum(c[4] for c in p["candidates"]) >= p["want"] > 0]
    horizon = min(ends) if ends else None
    cut, freed = None, 0
    for c in sorted((c for p in plans.values() for c in p["candidates"]), key=lambda c: (c[0], c[1])):
        key = (c[0], c[1])
        if (horizon is not None and key > horizon) or (freed >= excess and key != cut):
            break
        cut, freed = key, freed + c[4]
    return cut, total - freed, max(0, excess - freed)


def checked_plan(reply):
    """A backend's plan as {"usage", "candidates"}, or None for a busy, failed or malformed one. A
    backend is never trusted to size another's removals: every byte count is positive, the
    candidates never free more than the usage it reports, and they come in the rank order
    ``cutoff`` reads. Their kinds and ids are the backend's own and are never read here."""
    if not isinstance(reply, dict) or reply.get("busy"):
        return None
    usage, candidates = reply.get("usage"), reply.get("candidates")
    if type(usage) is not int or usage < 0 or not isinstance(candidates, list):
        return None
    if not all(isinstance(c, list) and len(c) == 5 and c[0] in (1, 2) and type(c[1]) is int
               and c[1] >= 0 and type(c[4]) is int and c[4] > 0 for c in candidates):
        return None
    keys = [c[:2] for c in candidates]
    if keys != sorted(keys) or sum(c[4] for c in candidates) > usage:
        return None
    return {"usage": usage, "candidates": candidates}


def _held(plans) -> bool:
    """Whether a member that holds data, or may, could not be asked what it holds, so the group
    removes nothing."""
    return any(p.get("out") and (p["usage"] > 0 or p.get("unknown")) for p in plans.values())


class LikelyPools:
    """The personal front's part (serve/people.py:PersonalFront): tags at admission, the groups,
    and the pool pass that keeps each group within its shared limit (section 10.3).

    The lifetime loop only regroups and marks work. One job at a time sends every directive, so a
    pass and a regrouping never race on what a backend was told: the job first tells each running
    backend the mode its group now says (``Backend.pool_sent``), then passes the groups that wrote.
    The front's ``level`` (box_level.Gauge) says how busy the box is."""

    def _likely_init(self):
        self._likely_mu = threading.Lock()
        self._dirty_groups = set()
        self._group_full = {}
        self._pool_job = None
        self._pool_retry = {}                       # group -> (unsettled passes, monotonic not-before)

    def _pool_dirty(self, group):
        if group:
            with self._likely_mu:
                self._dirty_groups.add(group)

    def _pool_directive(self, group):
        """What a backend of ``group`` holds: none when alone, else no cutoff and the group's last
        full state."""
        if group is None:
            return None
        with self._likely_mu:
            return {"cutoff": None, "full": self._group_full.get(group)}

    @staticmethod
    def _running_now(entry):
        return entry.control is not None and entry.proc is not None and entry.proc.is_alive()

    def _tell(self, entry, directive, group):
        """A one-way directive, like ``usage``, so it leaves no late reply on the channel, sent only
        while the person's group is still ``group`` (None: alone). That is checked under
        ``_likely_mu``, which every regrouping takes, so no removal reaches someone who has left.
        It goes as the usage note does, without waiting (people.py:PersonalFront._send_note), so a
        serve that stops reading never holds ``_likely_mu``, which every write and the lifetime
        tick take. A directive that did not go whole is False, so pool_sent stays as it was and the
        next pass or mode sync sends it again. A serve that took only part of one is cut off after
        ``_likely_mu`` is released. entry.mu comes first, in the order _ask and _spawn_held take
        the locks, so the channel cannot be closed or replaced under the send."""
        with entry.mu, entry.control_mu:
            with self._likely_mu:
                if entry.group != group or entry.control is None:
                    return False
                went, broken = self._send_note(entry, ("pool", directive))
            if broken is not None:
                self._cut_off(entry, broken)
            return went

    def _likely_tick(self):
        """Regroup from every person's tags, and start the job when a backend's mode or a group that
        wrote needs it. Nothing here waits on a backend."""
        now = time.time()
        current = groups({key: entry.seen for key, entry in list(self._backends.items()) if entry.seen}, now)
        by_person = {p: g["people"] for g in current for p in g["people"]}
        with self._likely_mu:
            for key, entry in list(self._backends.items()):
                group = by_person.get(key)
                if group != entry.group:
                    entry.group, entry.plan = group, None
        live = {g["people"] for g in current}
        clock = time.monotonic()
        with self._likely_mu:
            self._dirty_groups &= live
            self._group_full = {g: f for g, f in self._group_full.items() if g in live}
            self._pool_retry = {g: r for g, r in self._pool_retry.items() if g in live}
            dirty = sorted(g for g in self._dirty_groups if self._pool_retry.get(g, (0, 0))[1] <= clock)
            idle = self._pool_job is None or self._pool_job.done()
        if not idle:
            return
        if dirty or any(e.group != e.pool_sent and self._running_now(e) for e in list(self._backends.values())):
            try:
                self._pool_job = self._pool.submit(self._pool_passes, dirty)
            except RuntimeError:
                pass                                # close() shut the pool

    def _sync_modes(self):
        """Tell each running backend the mode its group says now (a stopped one gets it at start)."""
        for entry in list(self._backends.values()):
            group = entry.group
            if group != entry.pool_sent and self._running_now(entry):
                if self._tell(entry, self._pool_directive(group), group):
                    entry.pool_sent = group

    def _pool_passes(self, dirty):
        """One job at a time over the whole front, so two passes never plan the same workspace."""
        self._sync_modes()
        for group in dirty:
            with self._likely_mu:
                self._dirty_groups.discard(group)
            try:
                settled = self._pool_pass(group)
            except Exception:                       # noqa: BLE001 - retried on the next tick
                settled = False
            with self._likely_mu:
                if settled:
                    self._pool_retry.pop(group, None)
                else:
                    # A pass that removed something is confirmed a second later; one that keeps
                    # meeting busy members backs off to every 10 s.
                    count = self._pool_retry.get(group, (0, 0))[0] + 1
                    self._pool_retry[group] = (count, time.monotonic() + min(count, 10))
                    self._dirty_groups.add(group)
        self._sync_modes()

    def _pool_pass(self, group):
        """Keep ``group`` within its shared limit (section 10.3). True once nothing more is to do."""
        entries = [self.backend(key) for key in group]
        if any(entry.group != group for entry in entries):
            return True                             # regrouped since; the new group has its own pass
        limit = int(self.srv.personal_settings()["max_mib"]) * MIB
        # a busy box starts no stopped serve for a pass (box_level.holds_optional): a pass that needs one is
        # tried again later, backing off, and running members are still asked
        starts = [0 if box_level.holds_optional(self.level.level) else POOL_STARTS]
        plans = self._plans(entries, 0, starts)     # None: busy now; unknown usage is never taken as zero
        if plans is None:
            return False
        total = sum(p["usage"] for p in plans.values())
        want = total - limit
        if want > 0 and not _held(plans):
            # Each member measures and lists its oldest candidates for the excess. The cutoff reads
            # only these lists, each fresh or a stopped serve's last, never a remembered usage alone.
            plans = self._plans(entries, want, starts, plans)
            if plans is None:
                return False
            total = sum(p["usage"] for p in plans.values())
        held = _held(plans) and total > limit
        cut, after, short = (None, total, total - limit) if held else cutoff(plans, limit)
        # Every member with candidates at or below the cutoff runs before the last check, so the
        # directives go out at once after it. One that cannot run holds the removals back, as a
        # member that holds data and cannot be asked does: nothing younger goes in place of its
        # older data.
        for key, plan in plans.items():
            if cut is None or not plan["candidates"] or tuple(plan["candidates"][0][:2]) > cut:
                continue
            entry = self.backend(key)
            with entry.mu:
                state, _usage = self._pool_live(entry, starts)
            if state == "later":
                return False
            if state == "out":
                plans[key] = dict(plan, out=True)   # never the member's cached plan itself
                held, cut, after, short = True, None, total, total - limit
                break
        if cut is not None:
            # The last check lists every member in reach again, as far as its list went, so a
            # candidate it gained at or below the cutoff shows. One that shrank (a delete, an
            # expiry), gained such a candidate without growing (its person opened another kernel,
            # a head moved off a version) or a raised limit would make the cutoff remove more than
            # the group needs, so the pass starts over. One that gained such a candidate as it
            # grew (a run stored when the cutoff is among the versions) or that is busy holds the
            # group full while the pass tries again, so steady writes cannot carry it past its
            # limit, once every member has been read, so a later one that shrank starts the pass
            # over instead. One that lost candidates makes the cutoff remove less, and one that
            # grew above it changes nothing; the next pass sees the rest.
            hold = False
            for entry in entries:
                plan = plans[entry.key]
                if plan.get("out"):
                    continue                        # out of reach: never asked or started again
                again = self._plan(entry, plan["want"], [0])
                listed = {tuple(c) for c in plan["candidates"]}
                gained = again is not None and any(tuple(c[:2]) <= cut and tuple(c) not in listed
                                                   for c in again["candidates"])
                if again is not None and (again["usage"] < plan["usage"]
                                          or gained and again["usage"] == plan["usage"]):
                    return False
                hold = hold or again is None or gained
            if int(self.srv.personal_settings()["max_mib"]) * MIB > limit:
                return False
            if hold:
                held, cut, after, short = True, None, total, total - limit
        full = None if short <= 0 else {"usage_bytes": after, "limit_bytes": limit, "shared": len(group) - 1}
        with self._likely_mu:
            self._group_full[group] = full
        for entry in entries:
            # A person who left the group meanwhile is not told; _sync_modes tells them they are
            # alone. Every member in reach gets the cutoff, so one whose older data appeared or
            # lost its protection after its last check removes that too. A stopped one keeps its
            # plan, because nothing changes its store.
            if self._tell(entry, {"cutoff": cut, "full": full}, group):
                entry.pool_sent = group
                if cut is not None:
                    entry.plan = None
        # A pass that removed something is confirmed by the next; a held one tries again, backing off.
        return cut is None and not held

    def _plans(self, entries, want, starts, before=None):
        """Every member's plan, or None when one must be asked again later. A member a first round
        found out of reach keeps that answer, so one pass never tries to start it twice."""
        plans = {}
        for entry in entries:
            plan = before[entry.key] if before and before[entry.key].get("out") else self._plan(entry, want, starts)
            if plan is None:
                return None
            plans[entry.key] = plan
        return plans

    def _plan(self, entry, want, starts):
        """A member's usage and, past 0 ``want``, its oldest candidates, or None to try again later.
        A stopped backend's last plan stands, because no other process changes its store, and so
        does its last usage for a check that only asks whether the group is over. A stopped backend
        with neither is started for it, while ``starts`` (a budget the pass shares) allows. A member
        that cannot be started (its workspace is going, blocked or will not start) counts with
        the usage _pool_live gives it, no candidates and ``out``: while it holds data the group
        removes nothing and is full when over its limit (_held)."""
        with entry.mu:
            if not self._running_now(entry):
                cached = entry.plan
                if cached is not None and (want <= cached["want"]
                                           or sum(c[4] for c in cached["candidates"]) < cached["want"]):
                    return cached
                if want == 0 and entry.usage is not None:
                    return {"usage": entry.usage, "candidates": [], "want": 0}
                state, usage = self._pool_live(entry, starts)
                if state == "later":
                    return None
                if state == "out":
                    return {"usage": usage or 0, "candidates": [], "want": want, "out": True,
                            "unknown": usage is None}
            # Under entry.mu, as every control question is, so the channel cannot be replaced or
            # closed under the ask.
            reply = self._ask(entry, ("plan", want), CANDIDATES_WAIT_S if want > 0 else PLAN_WAIT_S)
        reply = checked_plan(reply)
        if reply is None:
            return None
        reply["want"] = want
        entry.usage, entry.plan = reply["usage"], reply
        return reply

    def _pool_live(self, entry, starts):
        """Start a stopped member's serve for a pass, without admitting it, so its clock does not
        move. The caller holds ``entry.mu``, the slot expiry and removal take, so neither can run
        under the start. A home that is being removed, whose clock is unknown or past its TTL, or
        whose removal note is still there is never started: the front finishes that removal first.
        ("live", None) when it runs; ("later", None) when the pass's start budget is spent, or when
        the serve's upkeep ask got no answer and its pass may still run (people_backends.py:_upkeep_runs_on);
        ("out", bytes) when it will not run, with what it counts: nothing for a workspace on its way
        out, its last usage, or None when that is unknown, for one whose start or cleanup failed."""
        ttl_s = self.srv.personal_settings()["ttl_hours"] * 3600
        if entry.last is None or not os.path.isdir(entry.home) or entry.last + ttl_s <= time.time() \
                or self._removed_why(entry.key) is not None:
            return "out", 0
        if self._stop.is_set() or entry.failure:
            return "out", entry.usage
        entry.pool_hold = time.monotonic() + POOL_HOLD_S
        if self._running_now(entry):
            return "live", None
        if self._upkeep_runs_on(entry):
            return "later", None            # a restart now could cut its upkeep's pass partway
        if starts[0] <= 0:
            return "later", None
        starts[0] -= 1
        from .people import Unavailable
        try:
            self._stop_backend(entry)
            self._spawn(entry, asked=False)
        except Unavailable as exc:
            if exc.code == "box_full":
                return "later", None        # no room for its start now (people.py _reserve_start)
            return "out", entry.usage
        return "live", None

    def _final_usage(self, entry):
        """Before an idle stop: a grouped serve measures once more, so the usage its stopped
        workspace keeps counting with is its last, a run that finished after its request included.
        The caller holds ``entry.mu``."""
        if entry.group is None:
            return
        reply = checked_plan(self._ask(entry, ("plan", 0, True), PLAN_WAIT_S))
        if reply is not None:
            entry.usage, entry.plan = reply["usage"], None

    def likely_listing(self):
        """The groups for the owner's console: people, what links them, their usage and the limit."""
        now = time.time()
        limit = int(self.srv.personal_settings()["max_mib"]) * MIB
        out = []
        for g in groups({key: entry.seen for key, entry in list(self._backends.items()) if entry.seen}, now):
            used = [self._backends[key].usage for key in g["people"]]
            with self._likely_mu:
                full = self._group_full.get(g["people"])
            out.append({"people": list(g["people"]), "why": g["why"], "limit_bytes": limit,
                        "usage_bytes": None if None in used else sum(used), "full": full is not None})
        return out
