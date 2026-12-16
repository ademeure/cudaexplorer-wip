"""Version retention: keep recent work whole, thin old bursts, cap by count and bytes.

Nothing else deletes versions. Versions are ``version`` items,
and thinning is a rule over them: a version that goes is removed whole with ``items.remove``,
and a ``thinned`` item of its kernel records what went, when and why (today's log row and the
version's descriptor), so a reader can say so instead of only "unavailable". Building the same
bytes again publishes the version again.

The unit is the version item. A version item is one kernel's instance of a content id
(versions.py), so each is judged by its own kernel's policy and protected by what names it: a
content id a kernel's state names protects that kernel's own instance, an instance id the exact
instance, and a name with no kernel (or of a kernel that holds no instance) every instance. One
kernel's policy never removes another kernel's instance.

One policy, in ``settings.json`` under ``retention`` (``DEFAULTS``; per-project and
per-target overrides replace only the keys they name). ``plan`` is the dry run: per
target, everything younger than ``keep_all_hours`` stays; older versions keep at most
one per tier window (a protected one, else the newest measured one, else the newest);
then the oldest unprotected kept versions go past the target, project and global caps; and every
unprotected version past the window that stays is kept slim (versions.slim: its source, build
settings and cubin stay, and Work from here builds its artifact, the listing, again).
``apply`` deletes what a plan names in batches, each judged once under its kernels' families
and removed in a transaction whose final check sees anything that came to protect it since, then
keeps what the plan names slim the same way (:func:`_slim_kept`).
``protection`` is the set that never goes: working states and live patch trees, every bookmark,
the reference pin, what live runs, stored results, evidence, traces, comparisons, bench ledgers
and drafts name, each person's undo list near its cursor, the lineage bases of all of those, and
tutorial priors.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import json
import logging
import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

from .stamps import stamp_key


SETTING = "retention"
MODES = ("off", "preview", "on")
DEFAULTS = {
    # version retention deletes by default (outside the host, which stores "preview"); a person's
    # serve runs its root's mode (serve/personal_backend.py:settings_snapshot)
    "mode": "on",
    # every version stays 72 hours (48 before), and past that one a day stays
    # (thinned, one version kept per 24 hours; before that one per 10 minutes to 7 days, one per hour
    # to 30 days, then one a day)
    "keep_all_hours": 72,
    "thin": [{"after_hours": 72, "every_minutes": 1440}],
    "target": {"max_versions": 300, "max_gib": 2},
    "project": {"max_versions": 1500, "max_gib": 6},
    "global": {"max_versions": 5000, "max_gib": 8},
    "interval_minutes": 60,
    # retention personal: how long a person's workspace lives
    # after their last action, and how much it may hold (1 GiB; it was 2 GiB). Within
    # that, its upkeep (section 5.1, serve/personal_upkeep.py) deletes what a run or build makes again once it
    # is results_hours old (only sources and builds survive past 24 h). 0 turns it off.
    "personal": {"ttl_hours": 72, "max_mib": 1024, "results_hours": 24},
    # the workspace's rules for what is made again (serve/space_rules.py): a kernel idle this many
    # days (2 hours, as such data is not useful except immediately after) loses
    # its caches, its build leftovers and its recipe-drawn plan inputs, the caches of the kernels
    # still active may hold this many GiB in all, and under free_floor_gib free on the work
    # directory's disk the active kernels' plan inputs go too, so the
    # workspace never runs out of space in aggregate. One set per workspace class, each with its own mode: "shared", a
    # serve's own workspace, and "personal", a person's under --retention personal, so switching one
    # class on never switches the other. Both classes are "on" by default, the host's
    # included; mode preview reports what the rules would remove and removes only
    # the plan inputs a Run draws again, while plan_inputs is on. The serve forces preview when its setting cannot
    # be read (load), and a stored "preview" keeps a box in preview through every release (the host's
    # too). A person's home has no free-space floor by default: the floor
    # sees the whole disk, which a home very likely shares with the owner's workspace, so only the owner's acts on
    # it, and the size rule (personal.max_mib) bounds a home.
    # unrecorded_data: how a saved data file that records nothing of how it was made goes, such as a plain
    # <stem>.data.h5 (serve/space_rules.py, "saved data with no record"): with the plan inputs, idle
    # input_idle_days or under the floor (the default), only under the floor, or never.
    # plan_inputs: "on" removes the plan inputs that evaluating the plan again draws again (a TOML plan's under today's
    # fill rules) of a kernel idle input_idle_days even in mode preview, and the next Run draws them again (such
    # inputs are a cache); "preview" leaves them to the mode.
    "rules": {"shared": {"mode": "on", "cache_idle_days": 2 / 24, "build_idle_days": 2 / 24,
                         "input_idle_days": 2 / 24, "active_cache_gib": 4, "free_floor_gib": 20,
                         "unrecorded_data": "age_and_floor", "plan_inputs": "on"},
              "personal": {"mode": "on", "cache_idle_days": 2 / 24, "build_idle_days": 2 / 24,
                           "input_idle_days": 2 / 24, "active_cache_gib": 4, "free_floor_gib": 0,
                           "unrecorded_data": "age_and_floor", "plan_inputs": "on"}},
}
RULE_CLASSES = ("shared", "personal")
# each rule setting's bounds: an hour to a year of idle time, up to 100,000 GiB of caches, and a free-space
# floor of up to 100,000 GiB on the work directory's disk (0 turns it off)
RULE_BOUNDS = {"cache_idle_days": (1 / 24, 366), "build_idle_days": (1 / 24, 366),
               "input_idle_days": (1 / 24, 366), "active_cache_gib": (0, 10 ** 5), "free_floor_gib": (0, 10 ** 5)}
# each rule setting that takes one of a few words, and those words
RULE_CHOICES = {"unrecorded_data": ("age_and_floor", "floor_only", "never"), "plan_inputs": ("on", "preview")}
# what an override may set: a project's applies to its targets and to the project's caps
PROJECT_KEYS = ("keep_all_hours", "thin", "target", "project")
TARGET_KEYS = ("keep_all_hours", "thin", "target")

BATCH = 200
# slimming takes this many versions at a time under their kernels' families, and after a batch's first attempt starts no
# new one once it has held them SLIM_HOLD_S, nor a batch once the pass has run SLIM_BUDGET_S (a swap under way
# finishes, bounded by versions.SLIM_PARSE_MAX), so a
# store's first pass over its old versions is spread over hourly passes, a person waits for no long hold, and a
# release's drain never waits long for a pass (_slim_kept)
SLIM_BATCH = 20
SLIM_HOLD_S = 2.0
SLIM_BUDGET_S = 20.0
TOP_TARGETS = 20
UNDO_NEAR = 10
MAX_HOURS = 24 * 366
_VID_RE = re.compile(r"v_[0-9a-f]{24}")
# a version name in a record: a content id, or another kernel's exact instance id (versions.py)
_NAME_RE = re.compile(r"v_[0-9a-f]{24}(?:\.[0-9a-f]{12})?")
_GIB = 1024 ** 3
_UNIT = {"m": 1, "h": 60, "d": 1440, "w": 10080}

# the last run of each data dir, for /api/status: keyed by the data dir, because one process can hold more than one
# serve (the tests' in-process serves do), and one serve's background run must never stand for another's
_LAST: dict = {}
# per data dir, the versions this process found must stay whole when it tried to slim them (versions.KeepsWhole, or a
# failure), so no pass plans them or parses them again until the serve starts again
_SLIM_SKIP: Dict[str, set] = {}
_LAST_LOCK = threading.Lock()


def _last_key(data_dir: str) -> str:
    return os.path.realpath(data_dir)


# ----------------------------------------------------------------------------- policy

def _num(key: str, v, lo: float, hi: float, integer: bool = False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise ValueError(f"retention.{key} must be a number")
    if not lo <= v <= hi:
        raise ValueError(f"retention.{key} must be between {lo:g} and {hi:g}")
    if integer and int(v) != v:
        raise ValueError(f"retention.{key} must be a whole number")
    return int(v) if integer else (int(v) if float(v).is_integer() else float(v))


def _minutes(tok: str, key: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([mhdw])\s*", tok)
    if not m:
        raise ValueError(f"retention.{key}: {tok!r} is not a duration like 10m, 1h, 7d or 2w")
    return float(m.group(1)) * _UNIT[m.group(2)]


def parse_thin(text: str) -> List[dict]:
    """``"48h:10m, 7d:1h, 30d:1d"`` -> tiers: older than A, keep one per B."""
    out = []
    for part in (p for p in str(text).split(",") if p.strip()):
        age, sep, every = part.partition(":")
        if not sep:
            raise ValueError(f"retention.thin: {part.strip()!r} is not AGE:EVERY (like 7d:1h)")
        out.append({"after_hours": _minutes(age, "thin") / 60,
                    "every_minutes": _minutes(every, "thin")})
    return out


def format_thin(tiers) -> str:
    def dur(minutes: float) -> str:
        for u, n in (("w", 10080), ("d", 1440), ("h", 60)):
            if minutes >= n and minutes % n == 0:
                return f"{int(minutes // n)}{u}"
        return f"{minutes:g}m"
    return ", ".join(f"{dur(t['after_hours'] * 60)}:{dur(t['every_minutes'])}" for t in tiers)


def _thin(v, key: str = "thin") -> List[dict]:
    if isinstance(v, str):
        v = parse_thin(v)
    if not isinstance(v, list):
        raise ValueError(f"retention.{key} must be a list of {{after_hours, every_minutes}} "
                         "or text like \"48h:10m, 7d:1h, 30d:1d\"")
    out = []
    for i, t in enumerate(v):
        if not isinstance(t, dict) or set(t) - {"after_hours", "every_minutes"}:
            raise ValueError(f"retention.{key}[{i}] must be {{after_hours, every_minutes}}")
        out.append({"after_hours": _num(f"{key}[{i}].after_hours", t.get("after_hours"),
                                        0, MAX_HOURS),
                    "every_minutes": _num(f"{key}[{i}].every_minutes", t.get("every_minutes"),
                                          1, MAX_HOURS * 60)})
    return sorted(out, key=lambda t: t["after_hours"])


def _caps(v, key: str) -> dict:
    if not isinstance(v, dict) or set(v) - {"max_versions", "max_gib"}:
        raise ValueError(f"retention.{key} must be {{max_versions, max_gib}} (null = no cap)")
    out = {}
    for k, lo, hi, integer in (("max_versions", 1, 10 ** 7, True), ("max_gib", 0.001, 10 ** 5, False)):
        if k in v:
            out[k] = None if v[k] is None else _num(f"{key}.{k}", v[k], lo, hi, integer)
    return out


def _personal(v) -> dict:
    """``retention.personal``: ``ttl_hours`` (1 hour to a year), ``max_mib`` (16 MiB to 1 TiB) and
    ``results_hours`` (0 for off, or 1 hour to a year)."""
    keys = set(DEFAULTS["personal"])
    if not isinstance(v, dict) or set(v) - keys:
        raise ValueError("retention.personal must be {ttl_hours, max_mib, results_hours}")
    out = {}
    if v.get("ttl_hours") is not None:
        out["ttl_hours"] = _num("personal.ttl_hours", v["ttl_hours"], 1, MAX_HOURS)
    if v.get("max_mib") is not None:
        out["max_mib"] = _num("personal.max_mib", v["max_mib"], 16, 1024 * 1024, integer=True)
    if v.get("results_hours") is not None:
        out["results_hours"] = _num("personal.results_hours", v["results_hours"], 0, MAX_HOURS)
        if 0 < out["results_hours"] < 1:
            raise ValueError("retention.personal.results_hours must be 0 (off) or at least 1")
    return out


def _rules(v) -> dict:
    """``retention.rules`` (partial is fine): per class (:data:`RULE_CLASSES`), its ``mode`` and the
    settings :data:`RULE_BOUNDS` and :data:`RULE_CHOICES` name, each over the defaults."""
    if not isinstance(v, dict) or set(v) - set(RULE_CLASSES):
        raise ValueError("retention.rules must be {" + ", ".join(RULE_CLASSES) + "}")
    out = copy.deepcopy(DEFAULTS["rules"])
    keys = ("mode", *RULE_BOUNDS, *RULE_CHOICES)
    for cls in RULE_CLASSES:
        sub = v.get(cls)
        if sub is None:
            continue
        if not isinstance(sub, dict) or set(sub) - set(keys):
            raise ValueError(f"retention.rules.{cls} must be {{{', '.join(keys)}}}")
        for k, val in sub.items():
            if val is None:
                continue
            if k == "mode":
                if val not in MODES:
                    raise ValueError(f"retention.rules.{cls}.mode must be one of {', '.join(MODES)}")
                out[cls]["mode"] = val
            elif k in RULE_CHOICES:
                if not isinstance(val, str) or val not in RULE_CHOICES[k]:
                    raise ValueError(f"retention.rules.{cls}.{k} must be one of {', '.join(RULE_CHOICES[k])}")
                out[cls][k] = val
            else:
                lo, hi = RULE_BOUNDS[k]
                out[cls][k] = _num(f"rules.{cls}.{k}", val, lo, hi)
    return out


def _partial(raw: dict, allowed, where: str) -> dict:
    """An override: only ``allowed`` keys, each validated."""
    if not isinstance(raw, dict):
        raise ValueError(f"retention.{where} must be an object")
    bad = sorted(set(raw) - set(allowed))
    if bad:
        raise ValueError(f"retention.{where} cannot set {', '.join(bad)} (only "
                         f"{', '.join(allowed)})")
    out = {}
    for k, v in raw.items():
        if k == "keep_all_hours":
            out[k] = _num(f"{where}.keep_all_hours", v, 0, MAX_HOURS)
        elif k == "thin":
            out[k] = _thin(v, f"{where}.thin")
        else:
            out[k] = _caps(v, f"{where}.{k}")
    return out


def coerce(raw) -> dict:
    """A stored or posted policy (partial is fine) -> the whole policy over ``DEFAULTS``;
    ValueError names the bad key."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("retention must be an object")
    known = set(DEFAULTS) | {"projects", "targets"}
    bad = sorted(set(raw) - known)
    if bad:
        raise ValueError(f"retention has no key {', '.join(bad)} (it has "
                         f"{', '.join(sorted(known))})")
    pol = copy.deepcopy(DEFAULTS)
    pol["projects"], pol["targets"] = {}, {}
    if "mode" in raw:
        if raw["mode"] not in MODES:
            raise ValueError(f"retention.mode must be one of {', '.join(MODES)}")
        pol["mode"] = raw["mode"]
    if "keep_all_hours" in raw:
        pol["keep_all_hours"] = _num("keep_all_hours", raw["keep_all_hours"], 0, MAX_HOURS)
    if "thin" in raw:
        pol["thin"] = _thin(raw["thin"])
    for scope in ("target", "project", "global"):
        if scope in raw:
            pol[scope].update(_caps(raw[scope], scope))
    if "interval_minutes" in raw:
        pol["interval_minutes"] = _num("interval_minutes", raw["interval_minutes"], 5, 10080)
    if "personal" in raw:
        pol["personal"].update(_personal(raw["personal"]))
    if "rules" in raw:
        pol["rules"] = _rules(raw["rules"])
    for key, allowed in (("projects", PROJECT_KEYS), ("targets", TARGET_KEYS)):
        # only a missing key or None is none: any other falsy value, such as [] or false, is no map, so it is refused
        # and load runs preview, instead of reading as none and running the defaults, which are on
        sub = raw.get(key)
        if sub is None:
            continue
        if not isinstance(sub, dict):
            raise ValueError(f"retention.{key} must map a name to its overrides")
        for name, o in sub.items():
            if not (isinstance(name, str) and name):
                raise ValueError(f"retention.{key} needs non-empty names")
            pol[key][name] = _partial(o, allowed, f"{key}.{name}")
    return pol


def _read(data_dir: str) -> Tuple[dict, bool]:
    """settings.json read once -> ``(retention, unreadable)``: what it holds under ``retention`` (partial, {} for none
    or unreadable), and whether the file is there but holds no retention policy this build can read as one (a file
    that cannot be read or parsed, or a ``retention`` that is no object). Both come from the same bytes, so a file
    repaired between two reads never passes for a readable one that set
    nothing."""
    try:
        with open(os.path.join(data_dir, "settings.json")) as f:
            doc = json.load(f)
    except FileNotFoundError:
        return {}, False
    except (OSError, ValueError):
        return {}, True
    raw = doc.get(SETTING) if isinstance(doc, dict) else None
    return (raw if isinstance(raw, dict) else {}), not isinstance(doc, dict) or not isinstance(raw, (dict, type(None)))


def stored(data_dir: str) -> dict:
    """What settings.json holds under ``retention`` (partial), {} for none or unreadable."""
    return _read(data_dir)[0]


#: Why :func:`load` runs everything in preview for a settings file or ``retention`` it cannot read as a policy at all.
#: ``load`` returns no error for it, because the people front reads the policy on every request and refuses one with
#: an error (serve/server.py:personal_settings), so the status, the settings answer, the ``retention`` op and the CLI
#: say it through :func:`load_and_why`.
UNREADABLE_NOTE = ("settings.json, or its retention, cannot be read as a policy, so version retention and the "
                   "workspace rules run in preview until it can")


def _in_preview(pol: dict) -> dict:
    """``pol`` with version retention and the workspace rules of both classes in ``preview``, with their plan inputs,
    which remove in preview: a person who turned them to preview never has them on by surprise."""
    pol["mode"] = "preview"
    for cls in RULE_CLASSES:
        pol["rules"][cls].update(mode="preview", plan_inputs="preview")
    return pol


def _load(data_dir: str) -> Tuple[dict, Optional[str], bool]:
    """:func:`load`'s policy and error, and whether the file could not be read as a policy at all, from one read."""
    raw, unreadable = _read(data_dir)
    try:
        pol = coerce(raw)
    except ValueError as e:
        return (_in_preview(coerce({})),
                f"the stored retention setting is not valid ({e}); using the defaults in preview", False)
    return (_in_preview(pol) if unreadable else pol), None, unreadable


def load(data_dir: str) -> Tuple[dict, Optional[str]]:
    """The serve's whole policy, read from settings.json each call -> ``(policy, error)``.
    A stored value this build cannot read keeps the defaults in ``preview`` and says why,
    so a bad setting never deletes by surprise. A settings file or ``retention`` it cannot read as a policy at all
    is no policy, as it always was (the people front reads it on every request: serve/server.py:personal_settings),
    but plan inputs, which go in preview too, wait for one it can
    read. In both cases version retention and the workspace rules of both classes are in ``preview`` too,
    with their plan inputs, although their default mode is ``on``: a setting that cannot be read, such as a box's
    stored ``preview``, never runs them on. The file is read once (:func:`_read`)."""
    pol, why, _unreadable = _load(data_dir)
    return pol, why


def load_and_why(data_dir: str) -> Tuple[dict, Optional[str]]:
    """:func:`load` for the places that show the policy -> ``(policy, why)``, where ``why`` is also
    :data:`UNREADABLE_NOTE` for a file it cannot read at all, from the same read."""
    pol, why, unreadable = _load(data_dir)
    return pol, why or (UNREADABLE_NOTE if unreadable else None)


def merged(old: dict, change: dict) -> dict:
    """``old`` (stored, partial) with ``change`` applied: a key set to None goes back to its
    default; a scope's caps (``target``, ``project``, ``global``) merge per cap, where None
    means no cap; ``projects``/``targets`` merge per name (a name set to None drops it)."""
    out = copy.deepcopy(old or {})
    for k, v in (change or {}).items():
        if k in ("target", "project", "global", "personal") and isinstance(v, dict):
            cur = out.get(k) if isinstance(out.get(k), dict) else {}
            out[k] = {key: val for key, val in dict(cur, **v).items()
                      if not (k == "personal" and val is None)}
        elif k == "rules" and isinstance(v, dict):
            # per class per setting, where None goes back to the default and so does a class set to
            # None; anything else is kept as given, for coerce to refuse
            cur = copy.deepcopy(out.get(k)) if isinstance(out.get(k), dict) else {}
            for key, val in v.items():
                if key in RULE_CLASSES and isinstance(val, dict):
                    sub = dict(cur.get(key) if isinstance(cur.get(key), dict) else {}, **val)
                    sub = {s: x for s, x in sub.items() if x is not None}
                    if sub:
                        cur[key] = sub
                    else:
                        cur.pop(key, None)
                elif val is None:
                    cur.pop(key, None)
                else:
                    cur[key] = val
            if cur:
                out[k] = cur
            else:
                out.pop(k, None)
        elif k in ("projects", "targets") and isinstance(v, dict):
            cur = dict(out.get(k)) if isinstance(out.get(k), dict) else {}
            for name, o in v.items():
                if o is None:
                    cur.pop(name, None)
                else:
                    cur[name] = o
            if cur:
                out[k] = cur
            else:
                out.pop(k, None)
        elif v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def effective(pol: dict, project: Optional[str] = None, target: Optional[str] = None) -> dict:
    """The policy one target (or project) lives under: global, then its project's
    overrides, then its own."""
    out = {k: copy.deepcopy(pol[k]) for k in ("keep_all_hours", "thin", "target", "project")}
    for o in ((pol.get("projects") or {}).get(project) if project else None,
              (pol.get("targets") or {}).get(target) if target else None):
        for k, v in (o or {}).items():
            if k in ("target", "project"):
                out[k] = dict(out[k], **v)
            else:
                out[k] = copy.deepcopy(v)
    return out


def _keeps_more(mine: dict, theirs: dict, where: str) -> Optional[str]:
    """Why ``mine`` keeps versions longer or keeps more of them than ``theirs`` (two views from
    :func:`effective`, or two whole policies), or None. The thinning tiers are not compared: each
    keeps one version per clock-aligned window (:func:`plan`), so another spacing can keep more
    versions even where it is wider, and they stay the server's (:func:`looser`)."""
    if mine["thin"] != theirs["thin"]:
        return (f"{where}thin stays this server's {format_thin(theirs['thin'])!r}, because each tier keeps "
                "one version per clock-aligned window, so another spacing can keep more versions")
    if mine["keep_all_hours"] > theirs["keep_all_hours"]:
        return (f"{where}keep_all_hours {mine['keep_all_hours']:g} keeps everything longer than this "
                f"server's {theirs['keep_all_hours']:g}")
    for scope in ("target", "project", "global"):
        for cap in ("max_versions", "max_gib"):
            limit = theirs.get(scope, {}).get(cap)
            got = mine.get(scope, {}).get(cap)
            if limit is not None and (got is None or got > limit):
                said = "no cap" if got is None else f"{got:g}"
                return f"{where}{scope}.{cap} {said} is larger than this server's {limit:g}"
    return None


# by the server's mode, the modes a person's serve may take: "on" deletes, while "preview" and "off" delete
# nothing, and "off" also skips the planning pass that the other two run
MODES_UNDER = {"on": ("on",), "preview": ("preview", "on", "off"), "off": ("off",)}


def looser(pol: dict, ceiling: dict) -> Optional[str]:
    """Why the whole policy ``pol`` (:func:`coerce`) keeps more than ``ceiling``, the server's, or costs
    the server more, in one setting, or None when it does neither: a mode of ``MODES_UNDER`` the
    server's, no longer keep-all window, no larger caps, and every override no looser than the server's
    own policy. The thinning tiers stay the server's (:func:`_keeps_more`), and so does the check
    interval, which also paces the owner's workspace rules (serve/server.py:_retention_loop), as do the
    workspace's size and lifetime (``personal``) and its rules. A person's serve takes a retention
    change only when this is None (serve/handler_api.py:CAPPED_KEYS)."""
    mode, server_mode = pol["mode"], ceiling["mode"]
    if mode not in MODES_UNDER[server_mode]:
        if server_mode == "on":
            return (f"retention mode {mode!r} deletes nothing, so it keeps more than this server's 'on'; "
                    "you may choose 'on'")
        return (f"retention mode {mode!r} runs a planning pass, which this server's 'off' skips; you may "
                "choose 'off'")
    if pol["interval_minutes"] != ceiling["interval_minutes"]:
        return (f"retention interval_minutes stays this server's {ceiling['interval_minutes']:g}, because "
                "the same pass runs the owner's rules for your workspace")
    if pol["personal"] != ceiling["personal"] or pol["rules"] != ceiling["rules"]:
        return ("retention personal and rules stay this server's: the owner sets your workspace's size, "
                "lifetime and rules")
    why = _keeps_more(pol, ceiling, "retention ")
    if why:
        return why
    base = effective(ceiling)
    for kind, key in (("projects", "project"), ("targets", "target")):
        for name in sorted(pol.get(kind) or {}):
            why = _keeps_more(effective(pol, **{key: name}), base, f"retention {kind}.{name}: ")
            if why:
                return why
    return None


# ----------------------------------------------------------------------------- reading the state

def _iso_t(s) -> Optional[float]:
    if not isinstance(s, str) or not s:
        return None
    import datetime
    try:
        d = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        return time.mktime(d.timetuple()) + d.microsecond / 1e6     # zone-less: local time
    return d.timestamp()


def versions_held(data_dir: str, iids=None) -> Dict[str, dict]:
    """``{item id: {"desc", "vid", "kernel", "bytes"}}`` for every live ``version`` item: one
    kernel's instance of the content id ``vid`` (the descriptor is the item's meta, whose id is
    that content id), read in one query with each item's stored size; only the item ids ``iids`` when given."""
    from .items import retention_projection
    out = {}
    for doc in retention_projection.versions(data_dir, iids):
        meta = doc["meta"] if isinstance(doc.get("meta"), dict) else {}
        vid = meta.get("id") if isinstance(meta.get("id"), str) else doc["id"]
        meta["id"] = vid
        out[doc["id"]] = {"desc": meta, "vid": vid, "kernel": doc.get("kernel"),
                          "bytes": doc["byte_size"]}
    return out


def _resolver(held: Dict[str, dict]):
    """``resolve(name, kernel) -> [item ids]``: the instances a version name protects. An instance
    id names exactly that kernel's instance; a content id from ``kernel`` names that kernel's own
    instance, and with no kernel, or one that holds no instance of it, every instance."""
    from functools import cache
    from .versions import content_id, kernel_tag
    by_vid = {}
    for iid, e in held.items():
        by_vid.setdefault(e["vid"], {})[e["kernel"]] = iid

    @cache
    def resolve(name, kernel=None) -> List[str]:
        vid = content_id(name)
        inst = by_vid.get(vid)
        if vid is None or not inst:
            return []
        if vid != name:
            tag = name[len(vid) + 1:]
            return [i for k, i in inst.items() if isinstance(k, str) and kernel_tag(k) == tag]
        if kernel is not None and kernel in inst:
            return [inst[kernel]]
        return sorted(inst.values())
    return resolve


def _parents(held: Dict[str, dict], resolve) -> Dict[str, List[str]]:
    """``{item id: [the instances it is derived from]}``: an inline-SASS or patch state's parent
    and base, in its own kernel first. A source build or an import has none."""
    out: Dict[str, List[str]] = {}
    for iid, e in held.items():
        lin = e["desc"].get("lineage")
        if not isinstance(lin, dict) or lin.get("kind") in (None, "source-build", "import"):
            continue
        ps = [p for k in ("parent_id", "base_version_id") if isinstance(lin.get(k), str)
              for p in resolve(lin[k], e["kernel"]) if p != iid]
        if ps:
            out[iid] = ps
    return out


def _ids_in(path: str, rx=_NAME_RE) -> set:
    try:
        with open(path, "rb") as f:
            return set(rx.findall(f.read().decode("utf-8", "replace")))
    except OSError:
        return set()


def _project_of(data_dir: str) -> Dict[str, str]:
    """``{artifact name: project id}`` from the project documents."""
    from .names import artifact_name
    out = {}
    for p in glob.glob(os.path.join(data_dir, "projects", "*.json")):
        if p.endswith(".index.json"):
            continue
        try:
            with open(p) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            continue
        pid = doc.get("id") if isinstance(doc, dict) else None
        pid = pid if isinstance(pid, str) and pid else os.path.basename(p)[:-5]
        for t in (doc.get("targets") or []) if isinstance(doc, dict) else []:
            tid = t.get("id") if isinstance(t, dict) else None
            if isinstance(tid, str) and tid:
                out[artifact_name(pid, tid)] = pid
    return out


def _bases_of(parents: Dict[str, List[str]], start, within) -> set:
    """The states in ``within`` that the states ``start`` are derived from (an inline-SASS or
    patch state's parent and base, :func:`_parents`), transitively."""
    need, todo, seen = set(), list(start), set()
    while todo:
        iid = todo.pop()
        if iid in seen:
            continue
        seen.add(iid)
        for p in parents.get(iid) or ():
            if p in within:
                need.add(p)
                todo.append(p)
    return need


def _children_first(parents: Dict[str, List[str]], ids: List[str]) -> List[str]:
    """``ids`` with each derived state before the states it is derived from (otherwise in plan
    order), so a batch never takes a base while a later batch still holds a dependant."""
    depth: Dict[str, int] = {}

    def d(iid, guard=0):
        if iid not in depth:
            depth[iid] = 1 + max([d(p, guard + 1) for p in parents.get(iid) or () if guard < 64]
                                 or [-1])
        return depth[iid]
    return sorted(ids, key=lambda v: -d(v))


def _adder(out: Dict[str, List[str]], resolve):
    """``add(names, why, kernel=None)``: each name's instances (``resolve``) into ``out``."""
    def add(ids, why, kernel=None):
        for v in ids:
            if not isinstance(v, str):
                continue
            for iid in resolve(v, kernel):
                out.setdefault(iid, [])
                if why not in out[iid]:
                    out[iid].append(why)
    return add


def _head_protection(data_dir: str, out: Dict[str, List[str]], resolve) -> set:
    """What the heads protect, into ``out`` (by item id): the names versions go by (a content id
    of the alias's own kernel, or another kernel's exact instance id), the reference pins, the
    stars, each person's undo list near its cursor and the tutorial prior, each in the kernel it
    belongs to -> the kernels a queued or running run job holds. The judgment and the final check
    both read it, so they apply one rule. A head that cannot be read raises, so what it names is
    never taken for unnamed."""
    from . import items
    from .items.workspace_records import TUTORIAL_HEAD, TUTORIAL_OWNER
    from .marks import KIND as BOOKMARK_KIND
    from .items.job_keys import live_names
    from .versions import alias_kernel
    add = _adder(out, resolve)
    for kernel, doc in items.heads.read_all(data_dir, "current").items():
        add([doc.get("version")], "named", kernel)
    aliases = items.heads.read_all(data_dir, "aliases").values()
    for doc in aliases:
        for alias, value in (doc.get("aliases") if isinstance(doc.get("aliases"), dict)
                             else {}).items():
            add([value], "named", alias_kernel(alias))
    for doc in aliases:
        for kernel, config in (doc.get("ref_config") if isinstance(doc.get("ref_config"), dict)
                               else {}).items():
            add(_NAME_RE.findall(json.dumps(config)), "reference", kernel)
    for kernel, doc in items.heads.read_all(data_dir, "positions").items():
        add(_NAME_RE.findall(json.dumps(doc.get(BOOKMARK_KIND) or {})), "bookmark", kernel)
        undo = doc.get("undo") if isinstance(doc.get("undo"), dict) else {}
        for u in undo.values():
            es = (u.get("entries") or []) if isinstance(u, dict) else []
            cur = u.get("cursor") if isinstance(u, dict) and isinstance(u.get("cursor"), int) \
                else len(es) - 1
            # the last few steps back, and every step forward (the newest work after ↶)
            near = es[max(0, cur - UNDO_NEAR):]
            add([e.get("state") for e in near if isinstance(e, dict)], "undo", kernel)
            add(_NAME_RE.findall(json.dumps(u.get("tips") or [] if isinstance(u, dict) else [])),
                "undo", kernel)
    add(_NAME_RE.findall(json.dumps(items.heads.read(data_dir, TUTORIAL_OWNER, TUTORIAL_HEAD))),
        "tutorial prior")
    return set(live_names(data_dir))


def _close(out: Dict[str, List[str]], held: Dict[str, dict], live: set,
           parents: Dict[str, List[str]]) -> None:
    """Every version of a kernel a live run holds, then the bases a protected derived state
    rebuilds first, transitively."""
    def add(iid, why):
        out.setdefault(iid, [])
        if why not in out[iid]:
            out[iid].append(why)
    for iid, e in held.items():
        if e["kernel"] in live:
            add(iid, "live run")
    todo = list(out)
    while todo:
        for p in parents.get(todo.pop()) or ():
            if p not in out:
                add(p, "lineage base")
                todo.append(p)


def _naming(data_dir: str, kind: str, vids: set) -> List[dict]:
    """The items of ``kind`` whose stored document holds a version name (:data:`_NAME_RE`) of one of the content ids
    ``vids``, oldest publication first, as items.list_items orders them: a prefilter on the raw text, which only
    widens, since every name in an item's meta is in its document's text too, and a name's content id is its
    first 26 characters (versions.py:content_id)."""
    from . import items
    out = []
    with items.reading(data_dir) as db:
        for (raw,) in db.execute("SELECT document FROM pubs WHERE kind=? ORDER BY published_ns,iid", (kind,)):
            if any(n[:26] in vids for n in _NAME_RE.findall(raw)):
                out.append(json.loads(raw))
    return out


def protection(data_dir: str, workdir: str, held: Dict[str, dict], scope: bool = False) -> tuple:
    """One look at what protects the version items ``held`` (:func:`versions_held`) ->
    ``(why, measured, parents)``: ``{item id: [why that version item never goes]}`` (module
    docstring), the instances some run measured, and each derived state's bases
    (:func:`_parents`). The heads, the kernels' own files (patch trees, bench ledgers, drafts),
    what captures and comparisons name, and the versions of runs whose results are still stored
    (a run that owns an item) or whose row or a note's fields carry an acceptance or a review
    (items/run_items.py), each in the kernel it belongs to. Read generously: keeping a version too
    many is the safe side.

    With ``scope``, ``held`` is only some of the store's versions, with every instance of each content id among them,
    and the captures, comparisons and runs are read only where they may name one (:func:`_naming`,
    retention_projection.runs), so the answer for each of ``held`` is the one the whole store gives (the owner's free
    asks it so inside its store write, serve/space.py:_versions_stay). Without it, the queries are the whole store's
    and retention.apply asks it so."""
    from . import items
    from .items import retention_projection
    from .items.workspace_records import read_offered
    resolve = _resolver(held)
    parents = _parents(held, resolve)
    why: Dict[str, List[str]] = {}
    add = _adder(why, resolve)
    live = _head_protection(data_dir, why, resolve)
    for p, reason in _protecting_files(data_dir, workdir):
        add(_ids_in(p), reason, os.path.basename(os.path.dirname(p)))
    add(_NAME_RE.findall(json.dumps(read_offered(data_dir))), "tutorial prior")
    vids = {e["vid"] for e in held.values()} if scope else None
    for kind, reason in (("capture", "trace"), ("compare", "comparison")):
        for it in items.list_items(data_dir, kind) if vids is None else _naming(data_dir, kind, vids):
            add(_NAME_RE.findall(json.dumps(it.get("meta"), default=str)), reason, it.get("kernel"))
    if vids is None:
        with items.reading(data_dir) as db:
            owned = {r[0] for r in db.execute(
                "SELECT DISTINCT owner_id FROM pubs WHERE owner_kind='run'")}
        evidence = retention_projection.note_evidence(data_dir)
        references = retention_projection.run_references(data_dir)
    else:
        # a run's references count only when they are content ids (_VID_RE below), so held's are all it may name
        references = list(retention_projection.run_references(data_dir, vids))
        rids = sorted({r[0] for r in references})
        with items.reading(data_dir) as db:
            owned = {r[0] for r in db.execute(
                "SELECT DISTINCT owner_id FROM pubs WHERE owner_kind='run' AND owner_id IN"
                " (SELECT value FROM json_each(?))", (json.dumps(rids),))}
        evidence = retention_projection.note_evidence(data_dir, rids)
    measured = set()
    for rid, kernel, refs, carries in references:
        refs = [ref for ref in refs if _VID_RE.fullmatch(ref)]
        measured.update(iid for ref in refs for iid in resolve(ref, kernel))
        if rid in owned:
            add(refs, "stored result", kernel)
        if carries or rid in evidence:
            add(refs, "evidence", kernel)
    _close(why, held, live, parents)
    return why, measured, parents


# ----------------------------------------------------------------------------- the plan

def _tier_label(t: dict) -> str:
    return format_thin([t]).replace(":", "/")


def plan(data_dir: str, workdir: str, pol: Optional[dict] = None, now: Optional[float] = None,
         target: Optional[str] = None, project: Optional[str] = None,
         ids: bool = False) -> dict:
    """The dry run: what retention would delete now and why, and what it keeps."""
    from .items import run_pages
    pol = pol or load(data_dir)[0]
    now = time.time() if now is None else now
    held = versions_held(data_dir)
    projects = _project_of(data_dir)
    rows: Dict[str, dict] = {}
    thinned = run_pages.count(data_dir, "thinned")
    # one row per version item: each kernel's instance by its own kernel's policy
    for iid, e in held.items():
        v, name = e["desc"], e["kernel"]
        t = _iso_t(v.get("created_at"))
        rows[iid] = {"id": iid, "version": e["vid"], "target": name or "?",
                     "project": projects.get(name),
                     "t": t if t is not None else now, "bytes": e["bytes"],
                     "kind": (v.get("lineage") or {}).get("kind"),
                     "label": v.get("label"), "created_at": v.get("created_at")}
    prot, measured, parents = protection(data_dir, workdir, held)
    delete: Dict[str, str] = {}
    young: set = set()          # inside its keep-all window: never thinned, never capped
    by_target: Dict[str, List[dict]] = {}
    for r in rows.values():
        by_target.setdefault(r["target"], []).append(r)
    policies = {}

    def policy_for(project=None, target=None):
        # Only explicit overrides distinguish policies. The plan reads these private copies,
        # so thousands of targets with the default policy share one copy for this call alone.
        key = (project if project and (pol.get("projects") or {}).get(project) else None,
               target if target and (pol.get("targets") or {}).get(target) else None)
        if key not in policies:
            policies[key] = effective(pol, *key)
        return policies[key]

    target_policies = {name: policy_for(projects.get(name), name) for name in by_target}
    for name, vs in by_target.items():
        tp = target_policies[name]
        cut = now - tp["keep_all_hours"] * 3600
        buckets: Dict[tuple, List[dict]] = {}
        for r in vs:
            if r["t"] >= cut:
                young.add(r["id"])
                continue
            age_h = (now - r["t"]) / 3600
            tier = None
            for i, tr in enumerate(tp["thin"]):
                if age_h >= tr["after_hours"]:
                    tier = (i, tr)
            if tier is None:
                continue
            i, tr = tier
            buckets.setdefault((i, int(r["t"] // (tr["every_minutes"] * 60))), []).append(r)
        for (i, _w), rs in buckets.items():
            if len(rs) < 2:
                continue
            keep = [r for r in rs if r["id"] in prot]
            if not keep:
                ms = [r for r in rs if r["id"] in measured]
                keep = [max(ms or rs, key=lambda r: r["t"])]
            why = "thin " + _tier_label(tp["thin"][i])
            for r in rs:
                if r not in keep:
                    delete[r["id"]] = why
    over = []

    thinned_by = dict(delete)       # thinning's choices, before a base is held back

    def bases_of_kept() -> set:
        """The bases the states that stay rebuild from, transitively."""
        return _bases_of(parents, [v for v in rows if v not in delete], rows)

    needed: set = set()

    def cap(scope: str, name: str, group: List[dict], caps: dict):
        mn, mg = caps.get("max_versions"), caps.get("max_gib")
        mb = None if mg is None else int(mg * _GIB)
        live = sorted((r for r in group if r["id"] not in delete), key=lambda r: r["t"])
        n, b = len(live), sum(r["bytes"] for r in live)
        for r in live:
            if (mn is None or n <= mn) and (mb is None or b <= mb):
                break
            if r["id"] in prot or r["id"] in young or r["id"] in needed:
                continue
            delete[r["id"]] = "cap " + scope
            n, b = n - 1, b - r["bytes"]
        if (mn is not None and n > mn) or (mb is not None and b > mb):
            over.append({"scope": scope, "name": name, "versions": n, "bytes": b,
                         "max_versions": mn, "max_gib": mg,
                         "why": "protected, recent and base versions alone exceed it"})

    by_project: Dict[str, List[dict]] = {}
    for r in rows.values():
        if r["project"]:
            by_project.setdefault(r["project"], []).append(r)
    project_policies = {pid: policy_for(pid) for pid in by_project}
    # the caps, until the bases they hold back settle: a base whose dependent a cap took is
    # free again (back to thinning's choice for it), and the caps run once more
    for _round in range(8):
        needed = bases_of_kept()
        for p in needed:
            delete.pop(p, None)
        needed = bases_of_kept()
        over.clear()
        for name, vs in by_target.items():
            cap("target", name, vs, target_policies[name]["target"])
        for pid, vs in by_project.items():
            cap("project", pid, vs, project_policies[pid]["project"])
        cap("global", "*", list(rows.values()), pol["global"])
        freed = needed - bases_of_kept()
        if not freed:
            break
        for p in freed:
            if p in thinned_by:
                delete[p] = thinned_by[p]
    # past the keep-all window, an unprotected version that stays is kept slim, oldest first (versions.slimmable),
    # but a project target's, whose Work from here writes the build's files back from its whole artifact, a base a
    # state that stays is built on, and one this process found must stay whole (_SLIM_SKIP)
    from .versions import slimmable
    stays_whole = bases_of_kept() | _SLIM_SKIP.get(_last_key(data_dir), set())
    slim = sorted((r for v, r in rows.items() if v not in delete and v not in young and v not in prot
                   and v not in stays_whole and r["project"] is None and slimmable(held[v]["desc"])),
                  key=lambda r: (r["t"], r["id"]))
    # the report
    gone = [dict(rows[v], reason=why) for v, why in delete.items()]
    if target is not None:
        gone = [g for g in gone if g["target"] == target]
        slim = [r for r in slim if r["target"] == target]
    if project is not None:
        gone = [g for g in gone if g["project"] == project]
        slim = [r for r in slim if r["project"] == project]
    by_reason: Dict[str, dict] = {}
    by_tgt: Dict[str, dict] = {}
    for g in gone:
        a = by_reason.setdefault(g["reason"], {"versions": 0, "bytes": 0})
        a["versions"] += 1
        a["bytes"] += g["bytes"]
        t = by_tgt.setdefault(g["target"], {"target": g["target"], "versions": 0, "bytes": 0,
                                            "kept": 0})
        t["versions"] += 1
        t["bytes"] += g["bytes"]
    for name, vs in by_target.items():
        if name in by_tgt:
            by_tgt[name]["kept"] = sum(1 for r in vs if r["id"] not in delete)
    why_kept: Dict[str, int] = {}
    for v, whys in prot.items():
        if v in rows:
            for w in whys:
                why_kept[w] = why_kept.get(w, 0) + 1
    held_b = sum(r["bytes"] for r in rows.values())
    out = {"schema": "kernelscope/retention-plan@1", "mode": pol["mode"],
           "t": int(now), "policy": summary(pol),
           "versions": len(rows), "bytes": held_b, "thinned_before": thinned,
           "delete": {"versions": len(gone), "bytes": sum(g["bytes"] for g in gone)},
           "keep": {"versions": len(rows) - len(delete),
                    "bytes": held_b - sum(rows[v]["bytes"] for v in delete)},
           # of what stays, the versions kept slim and what they hold now, nearly all of which slimming frees
           "slim": {"versions": len(slim), "bytes": sum(r["bytes"] for r in slim)},
           "by_reason": dict(sorted(by_reason.items())),
           "targets": sorted(by_tgt.values(), key=lambda t: -t["bytes"])[:TOP_TARGETS],
           "protected": {"versions": sum(1 for v in prot if v in rows),
                         "by_reason": dict(sorted(why_kept.items(), key=lambda kv: -kv[1]))},
           "over_cap": over}
    if target is not None:
        out["target"] = target
    if project is not None:
        out["project"] = project
    if ids:
        out["ids"] = sorted(({k: g[k] for k in ("id", "version", "target", "project",
                                                 "created_at", "bytes", "reason", "label")}
                             for g in gone),
                            key=lambda g: (g["target"], stamp_key(g["created_at"])))
    out["_delete"] = {g["id"]: g for g in gone}
    out["_slim"] = [r["id"] for r in slim]
    return out


def summary(pol: dict) -> dict:
    """The policy as people read it."""
    return {"mode": pol["mode"], "keep_all_hours": pol["keep_all_hours"],
            "thin": format_thin(pol["thin"]), "target": pol["target"],
            "project": pol["project"], "global": pol["global"],
            "interval_minutes": pol["interval_minutes"],
            "rules": copy.deepcopy(pol["rules"]),
            "overrides": {"projects": sorted(pol.get("projects") or {}),
                          "targets": sorted(pol.get("targets") or {})}}


# ----------------------------------------------------------------------------- applying it

def read_log(data_dir: str, limit: int = 200) -> List[dict]:
    """What retention removed, newest first: the log row of each ``thinned`` item."""
    from . import items
    rows = [it["meta"]["log"] for it in items.list_items(data_dir, "thinned")
            if isinstance((it.get("meta") or {}).get("log"), dict)]
    rows.sort(key=lambda r: (r.get("t") or 0, r.get("id") or ""), reverse=True)
    return rows[:limit]


def apply(data_dir: str, workdir: str, the_plan: dict, actor: str = "retention",
          still_on=None) -> dict:
    """Delete what ``the_plan`` names, a batch at a time, durably before returning. A batch holds
    the families of its kernels, so none of their writers runs beside it, and is judged once
    (:func:`_judge`). What goes is logged as ``thinned`` items and removed in one transaction whose
    final check (:func:`_unchanged`) finds that nothing protects it since the judgment; a batch
    that fails the check takes its log back and is judged again, at most three times. Unrelated
    writes never fail it. ``still_on`` is asked before each batch, so switching retention off ends
    the pass, and a removal that fails takes its log back."""
    from . import items
    todo = dict(the_plan.get("_delete") or {})
    run_id = "rt_" + format(int(time.time()), "x") + os.urandom(3).hex()
    done, skipped = [], []
    # a dependant goes in the same batch as its base or an earlier one: a star that lands on it
    # between batches keeps it, and the batch that holds its base then keeps that too
    first = versions_held(data_dir)
    ids = _children_first(_parents(first, _resolver(first)), list(todo))
    stopped = None
    for i in range(0, len(ids), BATCH):
        batch = ids[i:i + BATCH]
        kernels = {v: {k for k in ((first.get(v) or {}).get("kernel"), todo[v].get("target"))
                       if isinstance(k, str)} for v in batch}
        # the families of the batch's kernels first (the lock order: family, then the store), so
        # a kernel delete never runs beside the thinned items and removals this batch writes
        with contextlib.ExitStack() as families:
            busy = set()
            for kernel in sorted(set().union(*kernels.values())):
                try:
                    families.enter_context(items.family.exclusive(
                        data_dir, [kernel], what="retention", wait_s=0))
                except items.family.FamilyBusy:
                    busy.add(items.family.root(kernel))
            blocked = [v for v in batch if any(items.family.root(k) in busy for k in kernels[v])]
            skipped.extend({"id": v, "why": "its kernel is busy"} for v in blocked)
            batch = [v for v in batch if v not in blocked]
            if not batch:
                continue
            if still_on is not None and not still_on():
                stopped = "retention was switched out of mode on"
                break
            for _attempt in range(3):
                mark, held, why, go = _judge(data_dir, workdir, batch)
                t = int(time.time())
                # the log row names the content id readers know; ``item`` the instance that goes
                rows = {v: {"t": t, "run": run_id, "by": actor, "id": held[v]["vid"], "item": v,
                            "target": todo[v]["target"], "project": todo[v].get("project"),
                            "label": todo[v].get("label"), "created_at": todo[v].get("created_at"),
                            "bytes": held[v]["bytes"], "reason": todo[v]["reason"]}
                        for v in batch if v in go}
                removed = _remove_logged(data_dir, held, rows, run_id, mark) if rows else set()
                if removed is not None:
                    break
            for v in batch:
                if removed is not None and v in removed:
                    done.append(rows[v])
                    continue
                if v in go:
                    reason = ("gone already" if removed is not None
                              else "the workspace changed while retention was checked")
                elif v in why:
                    reason = "it became protected: " + ", ".join(why[v])
                elif v not in held:
                    reason = "gone already"
                else:
                    reason = ("a state that stays is built on it" if held[v]["kernel"]
                              else "its item names no kernel")
                skipped.append({"id": v, "why": reason})
    slimmed = {"versions": 0, "bytes": 0, "waiting": 0}
    if stopped is None:
        try:
            _slim_kept(data_dir, workdir, the_plan.get("_slim") or [], still_on, slimmed)
        except Exception as exc:              # noqa: BLE001 - the deletions above stand, and the result says so
            slimmed["error"] = f"{type(exc).__name__}: {exc}"[:300]
            logging.getLogger(__name__).warning("slimming in %s stopped: %s", data_dir, slimmed["error"])
    return {"run": run_id, "deleted": len(done), "bytes": sum(r["bytes"] for r in done),
            "skipped": skipped, "slimmed": slimmed, **({"stopped": stopped} if stopped else {})}


def _slim_kept(data_dir: str, workdir: str, ids: List[str], still_on=None, done: Optional[dict] = None) -> dict:
    """Keep the plan's ``ids`` slim (versions.slim), oldest first, :data:`SLIM_BATCH` at a time, the way a deletion
    batch goes: the families of the batch's kernels first, each taken exclusively without waiting, then deletion's
    judgment (:func:`_judge`, which also keeps every base a state is built on whole), and each version's swap guarded
    by the final check (:func:`_unchanged`) inside its transaction. A version whose kernel is busy, and what a batch
    leaves past :data:`SLIM_HOLD_S` or the pass past :data:`SLIM_BUDGET_S`, wait for the next pass. One whose
    artifact shows it must stay whole is remembered (_SLIM_SKIP) -> ``done`` (counted into as it goes, so a caller
    keeps the count when a pass raises), ``{versions, bytes, waiting}``: how many were slimmed, the stored bytes that
    freed, which the disk gets back when the serve next starts (items.rewrite), and how many this pass left whole
    because their kernel was busy or the time ran out, which the next pass plans and tries again. The page says so,
    since a request of the person's own page holds the kernel it opens for a few seconds, and Run now would otherwise
    slim nothing without a word. A pass that retention's mode stopped counts none."""
    from . import items, versions
    done = {"versions": 0, "bytes": 0, "waiting": 0} if done is None else done
    skip = _SLIM_SKIP.setdefault(_last_key(data_dir), set())
    first = versions_held(data_dir)
    todo = [v for v in ids if v not in skip and (first.get(v) or {}).get("kernel")]
    deadline = time.monotonic() + SLIM_BUDGET_S
    for i in range(0, len(todo), SLIM_BATCH):
        if still_on is not None and not still_on():
            break
        if time.monotonic() > deadline:
            done["waiting"] += len(todo) - i        # not judged yet: the next pass plans them again
            break
        batch = todo[i:i + SLIM_BATCH]
        with contextlib.ExitStack() as families:
            # the hold counts from the first family taken, the judgment's scans included
            until = min(deadline, time.monotonic() + SLIM_HOLD_S)
            busy = set()
            for kernel in sorted({first[v]["kernel"] for v in batch}):
                try:
                    families.enter_context(items.family.exclusive(data_dir, [kernel], what="retention", wait_s=0))
                except items.family.FamilyBusy:
                    busy.add(kernel)
            # deletion's judgment: a slimmable version derives from nothing, so the bases it keeps are those of states
            # outside the batch, which is every base a state is built on
            mark, held, _why, go = _judge(data_dir, workdir, batch)
            tried = False
            for n, v in enumerate(batch):
                if tried and time.monotonic() > until:
                    # one attempt a batch at least, so a store whose scans are slow still slims
                    done["waiting"] += sum(1 for w in batch[n:] if w in go)
                    break
                if v not in go:
                    continue
                if held[v]["kernel"] in busy:
                    done["waiting"] += 1
                    continue
                tried = True
                if not _files_unchanged(data_dir, [v], held, mark):
                    continue                    # a draft, ledger or patch tree came to name it since the judgment
                try:
                    freed = versions.slim(data_dir, v, guard=lambda v=v: _unchanged(data_dir, [v], held, mark))
                except versions.KeepsWhole:
                    skip.add(v)
                    continue
                except items.family.FamilyBusy:
                    done["waiting"] += 1
                    continue
                except Exception as exc:              # noqa: BLE001 - one version never stops the pass
                    skip.add(v)
                    logging.getLogger(__name__).warning("version %s in %s stays whole until the serve starts "
                                                        "again: slimming it failed with %s: %s", v, data_dir,
                                                        type(exc).__name__, exc)
                    continue
                if freed is not None:
                    done["versions"] += 1
                    done["bytes"] += freed
    return done


def _judge(data_dir: str, workdir: str, batch: List[str]) -> tuple:
    """One look at a batch under its families' holds -> ``(mark, held, why, go)``: the newest
    publication the look can see (the final check reads what came after it), the version items,
    why each protected one stays (:func:`protection`), and which of ``batch`` may go. What stays
    keeps the bases it rebuilds from (the plan's rule), the states this batch skips among them."""
    mark = judgment_mark(data_dir, workdir)
    held = versions_held(data_dir)
    why, _measured, parents = protection(data_dir, workdir, held)
    go = {v for v in batch if v in held and v not in why and held[v]["kernel"]}
    while kept := go & _bases_of(parents, [v for v in held if v not in go], held):
        go -= kept
    return mark, held, why, go


def judgment_mark(data_dir: str, workdir: str) -> tuple:
    """What a judgment can see, taken before it looks -> ``(rowid, name, workdir, files)``: the newest publication,
    and each protecting file (:func:`_protecting_files`) with its stat. :func:`_unchanged` reads the publications after
    it, and :func:`_files_unchanged` the files that changed since, so a writer under another kernel's family (a draft
    of kernel B on a state of kernel A) slips past the families the batch holds only in the moment between that file
    check and the removal's commit."""
    from . import items
    files = {p: _file_key(p) for p, _why in _protecting_files(data_dir, workdir)}
    with items.reading(data_dir) as db:
        mark = db.execute("SELECT rowid,name FROM pubs ORDER BY rowid DESC LIMIT 1").fetchone()
    return tuple(mark or (0, "")) + (workdir, files)


def _protecting_files(data_dir: str, workdir: str) -> List[Tuple[str, str]]:
    """The files that protect the versions they name, each with why (:func:`protection`): the kernels' patch trees
    and bench ledgers in the work dir, and the drafts, each in its kernel's folder."""
    found = [(p, why) for name, why in (("patches.json", "patch tree"), ("bench_ledger.json", "bench ledger"))
             for p in glob.glob(os.path.join(workdir, "*", name))]
    return found + [(p, "draft") for p in glob.glob(os.path.join(data_dir, "drafts", "*", "*.json"))]


def _file_key(path: str):
    """A file's identity for :func:`judgment_mark`, None when it is gone."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


# What a publication after the judgment's mark can name that protects a state: a derived
# version's lineage, a trace or comparison, or a run with a result or evidence (the run is new, or
# a child of it is). Read generously, as text in those fields. Once the mark row itself has gone
# (replaced or removed), a new row can take its rowid or one below it, so every row is read
# instead, apart from the batch's own versions, whose lineage may name each other.
_NEW_NAMES = """
WITH fresh AS (SELECT kind,iid,owner_kind,owner_id,document FROM pubs
               WHERE rowid>(SELECT CASE WHEN EXISTS(SELECT 1 FROM pubs WHERE rowid=:mark AND
                                                    name=:name) THEN :mark ELSE 0 END)
               AND NOT (kind='version' AND iid IN (SELECT value FROM json_each(:go)))),
named AS (SELECT kind,iid,document FROM fresh WHERE kind IN ('version','capture','compare','run')
          UNION ALL SELECT p.kind,p.iid,p.document FROM fresh f
          JOIN pubs p ON p.kind='run' AND p.iid=f.owner_id WHERE f.owner_kind='run')
SELECT 1 FROM named n,json_each(:tokens) w,
     json_tree(n.document,CASE n.kind WHEN 'version' THEN '$.meta.lineage' ELSE '$.meta' END) j
WHERE j.type='text' AND instr(j.atom,w.value)>0
  AND (n.kind!='run' OR json_extract(n.document,'$.meta.acceptance') IS NOT NULL
       OR json_extract(n.document,'$.meta.review') IS NOT NULL
       OR EXISTS(SELECT 1 FROM pubs c WHERE c.owner_kind='run' AND c.owner_id=n.iid))
LIMIT 1"""


def _unchanged(data_dir: str, go, held: Dict[str, dict], mark) -> bool:
    """The final check, inside the removal's transaction: no head protects a state in ``go`` now
    (:func:`_head_protection`, the judgment's own rule) and no publication since the judgment's
    ``mark`` names one (``_NEW_NAMES``, which reads the rows after it, or every row once the mark
    row has gone). The batch's families keep their own kernels' writers out, so this covers what
    other kernels added meanwhile. The protecting files are checked just before the transaction
    (:func:`_files_unchanged`)."""
    from . import items
    named: Dict[str, List[str]] = {}
    live = _head_protection(data_dir, named, _resolver(held))
    if set(go) & set(named) or any(held[v]["kernel"] in live for v in go):
        return False
    tokens = sorted({t for v in go for t in (v, held[v]["vid"])})
    with items.reading(data_dir) as db:
        return db.execute(_NEW_NAMES, {"mark": mark[0], "name": mark[1], "go": json.dumps(sorted(go)),
                                       "tokens": json.dumps(tokens)}).fetchone() is None


def _files_unchanged(data_dir: str, go, held: Dict[str, dict], mark) -> bool:
    """The final check's part for the protecting files (:func:`_protecting_files`): no file that changed since the
    judgment's ``mark`` names a state in ``go`` now (protection's rule). It runs just before the removal's
    transaction, not inside it: a file writer of another kernel (a draft of kernel B on a state of kernel A) holds
    only its own family, so the store's lock would not hold it back, and file reads under that lock would hold every
    writer of the store meanwhile."""
    _rowid, _name, workdir, files = mark
    named: Dict[str, List[str]] = {}
    add = _adder(named, _resolver(held))
    for p, why in _protecting_files(data_dir, workdir):
        if _file_key(p) != files.get(p):
            add(_ids_in(p), why, os.path.basename(os.path.dirname(p)))
    return not set(go) & set(named)


def _remove_logged(data_dir: str, held: Dict[str, dict], rows: Dict[str, dict], run_id: str,
                   mark) -> Optional[set]:
    """Log ``rows`` as ``thinned`` items, then remove their version items in one transaction
    guarded by :func:`_unchanged`, once :func:`_files_unchanged` holds -> the item ids removed, or
    None when a check failed. Each row whose item was not removed takes its log back."""
    from . import items
    if not _files_unchanged(data_dir, list(rows), held, mark):
        return None
    logs = {v: ("thinned", f"{v}.{run_id}") for v in rows}
    checked = []

    def unchanged():
        checked.append(_unchanged(data_dir, list(rows), held, mark))
        return checked[-1]
    try:
        for v, row in rows.items():
            items.publish(data_dir, *logs[v], {"log": row, "version": held[v]["desc"]},
                          kernel=held[v]["kernel"])
        gone = items.remove(data_dir, [("version", v) for v in rows], guard=unchanged)
    except BaseException:
        with contextlib.suppress(Exception):
            items.remove(data_dir, list(logs.values()))
        raise
    removed = {iid for kind, iid in gone if kind == "version"} if checked and checked[-1] else None
    back = [log for v, log in logs.items() if removed is None or v not in removed]
    if back:
        items.remove(data_dir, back)
    return removed


def run(data_dir: str, workdir: str, *, apply_it: bool, actor: str = "retention",
        pol: Optional[dict] = None, now: Optional[float] = None,
        at_most: Optional[int] = None) -> dict:
    """Plan, and apply when asked and the mode is ``on``; remembers the result for status.
    ``at_most``: what the person confirmed; a plan that deletes more deletes nothing."""
    pol, why = (pol, None) if pol is not None else load(data_dir)
    p = plan(data_dir, workdir, pol, now=now)
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    if why:
        out["policy_error"] = why
    if apply_it and pol["mode"] == "on":
        if at_most is not None and p["delete"]["versions"] > at_most:
            out["over_confirmed"] = {"confirmed": at_most, "would_delete": p["delete"]["versions"]}
        else:
            # the stored mode is read again before each batch: switching it off stops the pass
            out["applied"] = apply(data_dir, workdir, p, actor,
                                   still_on=lambda: load(data_dir)[0]["mode"] == "on")
    with _LAST_LOCK:
        _LAST[_last_key(data_dir)] = {"t": int(time.time()), "mode": pol["mode"],
                      "would_delete": p["delete"], "would_slim": p["slim"], "versions": p["versions"],
                      "bytes": p["bytes"], "over_cap": len(p["over_cap"]),
                      **({"applied": {k: out["applied"][k] for k in ("run", "deleted", "bytes", "slimmed")}}
                         if "applied" in out else {})}
    return out


def last(data_dir: str) -> dict:
    with _LAST_LOCK:
        return dict(_LAST.get(_last_key(data_dir), {}))


def note_failure(data_dir: str, why: str) -> None:
    with _LAST_LOCK:
        _LAST.setdefault(_last_key(data_dir), {}).update({"t": int(time.time()), "error": why[:300]})
