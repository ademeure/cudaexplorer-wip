"""The serve's global scheduling preset: ``sched_default`` in settings.json, the global level of this
serve's ``inline_sass``, ``sass_textedit`` and ``kbox_reschedule`` (rsi_core.sched_presets,
docs/sched/SCHED_MODES.md "Configuration levels and precedence").

The most specific level that is set wins: one edit's ``sched`` (or an inline block's ``sched(...)``), then
the request's ``mode``, then this setting, then the serve's own ``KG_SCHED_DEFAULT``, then the built-in
default. A global level never names a lowering (``sched_presets.check_global``), which only a block or an
edit may name; ``exact``, which a global level does take, has no floor layer, so its builds stay
unverified. Like history_merge's window, the
setting is read from the file on every op, so a lane worker sees a change at once. A stored value that no
longer parses refuses the op that reads it, never falls back.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional, Sequence, Tuple

from rsi_core import sched_presets as _presets

from ..inline_sass.syntax import BLOCK_SCHED_MODES, SCHED_MODES, global_sched, sched_spelling

#: the settings.json key, and the ``via`` a result names for it
SETTING = "sched_default"
VIA = "serve setting"


def coerce(value) -> Optional[str]:
    """The canonical spelling to store, or None (back to the default); ``ValueError`` in words."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{SETTING}' must be one of {', '.join(SCHED_MODES)}, or null for the "
                         f"built-in default ({_presets.DEFAULT})")
    return global_sched(value.strip(), where=f"the serve setting {SETTING}").spelling


def stored(data_dir: Optional[str]):
    """The value settings.json holds, as written: None when unset, or when the file is missing or
    unreadable (every serve setting then reads as its default, serve/server.py:_load_settings). A value
    that is not a preset spelling (a number, an empty string) comes back as it is, so its reader refuses
    it rather than skip it."""
    if not data_dir:
        return None
    try:
        with open(os.path.join(data_dir, "settings.json")) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d.get(SETTING) if isinstance(d, dict) else None


def global_level(data_dir: Optional[str],
                 env: Optional[Dict[str, str]] = None) -> Tuple[Optional[str], Optional[str]]:
    """``(spelling, via)`` of the global level, or ``(None, None)``: the serve setting, else the serve's
    ``KG_SCHED_DEFAULT``."""
    value = stored(data_dir)
    if value is not None:
        return str(value), VIA
    value = ((os.environ if env is None else env).get(_presets.ENV) or "").strip()
    return (value, _presets.ENV) if value else (None, None)


def resolve(data_dir: Optional[str], levels: Iterable[Tuple[str, Optional[str]]] = (), *,
            allowed: Sequence[str] = SCHED_MODES,
            env: Optional[Dict[str, str]] = None) -> Tuple[_presets.Sched, str, Optional[str]]:
    """``(sched, source, via)``: ``levels`` are the ones more specific than the global level, most specific
    first, as ``(source, spelling or None)``. A spelling that does not parse, or that its level does not
    offer, raises ``SchedSpellingError`` naming the level; it never falls through to a less specific one."""
    spelling, via = global_level(data_dir, env)
    for source, value in list(levels) + [("global", spelling)]:
        if value is None or (source != "global" and not str(value).strip()):
            continue
        if source == "global":
            where = f"the serve setting {SETTING}" if via == VIA else via
            return global_sched(str(value), where=where), source, via
        sched = sched_spelling(str(value), allowed=allowed, where=f"this {source}'s sched")
        return sched, source, None
    return _presets.parse(_presets.DEFAULT), "default", None


def warm_preset(data_dir: Optional[str], env: Optional[Dict[str, str]] = None) -> str:
    """The preset a warm-up loads: the global level's (this setting, else ``KG_SCHED_DEFAULT``), else the
    built-in default. A global spelling that no longer parses warms the default, because a warm-up is best
    effort and the op that reads the spelling refuses it in words."""
    try:
        return resolve(data_dir, env=env)[0].spelling
    except ValueError:
        return _presets.DEFAULT


#: what one edit's own ``sched`` takes: every product spelling, lowerings included; kerneltools refuses a
#: lowering an edit path cannot label
EDIT_SCHED_MODES = BLOCK_SCHED_MODES


def edit_level(data_dir: Optional[str], value) -> Dict[str, object]:
    """The keywords one SASS edit (sass_textedit, kbox_reschedule) hands kerneltools: ``sched`` (the edit's
    own preset, as typed) or else ``sched_default`` (the serve setting, as ``(spelling, "serve setting")``).

    kerneltools resolves the rest itself: its ``KG_SCHED_DEFAULT``, the default, and a text edit's switch to
    exact when every changed row is pinned. That switch is why the serve setting goes as a global level and
    never as ``sched``: an edit that names its preset turns the switch off, and a global setting must not.
    Raises ``SchedSpellingError`` naming the level."""
    if value is not None:
        if not isinstance(value, str):
            raise _presets.SchedSpellingError(f"'sched' must be a string, not {type(value).__name__}")
        sched_spelling(value, allowed=EDIT_SCHED_MODES, where="this edit's sched")
        return {"sched": value}
    setting = stored(data_dir)
    if setting is None:
        return {}
    sched = global_sched(str(setting), where=f"the serve setting {SETTING}")
    return {"sched_default": (sched.spelling, VIA)}


def edit_report(answer) -> Optional[Dict[str, str]]:
    """The reply's ``sched`` for one edit: kerneltools' own report (``preset``, ``source``, ``via``,
    ``label``, ``spelled``, ``note``), or None where it ran no preset (a text check judges the words with
    the scheduler of record's own check, whatever preset is named). Never guessed here: the pinned switch
    and the levels are kerneltools' to resolve."""
    return dict(answer) if isinstance(answer, dict) and answer.get("preset") else None


def trace_level(data_dir: Optional[str]):
    """``(mode, ModeLevel)`` for an inline build this serve makes on its own behalf (a block trace's SASS
    twin): the serve setting when one is stored, else ``(None, None)`` so the driver reads
    ``KG_SCHED_DEFAULT``, then the default. Raises ``SchedSpellingError`` for a bad stored setting."""
    from ..inline_sass.modes import ModeLevel
    setting = stored(data_dir)
    if setting is None:
        return None, None
    sched = global_sched(str(setting), where=f"the serve setting {SETTING}")
    return sched.spelling, ModeLevel("global", VIA, sched.alias)


def report(sched: _presets.Sched, source: str, via: Optional[str] = None) -> Dict[str, str]:
    """What a result says about its schedule (``Sched.report``)."""
    return sched.report(source, via)


def check_env(env: Optional[Dict[str, str]] = None) -> None:
    """Refuse a serve started with a ``KG_SCHED_DEFAULT`` this serve cannot run, naming the variable, so
    no op finds it later."""
    value = ((os.environ if env is None else env).get(_presets.ENV) or "").strip()
    if value:
        global_sched(value, where=_presets.ENV)


def payload(data_dir: Optional[str]) -> Dict[str, object]:
    """The settings reply's ``sched_default_effective``: the preset in force for a request that names none,
    where it comes from, and what the setting offers."""
    out: Dict[str, object] = {"offered": list(SCHED_MODES), "default": _presets.DEFAULT}
    try:
        sched, source, via = resolve(data_dir)
        out.update(report(sched, source, via))
    except _presets.SchedSpellingError as e:
        out["error"] = str(e)
    env = (os.environ.get(_presets.ENV) or "").strip()
    if env:
        # in today's spelling, so the page can name it whether or not a setting hides it
        try:
            out["env"] = _presets.parse(env).spelling
        except _presets.SchedSpellingError:
            out["env"] = env
    return out


def stored_canonical(data_dir: Optional[str]) -> Optional[str]:
    """The stored setting in today's spelling (an old name stored by hand reads as its new one), as the
    settings reply shows it; a value that does not parse is shown as written."""
    value = stored(data_dir)
    if value is None:
        return None
    try:
        return _presets.parse(str(value)).spelling
    except _presets.SchedSpellingError:
        return value
