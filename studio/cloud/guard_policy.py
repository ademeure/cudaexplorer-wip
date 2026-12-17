"""Decide whether the deployment needs a guard schedule.
The guard is required only for warm windows beyond Modal's own scale-down limit."""
from __future__ import annotations

CHOICES = ("auto", "on", "off")
ENV = "KG_STUDIO_GUARD"
SCHEDULED_ENV = "KG_STUDIO_GUARD_SCHEDULED"
WARM_HOLD_MIN = 60
PERIOD_MIN = 30


def needs(settings) -> list:
    """Why these settings need the guard's schedule; empty when they do not."""
    s = settings if isinstance(settings, dict) else {}
    try:
        warm = int(s.get("warm_minutes") or 0)
    except (TypeError, ValueError, OverflowError):
        warm = 0
    if warm > WARM_HOLD_MIN:
        return [f"warm_minutes {warm} is above {WARM_HOLD_MIN}: the web container holds a "
                "minimum container up, and the guard takes that hold away if it outlives "
                "its time"]
    return []


def choice(value) -> str:
    v = (value or "").strip().lower() or "auto"
    if v not in CHOICES:
        raise ValueError(f"{ENV}={value!r}: expected one of {', '.join(CHOICES)}")
    return v


def decide(value, read_settings) -> tuple:
    v = choice(value)
    if v != "auto":
        return v == "on", f"{ENV}={v}"
    try:
        got = read_settings()
    except Exception as exc:                        # noqa: BLE001 - off is the safe side
        return False, (f"{ENV}=auto, the stored settings could not be read "
                       f"({type(exc).__name__}): off; warm_minutes above "
                       f"{WARM_HOLD_MIN} then acts as {WARM_HOLD_MIN}")
    why = needs(got)
    if why:
        return True, f"{ENV}=auto: " + "; ".join(why)
    return False, f"{ENV}=auto: the settings need none"
