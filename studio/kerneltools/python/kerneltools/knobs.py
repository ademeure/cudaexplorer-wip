"""Bounded numeric parsing for KBOX_* knobs, stdlib only. Each bound has its own policy: a
nonsense KBOX_KERNEL_TIMEOUT_S falls back to the default, an oversized one clamps."""
import os


def _read(name, default, cast):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        return default
    return default if value != value else value      # "nan" is not a number


def _bounded(value, default, low, high, low_mode, high_mode, low_exclusive):
    if low is not None and (value < low or (low_exclusive and value == low)):
        return default if low_mode == "default" else low
    if high is not None and value > high:
        return default if high_mode == "default" else high
    return value


def env_int(name, default, *, low=None, high=None,
            low_mode="default", high_mode="default", low_exclusive=False):
    """Read an int env knob; out-of-range handling per bound: 'default' or 'clamp'."""
    return _bounded(_read(name, default, int), default,
                    low, high, low_mode, high_mode, low_exclusive)


def env_float(name, default, *, low=None, high=None,
              low_mode="default", high_mode="default", low_exclusive=False):
    """Read a float env knob; out-of-range handling per bound: 'default' or 'clamp'."""
    return _bounded(_read(name, default, float), default,
                    low, high, low_mode, high_mode, low_exclusive)


def env_bool(name, default=False):
    """A truthy env var: "1", "true", "yes" or "on"."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
