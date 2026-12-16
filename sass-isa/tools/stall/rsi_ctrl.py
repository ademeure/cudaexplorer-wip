"""rsi_core.ctrl, the control-word layout, also where rsi_core is not installed.

Found via RSI_CORE_DIR, else the installed package, else core/ above this
file. HI_STALL is the stall field's shift within the high word.

    from rsi_ctrl import ctrl, HI_STALL
    ctrl.get(hi_word, "stall", hi=True)
"""
import os
import sys


def _core():
    d = os.path.dirname(os.path.abspath(__file__))
    while os.path.dirname(d) != d:
        d = os.path.dirname(d)
        if os.path.isfile(os.path.join(d, "core", "rsi_core", "ctrl.py")):
            return os.path.join(d, "core")
    raise ImportError("rsi_core is not installed and no core/rsi_core sits above %s: "
                      "set RSI_CORE_DIR to the directory that holds rsi_core/" % __file__)


_override = os.environ.get("RSI_CORE_DIR")
if _override:
    if not os.path.isfile(os.path.join(_override, "rsi_core", "ctrl.py")):
        raise ImportError("RSI_CORE_DIR=%s holds no rsi_core/ctrl.py" % _override)
    sys.path.insert(0, _override)
    from rsi_core import ctrl
else:
    try:
        from rsi_core import ctrl
    except ImportError:
        sys.path.insert(0, _core())
        from rsi_core import ctrl  # noqa: E402

HI_STALL = ctrl.CTRL_FIELDS["stall"][0] - ctrl.HI_SHIFT
