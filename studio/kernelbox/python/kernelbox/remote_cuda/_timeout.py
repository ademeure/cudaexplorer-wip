"""``timeout(1)`` for macOS, which has none. KernelScope's snapshot disassembly and cuda-edit's
``line-map`` probe exec ``timeout N nvdisasm ...``; ``install`` puts this at
``<home>/bin/timeout``. GNU semantics for what they use: ``timeout [-s SIG] [-k DUR]
[--preserve-status] [--foreground] DURATION CMD [ARG...]``, durations in s/m/h/d; exit 124 on
timeout, 125 usage, 126 cannot run, 127 not found, else the command's status."""
from __future__ import annotations

import signal
import subprocess
import sys

_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _duration(text: str) -> float:
    unit = text[-1] if text and text[-1] in "smhd" else ""
    return float(text[:len(text) - len(unit)]) * _UNITS[unit]


def _signal(text: str) -> int:
    if text.isdigit():
        return int(text)
    name = text.upper()
    return int(getattr(signal, name if name.startswith("SIG") else "SIG" + name))


def main(argv) -> int:
    sig, kill_after, preserve = signal.SIGTERM, None, False
    args = list(argv)
    try:
        while args and args[0].startswith("-") and args[0] != "-":
            a = args.pop(0)
            if a == "--":
                break
            if a in ("-s", "--signal"):
                sig = _signal(args.pop(0))
            elif a.startswith("--signal="):
                sig = _signal(a.split("=", 1)[1])
            elif a in ("-k", "--kill-after"):
                kill_after = _duration(args.pop(0))
            elif a.startswith("--kill-after="):
                kill_after = _duration(a.split("=", 1)[1])
            elif a == "--preserve-status":
                preserve = True
            elif a in ("--foreground", "-v", "--verbose"):
                pass
            else:
                raise ValueError(a)
        limit = _duration(args.pop(0))
        if not args:
            raise ValueError("no command")
    except (ValueError, IndexError, AttributeError, KeyError) as exc:
        print(f"timeout: bad arguments ({exc})", file=sys.stderr)
        return 125
    try:
        proc = subprocess.Popen(args)
    except FileNotFoundError:
        print(f"timeout: failed to run command '{args[0]}': not found", file=sys.stderr)
        return 127
    except OSError as exc:
        print(f"timeout: failed to run command '{args[0]}': {exc}", file=sys.stderr)
        return 126
    passed = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    old = {s: signal.signal(s, lambda n, _f: proc.send_signal(n)) for s in passed}
    try:
        return _wait(proc, limit, sig, kill_after, preserve)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def _wait(proc, limit, sig, kill_after, preserve) -> int:
    try:
        rc = proc.wait(timeout=limit if limit > 0 else None)
    except subprocess.TimeoutExpired:
        proc.send_signal(sig)
        try:
            rc = proc.wait(timeout=kill_after)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return 128 + signal.SIGKILL
        if preserve:
            return rc if rc >= 0 else 128 - rc
        # GNU: KILL cannot be caught, so 128+9, not 124.
        return 128 + signal.SIGKILL if sig == signal.SIGKILL else 124
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
