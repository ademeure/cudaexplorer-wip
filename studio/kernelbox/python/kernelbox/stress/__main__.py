"""``python -m kernelbox.stress {validate,controls,ultrasafe}``."""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m kernelbox.stress {validate,controls,ultrasafe} ...", file=sys.stderr)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    verb, rest = argv[0], argv[1:]
    if verb == "validate":
        from . import cli
        return cli.main_validate(rest)
    if verb == "controls":
        from .controls import runner
        return runner.main(rest)
    if verb == "ultrasafe":
        from . import ultrasafe
        return ultrasafe.main(rest)
    print("unknown verb %r (validate, controls, ultrasafe)" % verb, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
