"""``python3 -m rsi_core env [--unit U] [--undocumented]``: the registered
environment names (env.tsv). ``python3 -m rsi_core toolkit [--json]``: the toolkit this
process resolves (rsi_core.toolkit.record), exit 1 when it is mixed or ambient."""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m rsi_core")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env", help="list the registered environment names")
    e.add_argument("--unit", help="only the names this unit reads")
    e.add_argument("--undocumented", action="store_true",
                   help="only the names no markdown documents (the doc column is empty)")
    t = sub.add_parser("toolkit", help="the toolkit this process resolves; exit 1 when it is mixed")
    t.add_argument("--json", action="store_true", help="the whole record (rsi_core.toolkit.record)")
    a = ap.parse_args(argv)
    if a.cmd == "toolkit":
        import json
        from . import toolkit
        rec = toolkit.record()
        if a.json:
            print(json.dumps(rec, indent=1, sort_keys=True))
        problems = toolkit.check(rec)
        tools = rec["tools"]
        print(f"toolkit: epoch {toolkit.EPOCH or 'none (pinned split)'}, root {toolkit.ROOT}, "
              + ", ".join(f"{n} {v['build'] or '?'} {v['path'] or 'missing'}"
                          for n, v in tools.items() if n in ("nvcc", "ptxas", "cuobjdump", "nvdisasm")))
        for problem in problems:
            print(f"toolkit: MIXED: {problem}")
        return 1 if problems else 0
    if a.cmd == "env":
        from . import env
        rows = [v for v in env.registry().values()
                if (not a.unit or a.unit in v.unit.split(","))
                and (not a.undocumented or not v.doc)]
        w = max((len(v.name) for v in rows), default=4)
        for v in rows:
            print(f"{v.name:<{w}}  {v.unit:<18} {v.doc}"
                  + (f" (default: {v.default})" if v.default else ""))
        if a.undocumented:
            print(f"{len(rows)} undocumented of {len(env.registry())} registered names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
