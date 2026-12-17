#!/usr/bin/env python3
"""Install the DeepSeek-ish reference kernels into a running KernelScope serve.

  python examples/deepseek/install.py --base http://127.0.0.1:8412
  python examples/deepseek/install.py --base ... --only fp8_gemv,fp4_gemv
  python examples/deepseek/install.py --base ... --no-build     # plans only

For every ``.cu`` it POSTs ``/api/recompile`` (artifact ``<stem>_live``), then for every
``extern "C" __global__`` entry ``/api/plan`` with the ``.plan.py`` template's first line naming
it, one line per plan; any failure makes the exit status non-zero. Entries come from the ``.cu``
text, so adding a kernel entry and its ``SHAPES`` row needs no edit here.
"""
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

CU_STEMS = ("fp8_gemv", "fp4_gemv", "fp4_moe_swiglu", "fp8_multi_gemv")

# `extern "C" __global__ void [__launch_bounds__(..)] NAME ( PARAMS )`
_ENTRY_RE = re.compile(
    r'extern\s+"C"\s+__global__\s+void\s+'
    r'(?:__launch_bounds__\s*\([^)]*\)\s*)?'
    r'([A-Za-z_]\w*)\s*\(([^)]*)\)', re.S)


def entries_of(source: str):
    """The kernel entries of one .cu text -> ``[(name, [param names])]`` (shared with
    tests/test_deepseek_examples.py: one regex, one answer)."""
    out = []
    for name, params in _ENTRY_RE.findall(source):
        names = []
        for part in params.split(","):
            words = re.findall(r"[A-Za-z_]\w*", part)
            if words:
                names.append(words[-1])
        out.append((name, names))
    return out


def plan_source(template: str, entry: str) -> str:
    """The plan template with its FIRST LINE pointed at one entry."""
    lines = template.split("\n")
    if not lines or not lines[0].startswith("FUNCTION = "):
        raise ValueError("a plan template's first line must be FUNCTION = \"..\"")
    lines[0] = 'FUNCTION = "%s"' % entry
    return "\n".join(lines)


def post(base: str, path: str, body: dict, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"ok": False, "error": "HTTP %s from %s" % (e.code, path)}
    except Exception as e:                      # refused, DNS, timeout
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def _why(reply: dict) -> str:
    """One short line saying why a reply is not ok."""
    for key in ("error", "reason", "detail", "message"):
        if reply.get(key):
            return str(reply[key])[:300]
    return json.dumps(reply)[:300]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True,
                    help="the serve, e.g. http://127.0.0.1:8412")
    ap.add_argument("--arch", default=None,
                    help="nvcc arch (default: whatever the serve targets)")
    ap.add_argument("--only", default=None,
                    help="comma list of kernel stems to install")
    ap.add_argument("--no-build", action="store_true",
                    help="skip /api/recompile; only save and evaluate plans")
    ap.add_argument("--build-timeout", type=float, default=900.0)
    ap.add_argument("--plan-timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    stems = list(CU_STEMS)
    if args.only:
        want = [s.strip() for s in args.only.split(",") if s.strip()]
        bad = [s for s in want if s not in CU_STEMS]
        if bad:
            print("unknown kernel(s) %s — known: %s" % (bad, list(CU_STEMS)),
                  file=sys.stderr)
            return 2
        stems = want

    failures = 0
    for stem in stems:
        cu_path = os.path.join(HERE, stem + ".cu")
        plan_path = os.path.join(HERE, stem + ".plan.py")
        source = open(cu_path, encoding="utf-8").read()
        template = open(plan_path, encoding="utf-8").read()
        entries = entries_of(source)
        name = stem + "_live"
        print("== %s (%d entries) -> artifact %s" % (stem, len(entries), name))

        if not args.no_build:
            body = {"source": source, "name": name}
            if args.arch:
                body["arch"] = args.arch
            reply = post(args.base, "/api/recompile", body, args.build_timeout)
            if not reply.get("ok"):
                print("   build FAILED: %s" % _why(reply))
                failures += 1
                continue
            print("   build ok (%s, %s entries in the cubin)"
                  % (reply.get("arch", "?"),
                     len(reply.get("entries") or entries)))

        for entry, params in entries:
            reply = post(args.base, "/api/plan",
                         {"name": name, "function": entry,
                          "source": plan_source(template, entry),
                          "format": "python"},
                         args.plan_timeout)
            ev = reply.get("eval") or {}
            if reply.get("ok") and ev.get("ok"):
                summary = reply.get("summary") or {}
                # `buffers` is a count in some server versions, a list in others
                buffers = summary.get("buffers")
                if not isinstance(buffers, int):
                    buffers = len(buffers or params)
                print("   %-24s plan ok  grid %s block %s  %d buffers, "
                      "expected %s"
                      % (entry, summary.get("grid"), summary.get("block"),
                         buffers, ",".join(summary.get("expected") or []) or "-"))
            else:
                stage = ev.get("stage") or reply.get("stage") or "?"
                print("   %-24s plan BROKEN (%s): %s"
                      % (entry, stage, ev.get("error") or _why(reply)))
                failures += 1

    if failures:
        print("\n%d step(s) failed" % failures, file=sys.stderr)
        return 1
    print("\nall kernels and plans installed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
