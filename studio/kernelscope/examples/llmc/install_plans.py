#!/usr/bin/env python3
"""Install the llm.c launch plans (plans/, written by gen_plans.py) on a
running serve.

  python install_plans.py --base http://127.0.0.1:8410   # what demo.sh runs
  python install_plans.py --base URL --dry-run           # report, write nothing
  python install_plans.py --base URL --project llmc-train
  python install_plans.py --base URL --no-build          # build nothing

Each plan goes in through the serve's own plan op (POST /api/plan, format "toml"), which
evaluates it; one that fails is reported broken. An existing plan file is a user's edit and is
never overwritten (kept, or unchanged when identical), except an unedited earlier generator
output, recognised by its fingerprint line (updated).

Plans are evaluated against the built signature, so a target never built is built first (a few
minutes for all 23). A stale target is rebuilt only when that loses nothing (a build empties
the SASS patch stack): with patches it is skipped unless --rebuild-stale. A target whose source
defines none of its plans' kernels is not built; --no-build builds nothing. build_projects.py
--post must have put the projects there.

An op stopped by the serve's hard timeout (60 s save, 300 s build) is asked once more, a save
only when the serve still holds what it held or this very plan. Rerun for remaining errors.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "plans", "manifest.json")


def _call(req, timeout):
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except ValueError:
            return {"ok": False, "stage": "http", "error": f"HTTP {e.code}"}
    except (urllib.error.URLError, OSError) as e:
        return {"ok": False, "stage": "client", "error": str(e)}


def post(base, op, body, timeout=600):
    return _call(urllib.request.Request(
        f"{base}/api/{op}", data=json.dumps(body).encode(),
        headers={"content-type": "application/json"}), timeout)


def get(base, path, timeout=60):
    return _call(urllib.request.Request(f"{base}/api/{path}"), timeout)


def _first_line(x):
    return (str(x or "").strip().splitlines() or [""])[0][:200]


def _refusal(res):
    """A refusal's reason in one line (a compile refusal: its first stderr error line, the work
    directory stripped)."""
    if res.get("error"):
        return _first_line(res["error"])
    for line in str(res.get("stderr") or "").splitlines():
        if "error" in line.lower():
            return re.sub(r"^\S*/([^/\s:]+:\d+)", r"\1", line.strip())[:200]
    return _first_line(res.get("stderr")) or "no reason given"


def _timed_out(res):
    """The serve's own hard timeout stopped the op (the request itself was fine)."""
    return not res.get("ok") and res.get("stage") == "timeout"


def _again_if_timed_out(call):
    """``call()``, again once if timed out; only for repeatable ops (reads, memoised builds)."""
    res = call()
    return call() if _timed_out(res) else res


def _served(res):
    return (res.get("format"), res.get("source")) if res.get("exists") else None


def say_line(line):
    """One flushed report line (builds take minutes; logs must show progress)."""
    print(line, flush=True)


def _names(entry):
    return [n or f"p{i}" for i, n in enumerate(entry.get("param_names") or [])]


#: every generated plan carries this line with the sha256 (16 hex) of its other text: a match
#: means an unedited earlier output the installer may replace
FINGERPRINT = "# plan fingerprint: "


def fingerprint(text):
    """sha256 (16 hex digits) of a plan's text without its fingerprint line."""
    body = "".join(line for line in text.splitlines(keepends=True)
                   if not line.startswith(FINGERPRINT))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def unedited(text):
    lines = [line for line in text.splitlines() if line.startswith(FINGERPRINT)]
    return (len(lines) == 1
            and lines[0][len(FINGERPRINT):].split(" ")[0] == fingerprint(text))


def _patch_count(base, target, get):
    """SASS patches a rebuild would drop -> (n, None), or (None, why) (then no rebuild)."""
    name = target.get("artifact_name")
    if not name:
        return None, "the serve names no artifact for it"
    st = get(base, "patches?name=" + urllib.parse.quote(name))
    if not st.get("ok"):
        return None, f"its SASS patch stack could not be read ({_refusal(st)})"
    return len(st.get("patches") or {}) or len(st.get("stack") or []), None


def _scanned_kernels(target):
    """Kernel names the serve's pre-build scan finds in the target's source, or None without a
    scan (an empty scan means no kernel at all)."""
    if target.get("entries") is None:
        return None
    names = {(e.get("qualified_name") or e.get("name") or "").rsplit("::", 1)[-1]
             for e in target["entries"]}
    names.discard("")
    return names


def _build_plan(base, target, *, build, rebuild_stale, dry_run, get):
    """Build this not-current target -> (True, None), or (False, why it stays)."""
    status = target.get("status")
    if status == "stale" and not rebuild_stale:
        n, why = _patch_count(base, target, get)
        if why is not None or n:
            return False, (
                "target stale: built from an older revision of the project, "
                + (f"and {why}" if why else
                   f"and a build would drop its {n} SASS patch(es)")
                + ". Rebuild it (or pass --rebuild-stale) and run this again")
    if dry_run:
        return False, (f"target {status}: a real run builds it first "
                       "(--dry-run builds nothing)")
    if not build:
        return False, f"target {status}: this run builds nothing (--no-build)"
    return True, None


def install(base, rows, *, build=True, rebuild_stale=False, dry_run=False,
            post=post, get=get, out=say_line):
    """Install manifest ``rows`` on the serve -> {verdict: count}: installed, unchanged,
    updated (unedited earlier output), evaluated (same text never evaluated, saved again), kept
    (a user's plan), would (--dry-run), skipped (not built here, failed build, or a kernel or
    signature the plan was not written for), broken (does not evaluate) or error."""
    counts = {}

    def say(verdict, row, why=""):
        counts[verdict] = counts.get(verdict, 0) + 1
        t = f"<{', '.join(row['template_args'])}>" if row["template_args"] else ""
        out(f"{verdict:10s} {row['project']}/{row['target']} "
            f"{row['kernel']}{t}" + (f": {why}" if why else ""))

    by_project = {}
    for r in rows:
        by_project.setdefault(r["project"], []).append(r)
    for pid, prow in sorted(by_project.items()):
        ent = _again_if_timed_out(lambda: post(base, "project_entries", {"id": pid}))
        if not ent.get("ok"):
            for r in prow:
                say("error", r, f"project_entries: {_refusal(ent)}"
                               " (install the projects first: build_projects.py --post)")
            continue
        targets = ent.get("targets") or {}
        for tid in sorted({r["target"] for r in prow}):
            trows = [r for r in prow if r["target"] == tid]
            t = targets.get(tid)
            if t is None:
                for r in trows:
                    say("skipped", r, f"the serve's {pid} has no target {tid}")
                continue
            status = t.get("status")
            entries = t.get("entries") if status == "built" else None
            if entries is None:
                # a source defining none of these kernels: leave the target as it is
                scanned = _scanned_kernels(t)
                if scanned is not None and not scanned & {r["kernel"] for r in trows}:
                    for r in trows:
                        say("skipped", r, f"target {status}, and its source defines "
                                          "none of these kernels (was it edited?); "
                                          "not built")
                    continue
                go, why = _build_plan(base, t, build=build,
                                      rebuild_stale=rebuild_stale,
                                      dry_run=dry_run, get=get)
                if not go:
                    for r in trows:
                        say("skipped", r, why)
                    continue
                out(f"building   {pid}/{tid} ({status}) ...")
                b = post(base, "project_build", {"id": pid, "target": tid},
                         timeout=1800)
                again = None
                if _timed_out(b):
                    # once more, never over a patch that appeared meanwhile
                    n, pwhy = _patch_count(base, t, get)
                    if not n and not (pwhy and status == "stale"):
                        b = post(base, "project_build",
                                 {"id": pid, "target": tid}, timeout=1800)
                    else:
                        again = ("its build ran past the serve's hard timeout, "
                                 "and " + (f"{n} SASS patch(es) appeared since"
                                           if n else pwhy)
                                 + "; not building over that. Run this again")
                if again:
                    why = again
                elif _timed_out(b):
                    why = ("its build ran past the serve's hard timeout twice (a "
                           f"loaded host?): {_refusal(b)}. Run this again later")
                elif not b.get("ok"):
                    why = (f"the target does not build here ({b.get('stage')}: "
                           f"{_refusal(b)})")
                if not b.get("ok"):
                    for r in trows:
                        say("skipped", r, why)
                    continue
                entries = b.get("entries") or []
            by_symbol = {e.get("symbol"): e for e in entries}
            for r in trows:
                e = by_symbol.get(r["symbol"])
                if e is None:
                    say("skipped", r, "this build of the target has no such "
                                      "kernel (was the source edited?)")
                    continue
                if _names(e) != r["params"]:
                    say("skipped", r, f"the kernel's parameters are {_names(e)}, "
                                      f"the plan's {r['params']}")
                    continue
                with open(os.path.join(HERE, r["plan"]), encoding="utf-8") as f:
                    text = f.read()
                subject = {"project": pid, "target": tid, "function": r["symbol"]}
                cur = _again_if_timed_out(lambda: post(base, "plan", subject))
                if not cur.get("ok"):
                    say("error", r, f"plan read: {_refusal(cur)}")
                    continue
                done = "installed"
                if cur.get("exists"):
                    toml = cur.get("format") == "toml"
                    if toml and cur.get("source") == text:
                        if cur.get("resolved") and not cur.get("resolved_stale"):
                            say("unchanged", r)
                            continue
                        # this text saved but not evaluated (a timed-out save): saving again
                        # evaluates it and overwrites nobody's edit
                        done = "evaluated"
                    elif not (toml and unedited(cur.get("source") or "")):
                        say("kept", r, f"the serve has a {cur.get('format')} "
                                       "plan already, edited or not ours; "
                                       "left as it is")
                        continue
                    else:
                        done = "updated"
                if dry_run:
                    say("would", r, {"updated": "update",
                                     "evaluated": "evaluate"}.get(done, "install"))
                    continue
                body = {**subject, "source": text, "format": "toml"}
                res = post(base, "plan", body)
                if _timed_out(res):
                    # the save may have landed: retry only if the serve still holds what was
                    # read or this text, anything else is an edit landed in between
                    now = _again_if_timed_out(lambda: post(base, "plan", subject))
                    if now.get("ok") and _served(now) in (_served(cur), ("toml", text)):
                        res = post(base, "plan", body)
                if not res.get("ok"):
                    say("error", r, f"plan save: {_refusal(res)}")
                elif res.get("broken"):
                    ev = res.get("eval") or {}
                    say("broken", r, f"{ev.get('stage')}: {_first_line(ev.get('error'))}")
                else:
                    say(done, r)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the serve, e.g. http://127.0.0.1:8410")
    ap.add_argument("--project", action="append",
                    help="only this project (llmc-train, llmc-dev-cuda); repeatable")
    ap.add_argument("--no-build", action="store_true",
                    help="build nothing: skip every target that is not built")
    ap.add_argument("--rebuild-stale", action="store_true",
                    help="rebuild a stale target even when that drops its "
                         "SASS patches")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would happen; write nothing, build nothing")
    a = ap.parse_args(argv)
    with open(MANIFEST, encoding="utf-8") as f:
        rows = json.load(f)["plans"]
    if a.project:
        rows = [r for r in rows if r["project"] in a.project]
    counts = install(a.base.rstrip("/"), rows, build=not a.no_build,
                     rebuild_stale=a.rebuild_stale, dry_run=a.dry_run)
    say_line("plans: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    return 1 if counts.get("broken") or counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
