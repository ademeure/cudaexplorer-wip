#!/usr/bin/env python3
"""CUDA Explorer's request helper, run in the paired folder. kscope-guide.md, section 2.2, says what it does.

    python3 kgo.py                    show the state, short, and note its base for the next request
    python3 kgo.py '{"want": [...]}'  send one request with a new id and the noted base, wait, and show the answer
    python3 kgo.py --wait ID          keep waiting for a request sent earlier
    Add --full to show every field.

It exits with 0 when the request ended done, 1 when it sent nothing (it says why), 2 for a bad argument, 3 when its
100 s wait ran out first, and 4 when the request ended another way. CUDA Explorer writes this file into the folder at
every pick, beside kscope-guide.md, so it always matches the page that answers the folder.
"""
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime

try:
    import fcntl
except ImportError:          # Windows has no flock, so two helpers started at the same moment can still race there
    fcntl = None

FINAL = {"done", "refused", "cancelled", "stopped", "superseded"}
WAIT_S = 100.0
# the page writes the state at least every 15 s while it holds the folder, and a browser runs a hidden tab's timers
# about once a minute, so only a longer silence means the page went quiet
QUIET_S = 90.0
SHORT = ("base", "edited_by", "human_diff", "human_focus", "human_selection", "go_error", "go_error_id",
         "base_warning", "not_on_disk", "ready", "say")
USAGE = """usage: python3 kgo.py [--full] ['{"want": [...]}' | --wait ID]"""


def stop(code, why):
    print(why, file=sys.stderr)
    sys.exit(code)


def obj(x):
    return x if isinstance(x, dict) else {}


def state_of(r):
    s = obj(r).get("state")
    return s if isinstance(s, str) else None


def state(lost=None, deadline=None):
    """The state, read again for up to 10 s, or until `deadline`. After a send, one that will not read leaves the
    request's outcome unknown (`lost` says so, exit 3); before it, nothing was sent (exit 1)."""
    end = deadline or time.monotonic() + 10
    while True:
        try:
            with open("kscope-state.json", encoding="utf-8") as f:
                return obj(json.load(f))
        except (OSError, ValueError):
            if time.monotonic() >= end:
                stop(3, lost) if lost else stop(
                    1, "kscope-state.json is missing or unreadable: is CUDA Explorer still paired with this folder?")
            time.sleep(0.1)


def show(s, rid=None, full=False):
    if isinstance(s.get("base"), str):
        with open(".kgo-base", "w", encoding="utf-8") as f:   # the base the next request sends: of the state shown last
            f.write(s["base"])
    out = dict(s) if full else {k: v for k, v in s.items() if k in SHORT and v not in (None, [], {})}
    if rid:
        out["request"] = {rid: obj(s.get("requests")).get(rid)}
    if not full:
        out["latest"] = {k: v for k, v in obj(s.get("latest")).items() if v}
        for v in out["latest"].values():
            if isinstance(v, dict) and isinstance(v.get("launch"), dict):
                v["launch"].pop("work", None)   # the inputs' fills, which get ["plan"] shows whole
    print(json.dumps(out, indent=1))


def unfinished(s):
    """The last request this helper sent, while the page has not read it or not finished it -> (id, why), or None."""
    try:
        with open(".kgo-last", encoding="utf-8") as f:
            last = f.read().strip()
    except OSError:
        return None
    r = obj(s.get("requests")).get(last)
    if r is None:
        try:
            with open("go", encoding="utf-8") as f:
                unread = obj(json.load(f)).get("id") == last
        except (OSError, ValueError):
            unread = False
        return (last, "the page has not read it yet") if unread else None
    st = state_of(r)
    return None if st in FINAL else (last, f"it is still {st or 'in a state the helper cannot read'}")


def send(req):
    with open("go.tmp", "w", encoding="utf-8") as f:
        json.dump(req, f)
    os.replace("go.tmp", "go")
    with open(".kgo-last", "w", encoding="utf-8") as f:
        f.write(req["id"])


def seconds_since(stamp):
    """Seconds from an ISO time the page wrote (UTC, with Z) to now, or None for one it did not write."""
    try:
        return time.time() - datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def running(r):
    """What a request runs now, from its `now` ({kind, since}): "build for 95 s", or None."""
    now = obj(obj(r).get("now"))
    kind, for_s = now.get("kind"), seconds_since(now.get("since"))
    if not isinstance(kind, str):
        return None
    return kind if for_s is None else f"{kind} for {max(0, for_s):.0f} s"


def unchanged(req, r):
    """A note when a request this helper sent with the base it noted at its last show built that very version, or
    None. An agent edits after a look, so such a build says an edit it made since is not in it: an editor that
    refused the write, or a file saved elsewhere. A plain rebuild can give the same result.
    Skip the note for requests with an explicit base, settings, plan or file list. These may build
    the same sources on purpose. The version identifies only the source text."""
    if not isinstance(req, dict) or any(k in req for k in ("set", "plan", "add")):
        return None
    base = req.get("base")
    built = obj(obj(obj(r).get("results")).get("build")).get("version")
    if not isinstance(base, str) or not isinstance(built, str) or base.split(":", 1)[0] != built:
        return None
    return (f"note: this request built {built}, the same code as the state you last looked at, so any edit you made "
            "since is not in it. If you meant to change the code, check that your edit was saved in this folder, then "
            "send again")


def page_now(s, r=None):
    """What the page is doing while request `r` stays unanswered, from when it last wrote the state."""
    age = seconds_since(s.get("alive_at"))
    if age is None:
        return "the state does not say when the page last wrote it"
    if age > QUIET_S:
        return (f"the page last wrote the state {age:.0f} s ago, so it is hidden, stuck or closed: ask the person to "
                "show it, and a reload reads this folder back by itself or once they press Re-allow")
    doing = running(r)
    if doing:
        return (f"the page is open (it wrote the state {age:.0f} s ago) and running the request's {doing}: an "
                "inline SASS build on a busy server, a Warp timeline or an NCU profile can take minutes")
    return (f"the page is open (it wrote the state {age:.0f} s ago) and still working: a Warp timeline, an NCU "
            "profile or a cold first build can take minutes")


def main(argv, wait_s=WAIT_S):
    full = "--full" in argv
    args = [a for a in argv if a != "--full"]
    if not args:
        show(state(), full=full)
        return 0
    if args[0] == "--wait":
        if len(args) != 2:
            stop(2, USAGE)
        rid = args[1]
    else:
        if len(args) != 1:
            stop(2, USAGE)
        try:
            req = json.loads(args[0])
        except ValueError as e:
            stop(2, f"the request is not JSON ({e}). {USAGE}")
        if not isinstance(req, dict):
            stop(2, """the request must be a JSON object, like '{"want": ["time"]}'""")
        rid = req.setdefault("id", "a" + uuid.uuid4().hex[:10])
        # ASCII, so the page's 64-unit cut and .kgo-last keep the id this helper waits for
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", rid):
            stop(2, "the id must be 1 to 64 of A-Z, a-z, 0-9 and . _ : -, or left out so that the helper picks one")
        with open(".kgo.lock", "a", encoding="utf-8") as lock:
            if fcntl:
                fcntl.flock(lock, fcntl.LOCK_EX)   # one helper at a time from the check to the send, until the close
            s = state()
            if rid in obj(s.get("requests")):
                stop(1, f"not sent: a request used the id {rid} already, and an id runs once, so send it with a new id "
                        "or with none, and the helper picks one")
            busy = None if set(req) <= {"cancel", "id"} else unfinished(s)
            if busy:
                stop(1, f"not sent: {busy[0]} went first and {busy[1]}, and a request written over before the page "
                        f"reads it never runs. Wait with python3 kgo.py --wait {busy[0]}, or cancel it with "
                        f"python3 kgo.py '{{\"cancel\": [\"{busy[0]}\"]}}', then send this one")
            noted = "base" not in req           # the helper's own base, of its last show (unchanged() reads it)
            if noted:
                try:
                    with open(".kgo-base", encoding="utf-8") as f:
                        req["base"] = f.read().strip()
                except OSError:
                    stop(1, "no base noted yet: run python3 kgo.py, read what it shows, then make your change")
            send(req)
    lost = (f"{rid} was sent, but kscope-state.json is missing or unreadable, so its outcome is unknown. Run "
            f"python3 kgo.py --wait {rid} once CUDA Explorer holds the folder again")
    said, s, r, deadline = None, {}, None, time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(0.5)
        s = state(lost, deadline)
        r = obj(s.get("requests")).get(rid)
        st, pending = state_of(r), obj(r).get("pending")
        if st in FINAL:
            show(s, rid, full)
            note = unchanged(req if args[0] != "--wait" and noted else None, r)
            if note:
                print(f"{rid}: {note}", file=sys.stderr)
            return 0 if st == "done" else 4
        if r is None and s.get("go_error") and s.get("go_error_id") == rid:   # an error of this go, not an earlier one
            stop(4, f"{rid} was not taken as a request: {s['go_error']}")
        kind = obj(obj(r).get("now")).get("kind")
        now = st and (st, tuple(pending) if isinstance(pending, list) else (), kind if isinstance(kind, str) else None)
        if now and now != said:
            print(f"{rid}: {now[0]}" + (f", now {now[2]}" if now[2] else "") + f", pending {list(now[1])}",
                  file=sys.stderr)
            said = now
    print(f"{rid}: still {state_of(r) or 'unread'} after {wait_s:.0f} s, because {page_now(s, r)}. "
          f"Run python3 kgo.py --wait {rid} to wait more", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
