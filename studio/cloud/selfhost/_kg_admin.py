"""People, invites, door snapshots, releases, snapshots, load, delete/starting-kernels, and MCP CLI commands for
the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import door_backup
import door_people

import installer
from _kg_common import (
    _kg, UNIT, GiB, SIGNUP_FREE_GIB, GROWTH_FREE_GIB, DELETE_CONFIRM, INVITE_BASE_FILE, INVITE_USES_MAX, LOAD_KINDS,
    LOAD_WAIT_KINDS, LOAD_SEEN, LOAD_SEEN_MAX, ISOLATION_KEY, PERSON_ISOLATION,
)


def person_named(port: int, owner: str, given: str) -> "tuple[str | None, str | None]":
    """``(id, None)`` for the person whose id ``given`` is, else the one person whose label it is (exact
    first, then ignoring case), so the owner can type the name they gave; else ``(None, why)`` in words,
    which names the ids to choose from when two persons share the label. An empty name, or an id that is
    also another person's label, picks nobody: a wrong pick would hand out or remove someone's workspace."""
    import http.client
    if not given.strip():
        return None, "name a person by an id or a label (cudaexplorer people lists them)"
    try:
        # the door asks the serve for each workspace's usage, so a hung serve must not hold this for long
        status, body = _kg().owner_get(port, "/_kg/api/people", owner, timeout=30)
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(getattr(exc, "reason", exc), (_kg().PortNotOurs, ConnectionRefusedError)):
            return None, f"{_kg().no_answer(port, exc)}, so no person was chosen"         # as every command says it
        return None, f"the studio did not list its people ({type(exc).__name__}: {exc}), so no person was chosen"
    res = _kg().reply_json(status, body)
    if status != 200 or not isinstance(res.get("people"), list):
        return None, f"the studio did not list its people: {res.get('error') or f'HTTP {status}'}"
    people = [p for p in res["people"] if isinstance(p, dict) and isinstance(p.get("id"), str)]

    def labelled(same):
        return [p["id"] for p in people if isinstance(p.get("label"), str) and p["label"].strip()
                and same(p["label"])]
    exact, folded = labelled(lambda lab: lab == given), labelled(lambda lab: lab.casefold() == given.casefold())
    if any(p["id"] == given for p in people):
        others = sorted({i for i in exact + folded if i != given})
        if others:
            return None, (f"{given!r} is a person's id and also the label of {', '.join(others)}, so it names "
                          "nobody; give the id of the one you mean (cudaexplorer people lists them)")
        return given, None
    for hits in (exact, folded):
        if len(hits) == 1:
            return hits[0], None
        if hits:
            return None, (f"{len(hits)} persons have the label {given!r}, so name one by its id: "
                          + ", ".join(hits) + " (cudaexplorer people lists them)")
    return None, f"no person has the id or label {given!r} (cudaexplorer people lists them)"


def signups_switch(port: int, paused: bool) -> "dict | None":
    """The door's answer about sign-ups as a whole (frontdoor.py:Door._signups), after pausing them (True) or
    letting them in again (False); None, with the reason printed, when the door gave none."""
    import http.client
    body = json.dumps({"paused": paused}).encode()
    try:
        status, raw = _kg().owner_get(port, "/_kg/api/signups", _kg().read_secrets()["owner"], body, timeout=30)
    except (OSError, http.client.HTTPException) as exc:
        _kg().say_no_answer(port, exc)
        return None
    res = _kg().reply_json(status, raw)
    if status != 200 or not isinstance(res.get("paused"), bool):
        print(f"cudaexplorer: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return None
    return res


def signups_line(res: dict) -> str:
    """One line on whether the door makes accounts now, and the caps it counts against."""
    caps = [f"{res[k]} {what}" for k, what in (("max_people", "in all"), ("max_people_per_day", "in 24 hours"))
            if res.get(k)]
    return ("sign-ups: " + ("PAUSED, so no link makes an account (cudaexplorer invite --resume lets them in again)"
                            if res["paused"] else "open")
            + f"; {res.get('people', '?')} accounts" + (f", at most {' and '.join(caps)}" if caps else ""))


def public_invite(port: int, word: str) -> int:
    """``cudaexplorer invite --public [N|off]``: the door's public invite (frontdoor.py:Door._public_invite), whose
    link every visitor's Welcome shows. ``N`` lets anyone register until N accounts in all are made through it, and
    a new N raises or lowers that and makes a new link; ``off`` withdraws it; nothing prints the counts.
    Every answer is one line of counts (public_line), never the link."""
    import http.client
    if word == "":
        body = None
    elif word == "off":
        body = json.dumps({"limit": None}).encode()
    elif word.isascii() and word.isdigit() and int(word) <= INVITE_USES_MAX:
        body = json.dumps({"limit": int(word)}).encode()
    else:
        print(f"cudaexplorer: --public takes a whole number of accounts from 0 to {INVITE_USES_MAX}, or off, or "
              "nothing to print the counts", file=sys.stderr)
        return 1
    try:
        status, raw = _kg().owner_get(port, "/_kg/api/public-invite", _kg().read_secrets()["owner"], body, timeout=30)
    except (OSError, http.client.HTTPException) as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, raw)
    if status != 200 or res.get("state") not in ("off", "open", "full", "closed"):
        print(f"cudaexplorer: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    print(_kg().public_line(res))
    return 0


def public_line(res: dict) -> str:
    """One line on the door's public invite, counts and times only: its state, the accounts made through it of the
    owner's limit, the places left and how long its link still lasts, whether the door takes no sign-ups now (the
    counts' ``signups``), and the accounts the studio holds in all."""
    made, limit, state = res.get("made", "?"), res.get("limit"), res["state"]
    count = lambda n, one, many: f"{n} {one if n == 1 else many}"      # noqa: E731
    of_limit = f"{made} of {count(limit, 'account', 'accounts')} made"
    if state == "off":
        said = "off" + (f" ({count(made, 'account was', 'accounts were')} made through it, and "
                        f"{'counts' if made == 1 else 'count'} toward the next limit)" if made else "")
    elif state == "open":
        left_s = max(0, int((res.get("expires") or 0) - _kg().time.time()))
        days, hours = left_s // 86400, left_s % 86400 // 3600
        lasts = "under 1 hour" if left_s < 3600 else " ".join(
            ([count(days, "day", "days")] if days else []) + [count(hours, "hour", "hours")])
        # the link is good until its places run out (frontdoor.py Door._keep_public_open), so its end, years off, is
        # not said; one whose end the door could not move has 7 days or less
        ends = "until they are taken or --public off" if days > 7 else f"{lasts} more (--public {limit} renews it)"
        said = f"open, {of_limit}, {count(res.get('left', '?'), 'place', 'places')} left, its link lasts {ends}"
    elif state == "full":
        said = (f"full, {count(made, 'account', 'accounts')} made and the limit is {limit} (a higher --public N "
                "opens it again)")
    else:
        said = f"closed, its link ended with {of_limit} (--public {limit} opens it again)"
    # the door's own brakes hold for the public link too, and a visitor is then told closed or full
    held = {"paused": "; sign-ups are paused, so nobody can register until `cudaexplorer invite --resume`",
            "capped": "; the studio holds all the accounts it takes for now, so nobody can register"
            }.get(res.get("signups"), "") if state != "off" else ""
    return f"public sign-up: {said}{held}; {count(res.get('people', '?'), 'account', 'accounts')} in all"


def invite_list(a) -> int:
    """``cudaexplorer invite --list`` and ``--revoke ID``: the door's invites (frontdoor.py:INVITES), never a code."""
    port = _kg().settings().get("port", installer.DEFAULT_PORT)
    owner = _kg().read_secrets()["owner"]
    import http.client
    try:
        if a.revoke is not None:
            status, body = _kg().owner_get(port, "/_kg/api/invite-revoke", owner, json.dumps({"id": a.revoke}).encode(),
                                     timeout=30)
        else:
            status, body = _kg().owner_get(port, "/_kg/api/invites", owner, timeout=30)
    except (OSError, http.client.HTTPException) as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    if a.revoke is not None:
        if status != 200 or not res.get("ok"):
            print(f"cudaexplorer: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
            return 1
        print(f"invite {res.get('id')}: {res.get('state')}" + (" (it already was)" if res.get("already") else ""))
        return 0
    if status != 200 or not isinstance(res.get("invites"), list):
        print(f"cudaexplorer: the studio did not list its invites: {res.get('error') or f'HTTP {status}'}",
              file=sys.stderr)
        return 1
    when = lambda t: _kg().time.strftime("%Y-%m-%d %H:%MZ", _kg().time.gmtime(t or 0))   # noqa: E731
    for r in res["invites"]:
        who = r.get("person") or "?"
        label = r.get("label")
        if isinstance(r.get("uses"), int):       # a sign-up invite: how many signed up, of how many it is for
            who = f"{len(r.get('joined') or [])} of {r['uses']} signed up"
        if r.get("inviter"):                     # a person's own invite: who invited whom
            names = ", ".join(r.get("joined_labels") or []) or "nobody yet"
            who, label = f"{r.get('inviter_label') or r['inviter'] + ' (forgotten)'} invited {names}", None
        print(f"{r.get('id')}  {r.get('state', '?'):9}  {who}" + (f" ({label})" if label else "")
              + ("" if r.get("person_known", True) else " (forgotten)")
              + f"  sent {when(r.get('minted'))}  until {when(r.get('expires'))}")
    if not res["invites"]:
        print("no invites yet (cudaexplorer invite sends one)")
    if isinstance(res.get("signups"), dict) and isinstance(res["signups"].get("paused"), bool):
        print(_kg().signups_line(res["signups"]))
    return 0


def invite_uses(text: str) -> int:
    """`cudaexplorer invite --uses`'s value: a whole number of people from 1 to INVITE_USES_MAX. A type, not argparse's
    choices, whose refusal would list all ten thousand of them."""
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= INVITE_USES_MAX):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of people from 1 to {INVITE_USES_MAX}")
    return int(text)


def isolation_off_warning(cfg: dict) -> "str | None":
    """The warning an invite prints on a studio with a workspace per person whose person isolation is off, as the
    running supervisor decided it (its record's person_isolation), or as install.json and this environment would
    decide it when none runs; None when isolation holds, or when the studio keeps no person serves."""
    if not _kg().runs_personal(cfg):
        return None
    rec = _kg().supervisor_record()
    state = rec.get("person_isolation") if rec else _kg().person_isolation(
        os.environ.get(PERSON_ISOLATION, "").strip(), cfg.get(ISOLATION_KEY) is True)[1]
    if state != "off":
        return None
    return ("cudaexplorer: WARNING: person isolation is off on this studio, so each person's serve sees the account's "
            "whole filesystem and has no memory or CPU cap of its own. Landlock and the serve's filter still keep a "
            "person's code to their own workspace, but code that escaped them could change the files of everyone "
            "else, and one person can starve the others. `cudaexplorer people --isolation required` turns it on "
            "from the next start (docs/self-hosting.md, \"Person isolation\")")


def cmd_invite(a) -> int:
    """An invite link (frontdoor.py:JOIN): each of --uses people signs up with a username and a password of their
    own, and --label is the owner's note of whom it is for. No invite signs in a person who exists, so a person's
    workspace is theirs alone. The link is the studio's public address, as --base gives it once
    (it is kept for the next invite), then /_kg/join#<code>. --list and --revoke list and withdraw the invites sent
    (invite_list)."""
    if a.list or a.revoke is not None or a.pause or a.resume or a.public is not None:
        if a.base or (a.public is not None and a.uses is not None):
            print("cudaexplorer: --base and --uses go with a new invite of your own, not --list, --revoke, --pause, "
                  "--resume or --public", file=sys.stderr)
            return 1
        if a.public is not None:
            return _kg().public_invite(_kg().settings().get("port", installer.DEFAULT_PORT), a.public)
        if a.pause or a.resume:
            state = _kg().signups_switch(_kg().settings().get("port", installer.DEFAULT_PORT), bool(a.pause))
            if state is not None:
                print(_kg().signups_line(state))
            return 0 if state is not None and state["paused"] == bool(a.pause) else 1
        return _kg().invite_list(a)
    cfg = _kg().settings()
    if not (cfg.get("page_only") or _kg().runs_personal(cfg)):
        # the door keeps no people then, and would answer only "this studio sends no invites"
        print("cudaexplorer: a shared studio sends invites only as a page-only studio, because a guest of its "
              "MCP server would reach an API that runs posted code unjailed. Rerun install.sh with "
              "--retention shared --page-only to invite people to the page, or with --retention personal on "
              "Linux 6.12 or later to give each person a workspace of their own, whose GPU runs need the "
              "kernel's Landlock version 8 (Linux 7.0 has it)", file=sys.stderr)
        return 1
    port = cfg.get("port", installer.DEFAULT_PORT)
    warning = isolation_off_warning(cfg)
    if warning:
        print(warning, file=sys.stderr)
    kept = _kg().config_dir() / INVITE_BASE_FILE
    base = (a.base or "").strip().rstrip("/")
    if base:
        if not re.fullmatch(r"https?://[^\s#?]+", base):
            print("cudaexplorer: --base is the studio's address as a browser opens it, such as "
                  "https://HOST/PREFIX/lineinfo", file=sys.stderr)
            return 1
        kept.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(kept, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(base + "\n")
    elif kept.is_file():
        base = kept.read_text().strip()
    req = {"invite": True, "ttl_s": a.days * 86400}
    if a.label is not None:
        req["label"] = a.label
    if a.uses is not None:
        req["uses"] = a.uses
    try:
        status, body = _kg().owner_get(port, "/_kg/api/login-code", _kg().read_secrets()["owner"], json.dumps(req).encode())
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    code = res.get("code")
    if status != 200 or not isinstance(code, str) or res.get("invite") is not True:
        print(f"cudaexplorer: the studio refused an invite: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    n = res.get("uses")
    print(f"cudaexplorer: an invite for {n} {'person' if n == 1 else 'people'}, within {a.days} days: each signs up "
          "with a username and a password of their own, and there is no way to recover a lost password",
          file=sys.stderr)
    if not base:
        print("cudaexplorer: no public address is known, so this link opens only on this machine; give --base "
              "https://HOST/PREFIX/lineinfo once", file=sys.stderr)
        base = f"http://127.0.0.1:{port}"
    print(f"{base}{res.get('join') or '/_kg/join'}#{res.get('share_code') or code}")
    return 0


def erase_orphans(port: int, yes: bool) -> int:
    """`cudaexplorer people --erase-orphans`: the workspaces whose id the door's registry does not hold, which an older
    door's failed forget left, one id a line; with ``yes``, erase them (frontdoor.py:Door._orphans)."""
    owner = _kg().read_secrets()["owner"]
    try:
        status, body = _kg().owner_get(port, "/_kg/api/orphans", owner)
        res = _kg().reply_json(status, body)
        if status != 200 or not isinstance(res.get("orphans"), list):
            print(f"cudaexplorer: the studio did not list them: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
            return 1
        for pid in res["orphans"]:
            print(pid)
        if not yes or not res["orphans"]:
            print(f"cudaexplorer: {len(res['orphans'])} workspace(s) belong to nobody the registry holds"
                  + ("; --yes erases them" if res["orphans"] else ""), file=sys.stderr)
            return 0
        status, body = _kg().owner_get(port, "/_kg/api/orphans", owner, body=json.dumps(
            {"erase": res["orphans"], "confirm": "erase these workspaces"}).encode())
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    print(f"cudaexplorer: erased {len(res.get('erased') or [])}, pending {len(res.get('pending') or [])} (the door "
          f"finishes them within a minute), skipped {len(res.get('skipped') or [])}", file=sys.stderr)
    return 0 if status == 200 and res.get("ok") else 1


def cmd_door_snapshots(a) -> int:
    """The copies of the door's folder kept on this box (door_backup.py), oldest first, or with --restore
    one of them put back. Only names and counts are printed, never what a file holds."""
    door, root = _kg().home() / "door", _kg().home() / door_backup.SNAPSHOTS
    names = door_backup.listing(root)
    if a.restore is None:
        if not names:
            print(f"no snapshot of the door's folder is kept in {root} (a studio with people makes one at "
                  "each start and then every hour, when the folder changed)")
            return 0
        for name in names:
            print(f"{name}  {len(os.listdir(root / name))} files")
        print(f"{len(names)} kept in {root}; put one back with: cudaexplorer stop && cudaexplorer door-snapshots "
              "--restore NAME --yes && cudaexplorer start")
        return 0
    if a.restore not in names:
        print(f"cudaexplorer: {a.restore} is not a snapshot in {root} (cudaexplorer door-snapshots lists them)", file=sys.stderr)
        return 1
    # a background supervisor, one run in the foreground (`cudaexplorer run`), or the unit
    if _kg().running_pid() or _kg().supervisor_record() or (installer.unit_file().is_file() and _kg().systemd_user() and subprocess.run(
            ["systemctl", "--user", "--quiet", "is-active", UNIT], check=False).returncode == 0):
        print("cudaexplorer: the studio is running, and its door would write over a restore: run `cudaexplorer stop` "
              "first", file=sys.stderr)
        return 1
    if not a.yes:
        print(f"This puts the door's folder back as it was at {a.restore}: the people, their usernames and "
              "passwords, and the invites.\nWhoever signed up after it loses their account (their workspace stays "
              "until it expires). A person forgotten after it is listed again and can sign in with their old "
              "password, to an empty workspace, until you forget them again.\nIf the snapshot's logins file cannot "
              "be read, the folder's is kept instead, and the restore says so.\nWhat ended since then stays ended: "
              "an invite used or withdrawn, a sign-out and a suspension, and a pause of sign-ups set since then "
              "holds. A person you resumed since then is suspended again, and a pause you lifted is back; the restore "
              "names both. Your own username and password stay as they are now, unless the folder's logins file "
              "holds none of yours or cannot be read, which the restore then says.\nThe folder as it is now is kept "
              "as a snapshot first. Pass --yes to do it.")
        return 1
    try:
        before, files, back = door_backup.restore(root, a.restore, door)
    except (OSError, ValueError) as exc:
        # an OSError's text names a path at most, a ValueError is door_backup's own words
        print(f"cudaexplorer: the restore failed ({type(exc).__name__}: {exc}). A restore that cannot write its files "
              "changes nothing, and one that fails while moving them in puts back those it moved. Check before a "
              "start: the folder as it was before is also the newest copy `cudaexplorer door-snapshots` lists, "
              "unless that copy is what failed.", file=sys.stderr)
        return 1
    print(f"the door's folder is as it was at {a.restore} ({len(files)} files), with every invite used or withdrawn, "
          "sign-out, suspension and pause of sign-ups since then still so"
          + (", and your own username and password as they are now" if back["login"] in (None, "kept") else "")
          + (f"; what it held before is kept as {before}" if before
             else "; what it held before was already the newest copy, or it held nothing")
          + ". Start the studio with: cudaexplorer start")
    if back["suspended"]:
        # people resumed or forgotten since the snapshot, or a list that could not be read: a resume released their
        # workspaces, which nothing holds again
        print(f"suspended again, as they were at {a.restore} (the folder's list did not suspend them): "
              f"{' '.join(back['suspended'])}. Their workspaces are not held: `cudaexplorer people --resume PERSON` "
              "lets one back in, and `cudaexplorer people --suspend PERSON` holds their workspace again")
    if back["paused"]:
        print(f"sign-ups are paused again, as they were at {a.restore}: `cudaexplorer invite --resume` lets them in again")
    if back["login"] == "older":
        print(f"the folder's logins file held no login of yours or could not be read, so your username and password are "
              f"those of {a.restore}: the older password signs you in, and owner sessions ended since then may count again. "
              "Set your password again on your account page after the start, which ends them; the change asks for "
              "that older password as your password now")
    elif back["login"] == "none":
        print(f"the folder's logins file could not be read and {a.restore} holds no username and password of yours, "
              "so the studio has none, and owner sessions ended since then may count again: right after the start, "
              "sign in with the link `cudaexplorer open --owner` prints and set them on your account page, which ends them "
              "and asks for a second new link from `cudaexplorer open --owner`, since the first is spent signing in")
    elif back["login"] == "kept":
        print(f"{a.restore}'s logins file could not be read, so the folder's is kept whole: your username and "
              "password are as they are now. The start drops the logins of people the restored list does not hold, "
              "and a person it holds with no login in the folder's file has none: they can set one on their account "
              "page while a sign-in of theirs lasts, and otherwise cannot get back in")
    elif back["login"] == "damaged":
        print(f"{a.restore}'s logins file could not be read, and the folder held none that could, so it is written "
              "as it is and the start refuses it: restore another snapshot (`cudaexplorer door-snapshots` lists them)")
    return 0


def cmd_releases(a) -> int:
    """What the next prune of KG_HOME/releases removes (installer.releases_to_prune) and what it frees, and why
    each other folder there stays; it writes nothing. With --prune those folders go now, under the update's lock,
    as an update's prune removes them before its switch. Run while the studio serves, a removal changes the ctime
    of files its children loaded, so they miss the fast-load cache until they restart (_prune_before_start)."""
    h = _kg().home()
    if a.prune:
        lock = _kg().update_lock()
        if lock is None:
            _kg().say(f"an install, an update or a prune holds {h / 'run/update.lock'}: nothing was removed")
            return 1
        try:
            # the record is read under the lock, because no update can switch `current` while it is held
            _kg().say(installer.prune_releases(h, _kg().supervisor_releases())
                or "no old release was removed: every release is kept")
        finally:
            os.close(lock)
        return 0
    running = _kg().supervisor_releases()
    try:
        go, stay, why = installer.releases_to_prune(h, running)
        freed = installer.freed_bytes(go)
    except OSError as e:
        _kg().say(f"{h / 'releases'} cannot be read: {e}")
        return 1
    for path in go:
        print(f"{path.name}  goes at the next prune")
    for name, reason in stay.items():
        print(f"{name}  stays: {reason}")
    print(f"the next prune removes {len(go)} folder(s), which frees about {freed / 2**30:.2f} GiB"
          + (f" ({why})" if why else "")
          + f"; at most {installer.PRUNE_AT_MOST} go at each update, and a removed release cannot be rolled back to")
    return 0


def cmd_snapshots(a) -> int:
    """The data/work pairs kept under KG_HOME/snapshots with their sizes, or with --remove the one
    older pair the owner names removed (installer.remove_kept_snapshot)."""
    root = _kg().home() / "snapshots"
    if a.remove is None:
        rows = installer.kept_snapshots(_kg().home())
        if not rows:
            print(f"no data/work pair is kept in {root}")
            return 0
        for row in rows:
            print(f"{row['name']}  {row['bytes']} bytes ({row['bytes'] / 1e6:.1f} MB)")
        removable = any(not installer.kept_pair_refusal(_kg().home(), row["name"]) for row in rows)
        print(f"{len(rows)} kept in {root}"
              + (". Nothing removes a pair named <release>.before-<hex> for you, because it may hold the only "
                 "copy of work made under that release; remove one with: cudaexplorer snapshots --remove NAME"
                 if removable else ""))
        return 0
    try:
        size = installer.remove_kept_snapshot(_kg().home(), a.remove)
    except installer.Refused as exc:
        print(f"cudaexplorer: {_kg().refusal_text(exc)}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"cudaexplorer: the removal of {a.remove} stopped ({type(exc).__name__}: {exc}); run the same "
              "command again to remove what is left, if `cudaexplorer snapshots` still lists it", file=sys.stderr)
        return 1
    print(f"removed {a.remove} from {root}; the sizes of its files add up to {size} bytes "
          f"({size / 1e6:.1f} MB)")
    return 0


# What `cudaexplorer people --load` calls trouble, each counted since the owner's last look (LOAD_SEEN), so a
# trouble that ended is not named again: an action refused for room, a kind whose waits passed LOAD_WAIT_S at their
# p95 since the last look (LOAD_WAIT_KINDS), the people's memory past their mark, a child down or started again,
# the people's memory not measured at all, or less free disk under KG_HOME than one release takes

def _when(t) -> str:
    return _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime(t)) if isinstance(t, (int, float)) else "?"


def _seconds(v) -> str:
    return "-" if not isinstance(v, (int, float)) else f"{v:.2g} s" if v < 10 else f"{v:.0f} s"


def _counts(value) -> dict:
    """A by-kind map of counts, each a whole number from 0 to 10**12 (a seen file is read back, so never trusted)."""
    return {k: v for k, v in value.items() if k in LOAD_KINDS and type(v) is int and 0 <= v <= 10 ** 12} \
        if isinstance(value, dict) else {}


def _over(p95, saved_over) -> list:
    """The kinds whose waits pass LOAD_WAIT_S at their p95 in a period's answer. A kind the answer gives no p95 for
    keeps the last look's word on it, as counts do (a partial answer is no change)."""
    p95 = p95 if isinstance(p95, dict) else {}
    was = saved_over if isinstance(saved_over, list) else []
    return [kind for kind in LOAD_WAIT_KINDS if (p95[kind] > _kg().LOAD_WAIT_S if isinstance(p95.get(kind), (int, float))
                                                 else kind in was)]


def _slow(period, saved) -> list:
    """The kinds whose waits passed LOAD_WAIT_S at their p95 since the look that saved ``saved``: over it now, not
    over it then, and with more waits since. A p95 is the whole period's, so one bad hour keeps it high for many
    looks after; it is named when it passes, not on every look while it stays there."""
    was = _kg()._over({}, saved.get("over"))
    return [kind for kind in _kg()._over(period.get("wait_p95_s"), was) if kind not in was
            and _kg()._counts(period.get("waited")).get(kind, 0) > _kg()._counts(saved.get("waited")).get(kind, 0)]


def _late(saved, period) -> list:
    """What a front's period added after the look that saved ``saved``, by the same rules as a current period's:
    refusals, a kind whose waits passed LOAD_WAIT_S at their p95, and a new highest mark past 1."""
    refused = sum(max(0, n - _kg()._counts(saved.get("refused")).get(kind, 0))
                  for kind, n in _kg()._counts(period.get("refused")).items())
    slow = _kg()._slow(period, saved)
    mark, last = period.get("mark_max"), saved.get("mark_max")
    return ([f"{refused} refused for room"] if refused > 0 else []) + \
        ([f"waits that passed {_kg().LOAD_WAIT_S:.0f} s at p95 ({', '.join(slow)})"] if slow else []) + \
        ([f"the people's memory reached {mark:.0%} of their mark"]
         if isinstance(mark, (int, float)) and mark > 1 and not (isinstance(last, (int, float)) and last >= mark) else [])


def serve_answers(cfg: dict) -> bool:
    """Whether the people's serve answers its status on its own port, as the supervisor asks it at each start. The
    door's ``up`` says only that the process is there, which one that hangs still is."""
    port = _kg().ports_for(cfg)["serve"]
    return _kg().port_is_ours(port) and _kg().serve_ready(
        f"http://127.0.0.1:{port}", _kg().signed_owner(_kg().read_secrets()["actor_key"]))


def people_load(port: int, owner: str, cfg: dict) -> int:
    """Print a personal studio's load and one health line: its front's counters (the file the front writes each
    minute, _kg_activity.front_counters, which no door route answers), each child's starts (GET /_kg/api/status) and
    the free disk under KG_HOME. The health line names only what changed since the last look, whose counts it keeps in
    KG_HOME/LOAD_SEEN.
    -> 0 when healthy, 3 when the health line names trouble, 1 when nothing answers on the door's port. The owner
    token goes only to this user's own socket there, never through a proxy (loopback_open)."""
    import http.client
    seen_path = _kg().home() / LOAD_SEEN
    lock = None
    if _kg().home().exists():
        # one look at a time, from before its reads to its write, so an older reading never lands over a newer one
        # (two timers, or a slow door)
        import fcntl
        with contextlib.suppress(OSError):
            installer.private_dir(seen_path.parent)
            lock = os.open(str(seen_path) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        try:
            status, body = _kg().owner_get(port, "/_kg/api/status", owner, timeout=_kg().LOAD_ASK_S)
        except (OSError, http.client.HTTPException) as exc:
            why = getattr(exc, "reason", exc)    # urllib wraps a refused connection in a URLError
            if isinstance(why, ConnectionRefusedError):
                _kg().say_no_answer(port, exc)
                return 1
            # only a timeout is a door that did not answer
            print("health: trouble: " + (_kg().no_answer(port, exc) if isinstance(why, _kg().PortNotOurs) else
                                         f"the door on port {port} did not answer within {_kg().LOAD_ASK_S} s"
                                         if isinstance(why, TimeoutError) else
                                         f"the door on port {port} failed the request ({why})"))
            return 3
        return _kg()._people_load(_kg().reply_json(status, body), status, seen_path, cfg)
    finally:
        if lock is not None:
            os.close(lock)


def _people_load(kids, kids_status, seen_path, cfg) -> int:
    """people_load's reading of the front's counters and the door's answer against the last look, under its lock."""
    try:
        with open(seen_path, "rb") as f:
            seen = json.loads(f.read(LOAD_SEEN_MAX + 1)[:LOAD_SEEN_MAX])
    except (OSError, ValueError, RecursionError):
        seen = {}
    seen = seen if isinstance(seen, dict) else {}
    # what this look cannot read keeps the last look's counts; only the known keys, so the file stays small
    look = {key: seen[key] for key in ("period", "starts", "supervisor", "reloads") if key in seen}
    look["at"] = round(_kg().time.time())
    trouble = []
    personal = _kg().runs_personal(cfg)
    # a studio whose owner went back to one shared workspace may still hold its last front's file
    counters, unread = _kg().front_counters() if personal else (None, None)
    if counters is None:
        print(f"the front's counters: not readable ({unread})"
              if personal else "the front's counters: none, as a shared studio has no front")
        if personal:
            trouble.append("the front's counters are not readable")
        counters = {}
    now = counters.get("current")
    previous = counters.get("previous")
    saved = seen.get("period") if isinstance(seen.get("period"), dict) else {}
    if isinstance(now, dict):
        since = now.get("since")
        # the counts of the last look, if it read this same period (a front restarted since starts afresh)
        before = saved if saved.get("since") == since else {}
        hours = (_kg().time.time() - since) / 3600 if isinstance(since, (int, float)) else None
        print(f"the front's counters since {_kg()._when(since)}" + (f" ({hours:.1f} h, since its last start)"
                                                               if hours is not None else ""))
        print(f"  {'kind':8s} {'let through':>11s} {'waited':>7s} {'refused':>7s} {'wait p50':>9s} {'p95':>7s}")
        lets, waited, refused = _kg()._counts(now.get("lets")), _kg()._counts(now.get("waited")), _kg()._counts(now.get("refused"))
        p50, p95 = now.get("wait_p50_s") or {}, now.get("wait_p95_s") or {}
        for kind in LOAD_KINDS:
            if lets.get(kind) or refused.get(kind):
                print(f"  {kind:8s} {lets.get(kind, 0):>11} {waited.get(kind, 0):>7} {refused.get(kind, 0):>7} "
                      f"{_kg()._seconds(p50.get(kind)):>9s} {_kg()._seconds(p95.get(kind)):>7s}")
        mark_p50, mark_max = now.get("mark_p50"), now.get("mark_max")
        print(f"  waiting pages shown {now.get('shown') or 0}; the people's memory against their mark: "
              + ("p50 -" if mark_p50 is None else f"p50 {mark_p50:.0%}")
              + (", highest -" if mark_max is None else f", highest {mark_max:.0%}"))
        # counts only grow within a period, so a reply that lacks some keeps the last look's
        last_max = before.get("mark_max")
        slow = _kg()._slow(now, before)
        look["period"] = {"since": since, "over": _kg()._over(p95, before.get("over")),
                          "refused": {k: max(n, refused.get(k, 0)) for k, n in _kg()._counts(before.get("refused")).items()}
                          | {k: max(n, _kg()._counts(before.get("refused")).get(k, 0)) for k, n in refused.items()},
                          "waited": {k: max(n, waited.get(k, 0)) for k, n in _kg()._counts(before.get("waited")).items()}
                          | {k: max(n, _kg()._counts(before.get("waited")).get(k, 0)) for k, n in waited.items()},
                          "mark_max": max((m for m in (mark_max, last_max) if isinstance(m, (int, float))),
                                          default=None)}
        new = {kind: n - _kg()._counts(before.get("refused")).get(kind, 0) for kind, n in refused.items()}
        new = {kind: n for kind, n in new.items() if n > 0}
        if new:
            trouble.append(f"{sum(new.values())} refused for room since the last look ("
                           + ", ".join(f"{kind} {n}" for kind, n in new.items()) + ")")
        if slow:
            trouble.append(f"waits that passed {_kg().LOAD_WAIT_S:.0f} s at p95 since the last look ({', '.join(slow)})")
        if isinstance(mark_max, (int, float)) and mark_max > 1 and not (
                isinstance(last_max, (int, float)) and last_max >= mark_max):
            trouble.append(f"the people's memory reached {mark_max:.0%} of their mark")
        if mark_p50 is None and hours is not None and hours * 3600 > _kg().LOAD_UNMEASURED_S:
            trouble.append("the people's memory is not measured (no per-person cgroups), so nothing guards it")
        if not before and isinstance(previous, dict) and saved:
            # the front restarted since the last look: what its last period added after that look, or all of it when
            # the front restarted more than once and that period began after the look (a period before it the front
            # no longer reports)
            began, last_began = previous.get("since"), saved.get("since")
            if began == last_began or (isinstance(began, (int, float)) and isinstance(last_began, (int, float))
                                       and began > last_began):
                trouble += [f"{what} before the front's last start"
                            for what in _kg()._late(saved if began == last_began else {}, previous)]
        # it writes them each minute, so one that did not stopped or cannot write
        if isinstance(now.get("until"), (int, float)) and _kg().time.time() - now["until"] > _kg().FRONT_QUIET_S:
            trouble.append(f"the front last wrote its counters at {_kg()._when(now['until'])}")
    if isinstance(previous, dict):
        print(f"the period before ended {_kg()._when(previous.get('until'))}: "
              f"{sum(_kg()._counts(previous.get('lets')).values())} let through, "
              f"{sum(_kg()._counts(previous.get('refused')).values())} refused for room")
    children = kids.get("children") if kids_status == 200 else None
    if isinstance(children, dict):
        print("children: " + ", ".join(f"{name} {'up' if c.get('up') else 'DOWN'} (started {c.get('starts')})"
                                       for name, c in sorted(children.items()) if isinstance(c, dict)))
        starts_seen = seen.get("starts") if isinstance(seen.get("starts"), dict) else {}
        # a reload makes new children, which count their starts from nothing again: the supervisor says how many
        # reloads it made (an older one does not, and a count that fell is then taken as a reload)
        reloads = kids.get("reloads") if isinstance(kids.get("reloads"), int) else None
        supervisor = kids.get("supervisor") if isinstance(kids.get("supervisor"), str) else None
        same = reloads is not None and (seen.get("supervisor"), seen.get("reloads")) == (supervisor, reloads)
        look["starts"], look["supervisor"], look["reloads"] = {}, supervisor, reloads
        for name, c in sorted(children.items()):
            if not isinstance(c, dict):
                continue
            starts = c.get("starts") if isinstance(c.get("starts"), int) else 1
            look["starts"][name] = starts
            last = starts_seen.get(name) if isinstance(starts_seen.get(name), int) else 1
            last = last if same or (reloads is None and last <= starts) else 1
            again = starts - max(1, last)           # a child's first start is no restart
            if not c.get("up"):
                trouble.append(f"{name} is down")
            elif again > 0:
                trouble.append(f"{name} started again {again} time{'s' if again > 1 else ''} since the last look")
        serve = children.get("serve")
        if personal and isinstance(serve, dict) and serve.get("up") and not _kg().serve_answers(cfg):
            trouble.append("the serve does not answer")
    else:
        trouble.append("the children's state is not readable")
    where = _kg().home() if _kg().home().exists() else _kg().home().parent
    free = shutil.disk_usage(where).free / 1e9
    need = installer.DISK_GB["cpu" if cfg.get("cpu_only") else "gpu"]
    print(f"free disk under {where}: {free:.1f} GB")
    if free < need:
        trouble.append(f"{free:.1f} GB free on disk, under the {need} GB a release takes")
    # the floors under which the studio already refuses work, where it does: people's builds, runs and saves
    # (disk_low) on a studio with a workspace per person, and new accounts on one whose door has people; both are
    # read on this same disk
    import frontdoor
    gib = free * 1e9 / GiB
    for key, default, what, applies in (
            ("growth_free_gib", GROWTH_FREE_GIB, "people's builds, runs and saves are refused", personal),
            ("signup_free_gib", SIGNUP_FREE_GIB, "no new account is made", personal or bool(cfg.get("page_only")))):
        floor = frontdoor.free_gib(cfg.get(key), default)
        if applies and floor and gib < floor:
            trouble.append(f"{gib:.1f} GiB free on disk, under {key} ({floor} GiB): {what}")
    if _kg().home().exists():
        try:
            installer.write_private(seen_path, json.dumps(look) + "\n")
        except OSError as exc:
            print(f"cudaexplorer: this look could not be kept ({exc}), so the next one names its trouble again",
                  file=sys.stderr)
    print("health: ok" if not trouble else "health: trouble: " + "; ".join(trouble))
    return 0 if not trouble else 3


# `cudaexplorer supervisor` waits this long for the door's answer. The door answers its status from memory

def cmd_supervisor(a) -> int:
    """One JSON line for a watcher off the box: the running
    supervisor's own status as the door answers it to the owner (GET /_kg/api/status, which `people --load` reads
    too: each child's ``up`` and ``starts``, the supervisor's id and its ``reloads``), and the free disk under KG_HOME
    (``free_gib``, unrounded, so that a value just under the floor never reads as on it) with the ``signup_free_gib``
    floor where the door applies it, a personal or page-only studio, the rule `people --load` uses, and null
    elsewhere. Unlike `people --load` it keeps nothing between two looks and writes no file. When the door does not
    answer, ``door_error`` says why in place of the three status keys, the disk is still read, and it exits 1."""
    from http.client import HTTPException      # `http` is this file's own request function
    import frontdoor
    cfg = _kg().settings()
    port = cfg.get("port", installer.DEFAULT_PORT)
    out = {}
    try:
        code, body = _kg().owner_get(port, "/_kg/api/status", _kg().read_secrets()["owner"], timeout=_kg().SUPERVISOR_ASK_S)
        reply = _kg().reply_json(code, body)
        if code == 200:
            out.update({key: reply.get(key) for key in ("children", "supervisor", "reloads")})
        else:
            out["door_error"] = f"HTTP {code}: {reply.get('code') or reply.get('error') or ''}"[:200]
    except (OSError, HTTPException) as exc:
        out["door_error"] = _kg().no_answer(port, exc)[:200]
    where = _kg().home() if _kg().home().exists() else _kg().home().parent
    out["free_gib"] = shutil.disk_usage(where).free / GiB
    applies = _kg().runs_personal(cfg) or bool(cfg.get("page_only"))
    out["signup_free_gib"] = frontdoor.free_gib(cfg.get("signup_free_gib"), SIGNUP_FREE_GIB) if applies else None
    print(json.dumps(out, sort_keys=True))
    return 1 if "door_error" in out else 0


def set_install_key(key: str, value) -> "dict | None":
    """install.json with ``key`` set to ``value``, or taken out for None, as a `cudaexplorer people` setting writes it ->
    the content it read, or None when it wrote nothing, said on stderr. It reads and writes under the update's lock,
    which an install holds from its read of install.json to its write, so neither a rerun of the installer nor an
    update writes an older content back over this one, nor this one over theirs."""
    def missing() -> None:
        print(f"cudaexplorer: no install.json in {_kg().config_dir()}: run this as the studio's own user", file=sys.stderr)
    if not _kg().settings():            # asked first, because the lock's folder would be made for another user
        missing()
        return None
    lock = _kg().update_lock()
    if lock is None:
        print(f"cudaexplorer: an install, an update or a prune holds {_kg().home() / 'run/update.lock'}, so install.json "
              "was not changed: run this again once it ends", file=sys.stderr)
        return None
    try:
        cfg = _kg().settings()
        if not cfg:
            missing()
            return None
        new = {k: v for k, v in cfg.items() if k != key}
        if value is not None:
            new[key] = value
        installer.write_private(_kg().config_dir() / "install.json", json.dumps(new, indent=1) + "\n")
        return cfg
    finally:
        os.close(lock)


def cmd_people(a) -> int:
    """The shared studio's people, from its door (frontdoor.py:Door._api): a line each, then their workspace's
    last action and size, and the access log's totals of their use (serve/person_usage.py)."""
    cfg = _kg().settings()
    port = cfg.get("port", installer.DEFAULT_PORT)
    if a.load:
        return _kg().people_load(port, _kg().read_secrets()["owner"], cfg)
    if a.activity:
        return _kg().people_activity()
    if a.memory_max is not None:
        size = a.memory_max.strip().upper()
        m = re.fullmatch(r"([0-9]+)([KMGT]?)I?B?", size)
        nbytes = int(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " ") if m else -1
        # below a gigabyte no person could build a kernel, and below a page the serve turns every cap off
        if not m or 0 < nbytes < 1 << 30:
            print("cudaexplorer: --memory-max is a size of at least 1G, like 24G, or 0 for the default (three "
                  "quarters of the box's memory)", file=sys.stderr)
            return 1
        cfg = set_install_key("people_memory_max", size if size.strip("0KMGTIB") else None)
        if cfg is None:
            return 1
        print(f"all persons together may use {size if size.strip('0KMGTIB') else 'the default'} of memory from "
              "the studio's next start (cudaexplorer update, or a restart); each keeps their own cap")
        if 0 < nbytes < _kg().GUEST_BUILDS_PEOPLE_MIN and _kg().previews_build(cfg):
            least = _kg().GUEST_BUILDS_PEOPLE_MIN / (1 << 30)
            print(f"cudaexplorer: under {least:g}G the preview's visitors cannot build: their {least / 2:g}G comes out "
                  "of this cap and as much must stay for people, so the studio turns their builds off and a visitor "
                  f"reads \"Builds are off in this preview\". Give people at least {least:g}G to keep them on",
                  file=sys.stderr)
        return 0
    if a.isolation is not None:
        # the supervisor reads it at every start and reload (Supervisor.read_settings, person_isolation);
        # off is written as false, so a rerun of the installer keeps it rather than a fresh install's default
        if set_install_key(ISOLATION_KEY, a.isolation == "required") is None:
            return 1
        print("from the studio's next start (cudaexplorer update, or a restart), " + (
            "no person's serve starts without its own filesystem view and CPU share and memory cap, under a cap on "
            "all persons together" if a.isolation == "required" else
            "install.json no longer requires person isolation; KSCOPE_REQUIRE_PERSON_ISOLATION=1 in the studio's "
            "environment still does") + "; on a studio with a workspace per person, `cudaexplorer status` then says "
            "which holds")
        return 0
    if a.erase_orphans:
        return _kg().erase_orphans(port, a.yes)
    if a.more_invites is not None or a.everyone:
        return _kg().more_invites(port, a.more_invites or [], a.everyone)
    try:
        path, request = "/_kg/api/people", None
        forget = a.forget is not None
        if forget or a.remove_workspace is not None:
            if not a.yes:
                print("cudaexplorer: removing personal data needs --yes", file=sys.stderr)
                return 1
            pid, why = _kg().person_named(port, _kg().read_secrets()["owner"], a.forget if forget else a.remove_workspace)
            if why:
                print(f"cudaexplorer: {why}", file=sys.stderr)
                return 1
            path = "/_kg/api/person-forget" if forget else "/_kg/api/person-remove-workspace"
            request = json.dumps({"person": pid,
                                  "confirm": "forget this person" if forget else "remove this workspace"}).encode()
        suspend = a.suspend is not None
        if suspend or a.resume is not None:
            pid, why = _kg().person_named(port, _kg().read_secrets()["owner"], a.suspend if suspend else a.resume)
            if why:
                print(f"cudaexplorer: {why}", file=sys.stderr)
                return 1
            path = "/_kg/api/person-suspend"
            request = json.dumps({"person": pid, "suspended": suspend}).encode()
        status, body = _kg().owner_get(port, path, _kg().read_secrets()["owner"], body=request)
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    if request is not None:
        if status != 200 or not res.get("ok"):
            print(f"cudaexplorer: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
            return 1
        if path == "/_kg/api/person-suspend":
            print(f"suspended {pid}: signed out and refused at sign-in, their data kept until you resume or "
                  "forget them" if suspend else f"resumed {pid}: they can sign in again")
            if res.get("workspace"):                 # signed out all the same; only the serve did not answer
                print(f"cudaexplorer: their workspace is not held yet ({res['workspace'].get('error')}); "
                      "run the command again", file=sys.stderr)
                return 1
            return 0
        print(f"{'forgot' if forget else 'removed workspace of'} {pid}")
        return 0
    if status != 200 or not isinstance(res.get("people"), list):
        print(f"cudaexplorer: the studio did not list its people: {res.get('error') or f'HTTP {status}'}",
              file=sys.stderr)
        return 1
    for p in res["people"]:
        made = _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime(p.get("created") or 0))
        print(f"{p.get('id')}  {made}  {p.get('label') or '(no label)'}")
        w = p.get("workspace") or {}
        usage = "unknown" if w.get("usage_bytes") is None else f"{w['usage_bytes'] / 2**20:.1f} MiB"
        if p.get("suspended") is not None:           # what the owner is keeping, and since when
            since = _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime(p["suspended"]))
            print(f"  SUSPENDED since {since}; data kept " + (usage if w else "none")
                  + ("" if not w or w.get("held") else " (its workspace is not held: suspend again)"))
        if w:
            last = _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime(w.get("last_activity") or 0))
            print(f"  last action {last}; usage {usage}")
        n = p.get("invites")                         # their own invites, where people make any
        if isinstance(n, dict):
            print(f"  invites: {n.get('used', 0)} made an account, {n.get('open', 0)} waiting, of "
                  f"{n.get('allowance', 0)}")
        u = p.get("usage")                           # the access log (serve/person_usage.py)
        if isinstance(u, dict):
            first = _kg().time.strftime("%Y-%m-%d", _kg().time.gmtime(u.get("first") or 0))
            print(f"  since {first}: used {_kg().duration(u.get('used_s'))}, {u.get('builds', 0)} builds, "
                  f"{u.get('gpu_runs', 0)} GPU runs taking {u.get('gpu_s', 0)} s")
    return 0


def more_invites(port: int, given: list, everyone: bool) -> int:
    """``cudaexplorer people --more-invites N PERSON``, or ``--more-invites N --everyone``: N more invites for one person
    to make, or for every person now and later (frontdoor.py:Door._more_invites)."""
    if len(given) != (1 if everyone else 2) or not given[0].isascii() or not given[0].isdigit() \
            or not 1 <= int(given[0]) <= 100:
        print("cudaexplorer: --more-invites takes N, from 1 to 100, and a PERSON, or N and --everyone",
              file=sys.stderr)
        return 1
    owner = _kg().read_secrets()["owner"]
    try:
        request = {"more": int(given[0]), "everyone": True}
        if not everyone:
            pid, why = _kg().person_named(port, owner, given[1])
            if why:
                print(f"cudaexplorer: {why}", file=sys.stderr)
                return 1
            request = {"more": int(given[0]), "person": pid}
        status, body = _kg().owner_get(port, "/_kg/api/person-invites", owner, json.dumps(request).encode(), timeout=30)
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    if status != 200 or not res.get("ok"):
        print(f"cudaexplorer: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    print(f"{res['more']} more invite(s) for everyone: each person may now make {res['allowance']} in all, plus what "
          "you gave them alone" if everyone else
          f"{res['more']} more invite(s) for {res['person']}: they may now make {res['allowance']} in all")
    return 0


def duration(seconds) -> str:
    """Whole seconds as "2h 05m", "7m" or "40s"."""
    s = int(seconds or 0)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m" if s >= 60 else f"{s}s"


def cmd_delete_kernels(a) -> int:
    """The owner's delete of named kernels from the studio's shared workspace, through the door's
    console (Supervisor.delete_kernels). Without --yes it is a dry run, which prints the plan, one
    "NAME FINGERPRINT" line per kernel that would go, to stdout, and the rest to stderr. --yes
    deletes the kernels a plan (--from) names, each only while it is still the one the dry run saw.
    --list prints the names of the workspace's kernels that start with the prefixes given, one a
    line, as --from reads them, and deletes nothing."""
    cfg = _kg().settings()
    port = cfg.get("port", installer.DEFAULT_PORT)
    owner = _kg().read_secrets()["owner"]
    try:
        if a.list is not None:
            status, body = _kg().owner_get(port, "/lineinfo/api/subjects", owner)
            res = _kg().reply_json(status, body)
            if status != 200 or not isinstance(res.get("scratch"), list):
                print(f"cudaexplorer: the studio did not list its kernels: {res.get('error') or f'HTTP {status}'}",
                      file=sys.stderr)
                return 1
            # the workspace's own kernels (subjects@1 "scratch", each its <name>.json, the name a
            # delete takes); a project's targets are the project's
            names = sorted({k["file"][:-5] for k in res["scratch"] if isinstance(k, dict)
                            and isinstance(k.get("file"), str) and k["file"].endswith(".json")})
            for n in names:
                if not a.list or n.startswith(tuple(a.list)):
                    print(n)
            return 0
        rows = [[n] for n in a.names]
        if a.from_file:
            text = sys.stdin.read() if a.from_file == "-" else Path(a.from_file).read_text()
            rows += [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        if not rows:
            print("cudaexplorer: name the kernels to delete (or --from FILE, or --list PREFIX)", file=sys.stderr)
            return 2
        bad = [" ".join(r) for r in rows if len(r) > 2 or (a.yes and len(r) != 2)]
        if bad:
            print("cudaexplorer: " + ("--yes deletes only what a dry run's plan names: run without --yes, "
                                   "save its output, and pass that file with --from"
                                   if a.yes else "a line is a name, or a name and its fingerprint")
                  + f" (first bad line: {bad[0]})", file=sys.stderr)
            return 2
        req = {"names": [r[0] for r in rows], "dry_run": not a.yes}
        if a.yes:
            req.update(confirm=DELETE_CONFIRM, fingerprints={r[0]: r[1] for r in rows})
        status, body = _kg().owner_get(port, "/_kg/api/delete-kernels", owner, json.dumps(req).encode(), timeout=1800)
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    if status != 200 or not isinstance(res.get("results"), list):
        print(f"cudaexplorer: the studio refused the delete: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    dry = bool(res.get("dry_run"))
    for r in res["results"]:
        if r.get("ok"):
            print(f"{r['name']} {r['fingerprint']}" if dry else f"deleted       {r['name']}")
        else:
            word = {"no_answer": "unknown", "partly_deleted": "partly gone"}.get(r.get("code"), "kept")
            print(f"{word:<13} {r['name']}  ({r.get('code')}: {r.get('error')})",
                  file=sys.stderr if dry else sys.stdout)
    done = sum(1 for r in res["results"] if r.get("ok"))
    print(f"{done} of {len(res['results'])} kernels "
          + ("would be deleted; save the lines above as a plan and run `cudaexplorer delete-kernels "
             "--yes --from PLAN` to delete them" if dry else "deleted"),
          file=sys.stderr if dry else sys.stdout)
    return 0 if done == len(res["results"]) else 1


def cmd_starting_kernels(a) -> int:
    """The owner's install of the starting kernels (KernelScope's demos/starting/starting_kernels.toml)
    into the studio's shared workspace, through the door's console (Supervisor.starting_kernels), which
    sends the serve its tutorial_offer op: each one the workspace does
    not hold is built from the release's files, and a name it holds is kept as it is, so nothing is
    deleted or overwritten. --only names some of them, such as a new default kernel. A new person's
    workspace gets the whole set by itself when it is made."""
    cfg = _kg().settings()
    port = cfg.get("port", installer.DEFAULT_PORT)
    owner = _kg().read_secrets()["owner"]
    req = {**({"only": a.only} if a.only else {}), **({"arch": a.arch} if a.arch else {})}
    try:
        # the door's console (Supervisor.starting_kernels), a little longer than its own wait for the serve
        status, body = _kg().owner_get(port, "/_kg/api/starting-kernels", owner, json.dumps(req).encode(),
                                 timeout=3700)
    except TimeoutError:
        print("cudaexplorer: the studio is still building the starting kernels after an hour; `cudaexplorer "
              "delete-kernels --list demo_` shows the ones it has made", file=sys.stderr)
        return 1
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    if status != 200 or not res.get("ok"):
        print(f"cudaexplorer: the studio did not install the starting kernels: {res.get('error') or f'HTTP {status}'}",
              file=sys.stderr)
        return 1
    for r in res.get("installed") or []:
        print(f"installed     {r.get('kernel')}")
    for n in res.get("kept") or []:
        print(f"kept          {n}  (the workspace holds it already)")
    for n, why in (res.get("failed") or {}).items():
        print(f"failed        {n}  ({why})")
    return 1 if res.get("failed") else 0


def cmd_mcp(a) -> int:
    """How to add the agent configs. No line printed here carries a token: Claude Code asks
    `cudaexplorer mcp-headers` for it, and Codex reads it from a variable the profile sets."""
    cfg = _kg().config_dir()
    path = cfg / "mcp/claude-code.json"
    try:
        servers = json.loads(path.read_text())["mcpServers"]
    except (OSError, ValueError, KeyError):
        print(f"cudaexplorer: {path} is missing: rerun the installer", file=sys.stderr)
        return 1
    if a.client == "claude":
        print(f"The config is {path}. It holds no token: Claude Code runs `cudaexplorer mcp-headers`\n"
              "for the Authorization header on each connection. Add it for every project:")
        for name, s in servers.items():
            print(f"  claude mcp add-json --scope user {name} {shlex.quote(json.dumps(s))}")
        print(f"or start Claude Code with:  claude --mcp-config {shlex.quote(str(path))}")
    else:
        print(f"Append {cfg / 'mcp/codex.toml'} to ~/.codex/config.toml. Codex reads each token from a "
              "variable, so put these lines in your shell profile (~/.profile or ~/.bashrc):")
        for name in servers:
            print(f'  export {installer.TOKEN_ENV[name]}="$(cat '
                  f'{shlex.quote(str(cfg / installer.TOKEN_FILE[name]))})"')
        print("The token goes from the file into the variable without passing through any "
              "program's arguments.")
    return 0


def cmd_mcp_headers(a) -> int:
    """Claude Code's headersHelper: one JSON object on stdout, and nothing anywhere else."""
    f = _kg().config_dir() / installer.TOKEN_FILE[a.server]
    try:
        tok = f.read_text().strip()
    except OSError as exc:
        print(f"cudaexplorer: no token for {a.server} ({f}: {exc.strerror}); rerun the installer",
              file=sys.stderr)
        return 2
    if not tok:
        print(f"cudaexplorer: {f} is empty; rerun the installer", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps({"Authorization": f"Bearer {tok}"}) + "\n")
    return 0

