"""Hot-update, rollback, and uninstall commands for the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import door_backup
import door_people

import hotupdate
import installer
from _kg_common import _kg, SEEDED, SEED_FAILED, SEEDING


def unused(p: Path) -> Path:
    """``p``, or ``p-2``, ``p-3``... the first name nothing holds."""
    n, out = 1, p
    while out.exists():
        n += 1
        out = p.with_name(f"{p.name}-{n}")
    return out


def rollback_journal() -> Path:
    return _kg().home() / "run/rollback.json"


def start_restored(a) -> int:
    """Start the release a rollback put back with that release's own `cudaexplorer start`, so its own
    code picks its children and ports and judges when they answer: an older release runs a KernelBox
    of its own for its persons, which this code would wait for on the owner's port in vain."""
    rel = (_kg().home() / "current").resolve()
    done = subprocess.run([str(rel / "venv/bin/python"), str(rel / "repo/studio/cloud/selfhost/kernelgod.py"),
                           "start", *(["--no-systemd"] if getattr(a, "no_systemd", False) else [])],
                          env=dict(os.environ, KG_HOME=str(_kg().home())))
    return done.returncode


def finish_rollback(job: dict) -> None:
    """The rollback's changes, each one safe to repeat: the store put back first, then
    ``current``, then ``previous``. An interrupted rollback finishes from its journal, so a
    release never starts against another release's store."""
    h = _kg().home()
    # A release's own install.json reads as the policy that release's code runs. One without
    # "retention" was written before the personal default by code that ran it shared (a hot update
    # of such an install runs personal, so a rollback to it may refuse where it need not).
    installer.check_personal_retention(h, (job.get("install_json") or {}).get("retention", "shared"))
    if job["restore"]:
        store, snap, aside = h / "data/kscope", Path(job["snap"]), Path(job["aside"])
        if snap.is_dir():
            if store.exists():
                if aside.exists():
                    raise SystemExit(f"cudaexplorer rollback: {store} and {aside} both exist, so the "
                                     "store cannot be put back safely; look at both, then remove one")
                os.replace(store, aside)
            os.replace(snap, store)
        if (aside / "people").exists():
            if (store / "people").exists():
                raise SystemExit("cudaexplorer rollback: both stores hold personal workspaces, so none were overwritten")
            os.replace(aside / "people", store / "people")
        # The restored pair's snapshot directory goes, unless the pair came from a store an older
        # release set aside in data/.
        if snap.parent.parent == h / "snapshots":
            shutil.rmtree(snap.parent, ignore_errors=True)
        installer.sync_directory(store.parent)
    if job.get("install_json") is not None:
        installer.write_private(_kg().config_dir() / "install.json", json.dumps(job["install_json"], indent=1) + "\n")
        installer.write_mcp_configs(_kg().config_dir(), job["install_json"], installer.launcher_path())
    # previous before current: until current moves, the newer release (which reads this
    # journal) is still the one the launcher runs, so an interrupt is finished by it
    installer.relink(h / "previous", f"releases/{job['from']}")
    installer.relink(h / "current", f"releases/{job['to']}")
    installer.sync_directory(h)
    _kg().rollback_journal().unlink(missing_ok=True)
    installer.sync_directory(_kg().rollback_journal().parent)


def keep_current_settings(proposed: dict, target: str) -> dict:
    """The install.json a rollback to release ``target`` writes: that release's own (``proposed``), with the
    settings installer.ROLLBACK_KEEPS names as the install.json in use has them (a setting it lacks left out, a
    port it lacks kept as the release's, and so the guests' KernelBox when the release's is "shared", which it then
    says), so going back turns off no isolation choice and moves no port but an inner one that another program holds
    now (installer.port_taken), which goes back to the release's own, and of the admission choices only the preview
    settings below. It says which of them the older release had set otherwise, by name alone, because a value such as
    the registration contact may name someone. The older release's retention stays, so when it cannot hold the
    preview set now (installer.preview_holds: a public preview with open registration or the preview's builds on a
    shared studio, a link preview on one that keeps no people), the least that makes it hold is turned off: the share
    links, then the builds, then the preview itself (installer.preview_turned_off), and it says what. With no
    install.json in use it changes nothing; with one it cannot read it changes nothing and says so."""
    path = _kg().config_dir() / "install.json"
    try:
        live = json.loads(path.read_text())
    except FileNotFoundError:
        return proposed
    except (OSError, ValueError):
        live = None
    if not isinstance(live, dict):
        _kg().say(f"{path} cannot be read, so the rollback takes {target[:10]}'s own settings, its ports included")
        return proposed
    # an inner port of the file in use that another program holds now, with the studio stopped (the newer release's
    # start failed on it, say), goes back to the older release's own when that one is free and none of the ports that
    # stay, so that release can start; the door's port stays, because it is the address people and nginx reach, and a
    # CPU-only release starts no KernelBox (cpu_only is the release's own, which the rollback does not keep)
    inner = ("serve_port", "viewer_port") if proposed.get("cpu_only") else ("serve_port", "viewer_port", "kbox_port")
    stay = {live.get(k) for k in installer.PORT_KEYS if k in installer.ROLLBACK_KEEPS}
    taken = [k for k in inner
             if all(isinstance(p, int) and 0 < p < 65536 for p in (live.get(k), proposed.get(k)))
             and proposed[k] not in stay and installer.port_taken(live[k]) and not installer.port_taken(proposed[k])]
    # a setting the file in use lacks is off there, so it goes; a port it lacks stays the release's own, because the
    # agents' configs and every start need all four
    kept = {k: v for k, v in proposed.items()
            if k not in installer.ROLLBACK_KEEPS or k in taken or (k in installer.PORT_KEYS and k not in live)}
    kept.update((k, live[k]) for k in installer.ROLLBACK_KEEPS if k in live and k not in taken)
    if taken:
        _kg().say(f"another program holds {', '.join(f'{k} {live[k]}' for k in taken)}, so the rollback takes "
                  f"{target[:10]}'s own" + ("; agents set up with `cudaexplorer mcp claude` or `cudaexplorer mcp codex` "
                                            "need it run again" if "kbox_port" in taken else ""))
    # The guests' KernelBox the file in use lacks, as after a --cpu-only or shared-retention reinstall where it does not
    # apply, stays the release's own "shared", so its guests keep the install's own KernelBox. Its "off" goes, which
    # a missing key means there too, so a later install takes the default again, and so does an installer's "own"
    # from before 2026-10-29, whose own KernelBox may listen on a port the file in use gave to another.
    if "personal_kbox" not in live and proposed.get("personal_kbox") == "shared":
        kept["personal_kbox"] = "shared"
        if installer.shared_personal_kbox(kept):
            _kg().say(f"{target[:10]} gives its guests the GPU again, through the install's own KernelBox (its "
                      "personal_kbox, which the settings in use lack); a later install with --no-personal-kbox-url "
                      "turns that off")
    unset = object()
    otherwise = [k for k in installer.ROLLBACK_KEEPS if kept.get(k, unset) != proposed.get(k, unset)]
    if otherwise:
        _kg().say(f"{target[:10]} had set these otherwise, and the rollback keeps the current ones (a release older "
                  f"than a setting does not act on it): {', '.join(otherwise)}")
    off = installer.preview_turned_off(kept)
    turned = [k for k, v in off.items() if kept.get(k, v) != v]      # a key the file lacks is off already
    kept.update(off)
    if turned:
        # the preview's mode names nobody, so the message may give it, when it is one the installer takes
        mode = live.get("preview") if live.get("preview") in installer.PREVIEW_MODES[1:] else "public|link"
        flags = {"preview": f"--preview {mode}", "preview_builds": "--preview-builds on",
                 "share_links": "--share-links on"}
        _kg().say(f"{target[:10]} keeps its retention ({kept.get('retention') or installer.DEFAULT_RETENTION}), which "
                  f"cannot hold the preview set now, so the rollback turns these off: {', '.join(turned)}. A later "
                  f"install turns them on again with {', '.join(flags[k] for k in turned)}, with --retention personal "
                  "where they need it")
    return kept


def cmd_rollback(a) -> int:
    """Back to KG_HOME/previous, only when that release passed its smoke. When a snapshot of the
    store was kept as that release left it, ask (or --yes) before putting it back; the newer
    store is kept beside it."""
    h = _kg().home()
    if _kg().interrupted_rollback() is not None and _kg().rollback_journal().is_file():
        job = json.loads(_kg().rollback_journal().read_text())
        _kg().say(f"finishing the rollback to {job['to'][:10]} that was interrupted")
        if _kg().cmd_stop(a):
            _kg().say("the studio did not stop, so nothing was changed")
            return 1
        _kg().finish_rollback(job)
        return _kg().start_restored(a)
    link = h / "previous"
    if not link.is_symlink():
        _kg().say("no previous release to go back to (an upgrade sets one)")
        return 1
    target = (h / os.readlink(link)).resolve()
    releases = (h / "releases").resolve()
    if target.parent != releases or not installer.RELEASE_RE.fullmatch(target.name):
        _kg().say(f"the previous release {target} is not under {releases}: refused")
        return 1
    if not (target / ".complete").is_file():
        _kg().say(f"the previous release {target.name[:10]} is not complete: refused")
        return 1
    if not ((target / ".smoked").is_file() or (target / ".served").is_file()):
        _kg().say(f"the previous release {target.name[:10]} never passed its smoke, nor served as a "
            "hot update: refused")
        return 1
    who = hotupdate.identity(target)
    if who["problems"]:
        _kg().say(f"the previous release does not say what it is ({'; '.join(who['problems'])}): refused")
        return 1
    cur = (h / "current").resolve()
    if cur.parent != releases:
        _kg().say(f"the current release {cur} is not under {releases}: refused")
        return 1
    want, have = installer.release_layout(target), installer.release_layout(cur)
    if want != have:
        # The installer no longer switches layouts, so no install could come forward again
        # from the store this rollback would put back.
        _kg().say(f"the previous release {target.name[:10]} reads the {want} storage layout and the current one "
            f"reads {have}, and this install no longer switches storage layouts, so nothing was changed")
        return 1
    snap = h / "snapshots" / target.name / "kscope"
    kept = target / ".install.json"
    proposed = json.loads(kept.read_text()) if kept.is_file() else None
    try:
        installer.check_personal_retention(h, (proposed or {}).get("retention", "shared"))
    except installer.Refused as exc:
        _kg().say(_kg().refusal_text(exc))
        return 1
    if (snap / "people").exists():
        _kg().say("the rollback snapshot holds personal workspaces whose lifetime cannot be restored: refused")
        return 1
    restore = False
    if snap.is_dir():
        when = _kg().time.strftime("%Y-%m-%d %H:%M UTC", _kg().time.gmtime(snap.parent.stat().st_mtime))
        if a.yes:
            restore = True
        elif a.keep_store:
            restore = False
        elif sys.stdin.isatty():
            ans = input(f"Put back the store as {target.name[:10]} left it ({when})? What was built "
                        "since then is set aside, not deleted. [y/N] ")
            restore = ans.strip().lower() in ("y", "yes")
        else:
            _kg().say("a snapshot of the store is kept for that release: pass --yes to put it back, or "
                "--keep-store to keep the store as it is. Nothing was changed")
            return 1
    if _kg().cmd_stop(a):
        _kg().say("the studio did not stop, so nothing was changed")
        return 1
    try:
        installer.check_personal_retention(h, (proposed or {}).get("retention", "shared"))
    except installer.Refused as exc:
        _kg().say(_kg().refusal_text(exc))
        _kg().cmd_start(a)
        return 1
    job = {"from": cur.name, "to": target.name, "restore": restore, "snap": str(snap),
           "aside": str(_kg().unused(h / f"data/kscope.before-rollback-{_kg().time.strftime('%Y%m%dT%H%M%S')}")),
           "install_json": keep_current_settings(proposed, target.name) if proposed is not None else None}
    installer.write_private(_kg().rollback_journal(), json.dumps(job) + "\n")
    installer.sync_directory(_kg().rollback_journal().parent)
    _kg().finish_rollback(job)
    if restore:
        _kg().say(f"put back the store as {target.name[:10]} left it; the newer one is in {job['aside']}")
    _kg().say(f"switched back to {target.name[:10]}")
    return _kg().start_restored(a)


# --- hot update (hotupdate.py, docs/self-hosting.md) ------------------------------------

def _serve_status(url: str, headers=None) -> dict:
    """The serve's /api/status, or {} when it does not answer one."""
    try:
        code, body = _kg().http(url.rstrip("/") + "/api/status", headers)
        st = json.loads(body) if code == 200 else None
        return st if isinstance(st, dict) else {}
    except (OSError, ValueError):
        return {}


def _status_commit(url: str, headers=None) -> "str | None":
    """The commit a serve's status says its sources are (lineinfo_split/build_info.py)."""
    build = _kg()._serve_status(url, headers).get("build")
    return build.get("commit") if isinstance(build, dict) else None


def restart_supervised(changed: list, root: Path, target: str, limit_s: float,
                       no_systemd: bool, full: bool = False, stopped: bool = False) -> "tuple[str, str | None]":
    """The running supervisor onto release ``root`` (current by now): a reload of its children
    (SIGHUP) when it takes one and the change leaves its own code alone, else a restart of the
    whole service by the new release's own `cudaexplorer start`. ``stopped``: the update stopped the studio for
    the store's snapshot, so it is started. Returns (how, None) once every readiness check passes and the serve
    says it runs ``target``, else (how, why not)."""
    rec = None if stopped else _kg().supervisor_record()
    # a background supervisor that has not yet published its record runs too (its pid file says so): it is
    # restarted and checked like any other, never taken for a stopped studio
    if rec is None and not stopped and not _kg().service_starting() and _kg().running_pid() is None:
        return "not running", None
    touched = hotupdate.supervisor_touched(changed, (rec or {}).get("modules"))
    store = _kg().home() / "data/kscope"
    try:
        seeder = json.loads((store / SEEDING).read_text()).get("pid")
    except (OSError, ValueError, AttributeError):
        seeder = None
    # a first start that has not got to its seed yet, or a seed (a retry too) the supervisor runs now
    seeding = (not (store / SEEDED).is_file() and not (store / SEED_FAILED).is_file()) or \
        (rec is not None and seeder == rec.get("pid"))
    gone = None
    reload = rec and rec.get("reload") == 1 and not touched and not full and not seeding
    exited = reload and not _kg().is_our_supervisor(int(rec["pid"]), rec.get("start"))
    if exited:
        # it exited since its record was read, so its pid may name another process now: never signalled,
        # the service is started afresh
        reload, rec = False, None
    if reload:
        how = "a reload of the children, with the door up"
        before = int(rec.get("reloads") or 0)
        def gone():
            # a supervisor that died in its reload is never waited on, even when systemd starts another
            return None if _kg().is_our_supervisor(int(rec["pid"]), rec.get("start")) else \
                f"the supervisor exited in its reload; see {_kg().home() / 'logs'}"
        os.kill(int(rec["pid"]), signal.SIGHUP)    # checked just above: its start time and command
        end = _kg().time.monotonic() + _kg().RELOAD_ACK_S
        while int((_kg().supervisor_record() or {}).get("reloads") or 0) <= before:
            if why := gone():
                return how, why
            if _kg().time.monotonic() > end:
                return how, f"the supervisor did not reload within {_kg().RELOAD_ACK_S} s"
            _kg().time.sleep(0.1)
    else:
        how = "a restart of the service (" + (
            "it was stopped for the store's snapshot" if stopped
            else "the supervisor exited before its reload" if exited
            else f"the change reaches the supervisor's own {', '.join(touched[:3])}" if touched
            else "the serve did not say it runs the current release" if full
            else "it is starting, with no supervisor record yet" if rec is None
            else "it is still seeding the store, which a reload would wait out" if seeding
            else "the running supervisor predates reloads") + ")"
        r = subprocess.run([str(root / "venv/bin/python"), str(root / "repo/studio/cloud/selfhost/kernelgod.py"),
                            "start", *(["--no-systemd"] if no_systemd else [])], env=_kg().start_env())
        if r.returncode:
            return how, f"`cudaexplorer start` exited {r.returncode}"
    why = _kg().wait_ready(limit_s, gone)
    if why:
        return how, why
    got = _kg()._status_commit(f"http://127.0.0.1:{_kg().ports_for(_kg().settings())['serve']}",
                         _kg().signed_owner(_kg().read_secrets()["actor_key"]))
    if got != target:
        return how, f"the serve says it runs {got or 'no stamped commit'}, not {target[:10]}"
    return how, None


def service_starting() -> bool:
    """This install's systemd unit is starting or restarting (its supervisor has written no record
    yet, as in a RestartSec wait): a release switched now would start unchecked."""
    return installer.unit_is_ours(_kg().home()) and _kg().systemd_user() and _kg().unit_active()


def update_lock():
    """KG_HOME/run/update.lock (installer.take_update_lock), held for one update or one prune of old releases, as
    an fd, or None while an install, another update or a prune holds it."""
    _kg().prepare_home()
    return installer.take_update_lock(_kg().home())


#: an update that finds its release current and served already reads the serve's commit this far apart. Tests set
#: it to 0 rather than replacing time.sleep, which is the whole process's

def cmd_update(a) -> int:
    """A hot update: a release built from the current one and a patch (hotupdate.py), switched to,
    and the serves restarted onto it; the old release is put back when the new one does not answer
    with the patch's commit."""
    t0 = _kg().time.monotonic()
    h = _kg().home()
    why = _kg().interrupted_rollback()
    if why:
        _kg().say(why)
        return 1
    if bool(a.patch) == bool(a.repo):
        _kg().say("give a patch (hotupdate.py build writes one), or --repo DIR --commit SHA on a box with the repo")
        return 2
    lock = _kg().update_lock()
    if lock is None:
        _kg().say(f"an install, an update or a prune holds {_kg().home() / 'run/update.lock'}: nothing was changed")
        return 1
    try:
        return _kg()._update(a, t0, h)
    finally:
        os.close(lock)


def _prune_before_start(h: Path, new: Path) -> None:
    """Remove old release folders (installer.prune_releases) just before the serve's children start on ``new``,
    under the update's lock, so no install or other update builds meanwhile. Releases share files by hard link, so
    a removal changes the ctime of files ``new`` runs, and a process that loaded such a file before the change can
    no longer know its own code (rsi_core.identity judges a file whose ctime is newer than the process unknown):
    every op worker then misses the release's fast-load cache and builds its scheduler again, as one did
    after a prune that ran after the restart. Here the change is older
    than every child that starts on ``new``. ``new`` stays, and so do current, which a start that fails puts back,
    and previous. Never in --dry-run or --bake-only, which switch nothing: a removal would change the ctime of
    files the release they built shares, so the update after them could not keep it (hotupdate.still_prepared
    compares tree_stamp) and would build and bake it again. An update stopped between this prune and its switch,
    or one whose start fails, leaves its prepared release with changed ctimes, so the update after it builds and
    bakes that release again: release time only, while the old release serves."""
    pruned = installer.prune_releases(h, _kg().supervisor_releases(), switching_to=new.name)
    if pruned:
        _kg().say(pruned)
    # the removals, as the update's own links did, moved the ctime of each source ``new`` shares past its bytecode,
    # which every child would then judge by compiling the source: written again now, before any starts
    _kg().say(f"bytecode: {hotupdate.recompile(new)}")
    # identity judges a file changed less than RACY_NS (100 ms, rsi_core/_import_watch.py) before a process's start,
    # which /proc rounds down to a clock tick, as changed after it: no child starts inside that window
    _kg().time.sleep(_kg().PRUNE_SETTLE_S)


def _update(a, t0: float, h: Path) -> int:
    try:
        if a.repo:
            if not a.commit:
                _kg().say("--repo needs --commit")
                return 2
            who = hotupdate.identity((h / "current").resolve())
            tmp = h / "tmp" / f"hotpatch-{os.getpid()}.tar.gz"
            try:
                hotupdate.build(Path(a.repo), a.commit, [c for c in (who["code_commit"], who["bundle_commit"]) if c],
                                tmp, fetch=not a.no_fetch, accept_recipe=a.accept_recipe)
                patch = hotupdate.Patch(tmp)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            patch = hotupdate.Patch(a.patch)
        res = hotupdate.prepare(h, patch, verify_all=a.verify_all)
        # the retention the install runs: one that records none runs the default, personal (runs_personal)
        installer.check_landlock(h / "releases" / res["to"], "personal" if _kg().runs_personal(_kg().settings()) else "shared")
    except installer.Refused as e:
        print(e, file=sys.stderr, flush=True)
        return 1
    target = patch.target
    if res.get("noop"):
        # the release is current already, from this update run before
        if a.no_restart or a.dry_run or a.bake_only:
            _kg().say(f"{res['to'][:12]} is current already: nothing to do")
            return 0
        if (h / "current/.served").is_file():
            # that run finished: it restarted and checked, so this one only checks, as long as a
            # busy serve needs, and changes nothing either way; each poll signs afresh, because the
            # serve takes a signature for 300 s and --ready-s may be longer
            url = f"http://127.0.0.1:{_kg().ports_for(_kg().settings())['serve']}"
            key = _kg().read_secrets()["actor_key"]
            end = _kg().time.monotonic() + a.ready_s
            while (got := _kg()._status_commit(url, _kg().signed_owner(key))) != target:
                if _kg().time.monotonic() > end:
                    _kg().say(f"{res['to'][:12]} is current and served before, but now answers as "
                        f"{str(got)[:10]}, not {target[:10]}, after {a.ready_s:.0f} s: "
                        "nothing was changed (`cudaexplorer status` says what is down)")
                    return 1
                _kg().time.sleep(_kg().SERVED_POLL_S)
            _kg().say(f"{res['to'][:12]} is current and answers as {target[:10]}: nothing to do")
            return 0
        # a run cut short after its switch: it may have restarted nothing, and a child that came
        # back meanwhile on the new code says nothing of the supervisor's, so the whole studio
        # restarts now, after the prune that run did not reach. A served release prunes nothing
        # above: a removal then would change the ctime of files its running children loaded
        _kg()._prune_before_start(h, (h / "current").resolve())
        if _kg().supervisor_record() is None and not _kg().service_starting():
            _kg().say(f"{res['to'][:12]} is current; the studio is not running: `cudaexplorer start` starts it")
            return 0
        bg = a.no_systemd or _kg().running_pid() is not None
        try:
            how, why = _kg().restart_supervised([], (h / "current").resolve(), target, a.ready_s, bg, full=True)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - whatever stopped it, the old release goes back
            how, why = "the restart", f"{type(e).__name__}: {e}"
        if why:
            prev = h / "previous"
            if not (prev.is_symlink() and (prev.resolve() / ".complete").is_file()):
                _kg().say(f"{res['to'][:12]} is current but does not come up ({why}), and there is no previous "
                    "release to put back")
                return 1
            _kg().say(f"{res['to'][:12]} does not come up ({why}), so {prev.resolve().name[:12]} is put back")
            failed = os.readlink(h / "current")
            installer.relink(h / "current", os.readlink(prev))
            # never .served, so a rollback refuses it, and the next update builds it again
            installer.relink(prev, failed)
            old = (h / "current").resolve()
            subprocess.run([str(old / "venv/bin/python"), str(old / "repo/studio/cloud/selfhost/kernelgod.py"),
                            "start", *(["--no-systemd"] if bg else [])], env=dict(os.environ, KG_HOME=str(h)))
            return 1
        installer.mark_served(h / "current")
        _kg().say(f"{target[:10]} runs ({how})")
        return 0
    if res.get("kept"):
        # the header set is the one the run that built the release made: this run built nothing
        said = (f"the run that built it said: {res['pch']}" if res.get("pch")
                else "the run that built it recorded no header precompile")
        outcome = (f"kept as an earlier run built it (it and {res['from'][:12]} checked unchanged since in "
                   f"{res['timings']['build_s']} s; {said})")
    else:
        outcome = (f"built in {res['timings']['build_s']} s ({res['linked_files']} files linked in "
                   f"{res['timings']['link_s']} s, the patch checked and applied in {res['timings']['patch_s']} s; "
                   f"{res['pch']})")
    _kg().say(f"{res['to']} is {target[:10]} on bundle {res['bundle'][:10]}: "
        f"{len(res['changed'])} file(s) changed from {res['from'][:12]}, {outcome}"
        + ("" if patch.man.get("on_main") else f"; NOT on origin/main ({', '.join(patch.man.get('branches') or [])})"))
    for w in patch.man.get("accepted") or []:
        _kg().say(f"built with --accept-recipe: {w}")
    if a.dry_run:
        _kg().say("--dry-run: the release is built and checked; nothing was switched")
        return 0
    new = h / "releases" / res["to"]
    _kg().fetch_libraries(new, _kg().LIBRARIES_UPDATE_S)  # the new release's pins, while the old one still serves
    # the new release's fast-load cache, built while the old one still serves, so the new serve's first schedules
    # read it; a bake that fails says so in one line, and only --bake-only stops on it
    baked = _kg().bake_release(new, a.bake_only)
    if a.bake_only:
        if not baked:
            _kg().say("--bake-only: the fast-load bake did not finish, so nothing was switched")
            return 1
        _kg().say(f"--bake-only: {res['to'][:12]} is built, its fast-load bake is done or has nothing to do (the line above "
            "says which), and nothing was switched; the same update without --bake-only keeps both while neither "
            "release changes")
        return 0
    # before the drain, so the removal holds no door, and before the switch, so every child that starts on the new
    # release starts after the ctime of its files has moved
    _kg()._prune_before_start(h, new)
    if a.no_restart:
        return _kg()._switch_and_restart(a, h, new, res, target, t0)
    # drained before the switch, so the old serve never runs on while `current` names the new release's
    # files, and the file stands through the restart, or the putting back of the old release
    with _kg().drain_serve():
        return _kg()._switch_and_restart(a, h, new, res, target, t0)


def _switch_and_restart(a, h: Path, new: Path, res: dict, target: str, t0: float) -> int:
    """The update's switch of ``current`` to the release ``new`` and its restart onto it, and the old release
    put back when the new one does not come up.

    Every update keeps a snapshot of the store as the old release left it (docs/self-hosting.md), so a rollback can
    put it back. A consistent copy needs a store nothing writes, and a drained serve still answers requests, any of
    which may write, so a running studio is stopped for the copy and started on the new release after it: the door
    goes down for the copy and the start, instead of staying up through a reload. A store that gets no snapshot
    (empty, or past installer.STORE_COPY_MAX) keeps the reload, and is never copied. The copy follows a reading of
    the store's size taken once it is stopped, so a store that grew past the limit during the stop is not copied,
    and the receipt records what was copied. A copy that fails stops the update before the switch, and the old
    release starts again. --no-restart leaves the studio running, so it takes no snapshot and says so. The snapshots
    of other releases go only once the new release has come up (installer.prune_snapshots), so a new release that
    does not come up is put back with its previous release's snapshot still there.

    From the stop on, every way out but success, an exception or Ctrl+C included, goes through _recover: the old
    release's links come back where they moved, and the old release is started where the update left the studio
    down or running the new code, whatever became of the links; the first error is the one that propagates."""
    cur_link = os.readlink(h / "current")
    old_rel = Path(cur_link).name
    prev_link = os.readlink(h / "previous") if (h / "previous").is_symlink() else None
    t_switch = _kg().time.monotonic()
    # a background supervisor that has not yet published its record is running too (its pid file says so)
    was_running = (_kg().supervisor_record() is not None or _kg().service_starting()
                   or _kg().running_pid() is not None)
    # a restart starts the studio the way it runs now: a background supervisor stays one
    no_systemd = a.no_systemd or _kg().running_pid() is not None
    # what _recover undoes: the studio may be down (the stop began), the restart may have run the new code
    state = {"down": False, "stopped": False, "restarted": False, "done": False}
    try:
        stopped = False
        if a.no_restart:
            installer.drop_snapshot(h, old_rel)
            _kg().say("no snapshot of the store: --no-restart leaves the studio running, and only a stopped store "
                      "gives a consistent copy, so a rollback keeps the store as it is")
        else:
            room = installer.snapshot_room(h)
            if was_running and room[1] is None:
                state["down"] = True
                if _kg().stop_supervisor():
                    _kg().say("the studio did not stop for the store's snapshot, so nothing was switched")
                    return 1
                stopped = state["stopped"] = True
                room = installer.snapshot_room(h)     # stopped now: this reading is the one the copy follows
            try:
                _kg().say(installer.snapshot_store(h, old_rel, room=room))
            except installer.Refused as e:
                _kg().say(f"no snapshot of the store could be kept ({e}), so nothing was switched")
                return 1
        installer.switch_current(h, new)
        _kg().say(f"switched: current is {res['to'][:12]}, previous {old_rel[:12]}")
        how, why = "no restart (--no-restart)", None
        try:
            if not a.no_restart:
                state["restarted"] = was_running
                how, why = _kg().restart_supervised(res["changed"], new, target, a.ready_s, no_systemd,
                                                    stopped=stopped)
        except (Exception, SystemExit) as e:      # noqa: BLE001 - whatever stopped it, the old release goes back
            why = f"{type(e).__name__}: {e}"
        if why:
            _kg().say(f"the new release did not come up ({why}), so {old_rel[:12]} is put back")
            return 1
        state["done"] = True
        if how == "not running":
            _kg().say(f"the studio is not running: `cudaexplorer start` starts {target[:10]}")
        elif not a.no_restart:
            installer.mark_served(new)
            installer.prune_snapshots(h, old_rel)
        _kg().say(f"{target[:10]} runs ({how}): {_kg().time.monotonic() - t0:.1f} s from the command, "
            f"{_kg().time.monotonic() - t_switch:.1f} s of it the switch and the restart")
        return 0
    finally:
        if not state["done"]:
            _recover(h, cur_link, prev_link, was_running, no_systemd, state)


def _recover(h: Path, cur_link: str, prev_link: "str | None", was_running: bool, no_systemd: bool,
             state: dict) -> None:
    """_switch_and_restart's way out of an update that did not finish: ``current`` and ``previous`` back where they
    moved (_put_back), then the old release started where the studio is down after the update's stop, or where the
    restart may have left it on the new code. Never raises, so the error that ended the update is the one the caller
    sees. `cudaexplorer start` and the supervisor take their release from ``current``, so when ``current`` could not
    be put back no start runs: it would start the failed release again. The studio is then left stopped, and this
    says so and how to put the link back."""
    old = (h / cur_link).resolve()
    try:
        _put_back(h, cur_link, prev_link)
    except OSError as e:
        _say_safely(f"`current` and `previous` could not all be put back ({type(e).__name__}: {e})")
    try:
        now = (h / "current").resolve()
        if now != old:
            # whatever the restart brought up runs the failed release, so it goes down; a stop that fails is said
            stop_failed = bool(state["restarted"]) and _kg().stop_supervisor() != 0
            left = (f"the failed {now.name[:12]} may still be running, since its stop failed: `cudaexplorer stop` "
                    "stops it" if stop_failed else "the studio is stopped")
            _say_safely(f"`current` still names {now.name[:12]}, which did not come up, so nothing is started and "
                        f"{left}; `ln -sfn {cur_link} {h / 'current'}`, then `cudaexplorer start`, starts "
                        f"{old.name[:12]}")
            return
    except BaseException as e:  # noqa: BLE001 - never a second error over the first
        _say_safely(f"the stop after a link that could not be put back failed ({type(e).__name__}: {e})")
        return
    try:
        running = _kg().supervisor_record() is not None or _kg().service_starting()
        if state["stopped"]:
            start = True                        # the update stopped it, and nothing it started since came up
        elif not running:
            start = was_running                 # a stop cut short by Ctrl+C, or a restart that left it down
        elif state["restarted"]:
            start = True
        elif was_running and not state["down"]:
            # nothing was restarted, but a child that exited meanwhile came back on the new code
            want = hotupdate.identity(old)["code_commit"]
            start = _kg()._status_commit(f"http://127.0.0.1:{_kg().ports_for(_kg().settings())['serve']}",
                                         _kg().signed_owner(_kg().read_secrets()["actor_key"])) != want
        else:
            start = False
    except (Exception, SystemExit) as e:  # noqa: BLE001 - not knowing what runs, the old release is started
        _say_safely(f"what runs now could not be read ({type(e).__name__}: {e}), so {old.name[:12]} is started")
        start = True
    if start:
        _start_again(old, no_systemd)


def _put_back(h: Path, cur_link: str, prev_link: "str | None") -> None:
    """``current`` and ``previous`` as they were before the update's switch, each only where it moved, so an update
    that never switched writes nothing. Both are tried; the first OSError is raised after."""
    first = None
    for name, want in (("previous", prev_link), ("current", cur_link)):
        path = h / name
        try:
            if (os.readlink(path) if path.is_symlink() else None) == want:
                continue
            if want is None:
                path.unlink(missing_ok=True)
            else:
                installer.relink(path, want)
        except OSError as e:
            first = first or e
    if first is not None:
        raise first


def _start_release(rel: Path, no_systemd: bool) -> int:
    """Start the studio on release ``rel`` with that release's own `cudaexplorer start`; returns its exit code."""
    return subprocess.run([str(rel / "venv/bin/python"), str(rel / "repo/studio/cloud/selfhost/kernelgod.py"),
                           "start", *(["--no-systemd"] if no_systemd else [])], env=_kg().start_env()).returncode


def _say_safely(line: str) -> None:
    """Say ``line``, unless stdout is gone (a closed pipe): recovery goes on either way."""
    with contextlib.suppress(OSError, ValueError):
        _kg().say(line)


def _start_again(rel: Path, no_systemd: bool) -> bool:
    """Start the old release ``rel`` (which ``current`` names again) after an update that did not finish, and say
    plainly which release the studio is left on, or that it is stopped. A second Ctrl+C during the start is said
    too, and the caller's own error stays the one that propagates."""
    try:
        code = _kg()._start_release(rel, no_systemd)
    except BaseException as e:  # noqa: BLE001 - said, and the caller's own outcome stands
        code = f"{type(e).__name__}: {e}"
    if code:
        _say_safely(f"starting {rel.name[:12]} again failed (`cudaexplorer start`: {code}), so the studio is stopped "
                    "(or, after a Ctrl+C, may still be starting: `cudaexplorer status` says), and `cudaexplorer start` "
                    "starts it")
        return False
    _say_safely(f"the studio is started again on {rel.name[:12]}, which is current")
    return True


def cmd_uninstall(a) -> int:
    if installer.read_marker(_kg().home()) is None:
        _kg().say(f"{_kg().home()} holds no {installer.MARKER}, so it is not a CUDA Explorer install: nothing was changed")
        return 1
    if _kg().cmd_stop(a):
        _kg().say("the studio did not stop, so nothing was removed")
        return 1
    return 0 if installer.remove_install(_kg().home(), _kg().config_dir(), a.purge) else 1

