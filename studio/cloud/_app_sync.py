"""Data lease, Volume restore, and background/final Volume sync mixin for app.Deployment."""
from __future__ import annotations

import os
import sys
import threading
import time


def _app():
    return sys.modules["app"]


class _AppSyncMixin:
    """Lease management, Volume restore, dirty tracking, and sync/commit logic."""

    LATE_SYNCS_WARN = 3
    # Retry failed copies/commits with capped backoff until they land.
    RETRY_BACKOFF_S = (2, 5, 10, 20, 40, 60)
    FINAL_RETRY_S = (1, 2)
    FINAL_BUDGET_S = 20
    OVERDUE_S = 60
    # A save commits whole; partial publication can expose an index before its files.
    STALLED_AFTER_S = 120
    # If the final lock wait expires, leave the lease to expire while the old save can write.
    FINAL_LOCK_WAIT_S = 15
    HEARTBEAT_JOIN_S = 5
    SYNC_LOCK_WAIT_S = 30
    EDIT_RETRY_WAIT_S = 4

    def acquire_lease(self, wait_s: float = 840) -> None:
        # A retiring holder releases only after its in-flight requests finish.
        import lease
        a = _app()
        self.lease = lease.Lease(a.state, self.me, a.LEASE_S)
        self.lease.acquire(wait_s)

    def holds_lease(self) -> bool:
        if self.lease is None:
            return False
        if self.lease.lost():
            if not self.fenced:
                self.fenced = "another container holds the data lease"
                print(f"[studio] FENCED: {self.fenced}; no more Volume writes", flush=True)
            return False
        return self.lease.fresh()      # a late heartbeat: skip this write, not fenced

    def heartbeat(self) -> None:
        while not self.stop.wait(10):
            if self.lease is None or self.retired:
                return
            try:
                self.lease.extra = {"saved_at": self._last_good_at}
                if not self.lease.beat():
                    self.holds_lease()
                    return
            except Exception as exc:               # noqa: BLE001 — retry next beat
                print(f"[studio] heartbeat: {type(exc).__name__}: {exc}", flush=True)

    def start_heartbeat(self) -> threading.Thread:
        t = threading.Thread(target=self.heartbeat, name="studio-lease", daemon=True)
        self._heartbeat_thread = t
        t.start()
        return t

    def release_lease(self, note: "dict | None" = None) -> None:
        try:
            if self.lease is not None:
                self.lease.extra = {"saved_at": self._last_good_at}
                self.lease.release(note)
        except Exception:                          # noqa: BLE001 — exiting anyway
            pass

    def note_restart(self) -> None:
        pred = getattr(self.lease, "predecessor", None)
        if pred is None:
            return                                  # not the lease holder's start
        a = _app()
        n, rec = pred
        at = self.boot["t0"]
        rec = rec if isinstance(rec, dict) else None
        hb = rec.get("ts") if rec else None
        saved = rec.get("saved_at") if rec else None
        restored, source = ((saved, "its last good save") if isinstance(saved, (int, float))
                            else (self.boot.get("saved_copy_newest"), "the newest file in the copy"))
        lost = (f"what changed after its last good save ({a._utc(restored, at)}) was lost"
                if restored is not None else "what it had not saved was lost")
        if rec is None:
            clean, cause = True, ("the first start of this deployment's saved state: no container "
                                  "held it before")
        elif rec.get("released"):
            final = rec.get("final_save", "ok")   # (an older studio's release says nothing of it)
            clean = final == "ok"
            cause = (f"the previous container stopped cleanly: its final save ran and it "
                     f"released the data lease at {a._utc(hb, at)}" if clean else
                     f"the previous container released the data lease at {a._utc(hb, at)}, but its "
                     f"final save did not complete ({final}); {lost}")
        else:
            clean = False
            cause = (f"the previous container stopped without its final save (its data lease, "
                     f"lease:{n}, was never released; last heartbeat {a._utc(hb, at)}); {lost}")
        notice = {"at": at, "clean": clean, "cause": cause, "predecessor_heartbeat": hb,
                  "restored_save_at": restored}
        self.restart = {**notice,
                        "predecessor": (None if rec is None else
                                        {"lease": n, "holder": rec.get("holder"),
                                         "released": bool(rec.get("released")), "heartbeat": hb,
                                         "final_save": rec.get("final_save")}),
                        "restored_from": source if restored is not None else None,
                        "restored_age_s": round(at - restored, 1) if restored is not None else None}
        from rsi_core.io import atomic_write_json
        try:   # a notice of this start only, so never flushed
            atomic_write_json(os.path.join(a.STATE, a.RESTART_FILE), notice, fsync=False)
        except OSError as exc:
            print(f"[studio] restart notice: {exc}", flush=True)
        print(f"[studio] restart: {'clean' if clean else 'NOT CLEAN'}: {cause}", flush=True)

    def retire(self) -> None:
        self.retiring = True
        print("[studio] retiring: the other web function is active", flush=True)
        _app()._stop_taking_requests()

    def restore(self) -> None:
        a = _app()
        t = time.time()
        os.makedirs(f"{a.STATE}/data", exist_ok=True)
        os.makedirs(f"{a.STATE}/work", exist_ok=True)
        # Restore even in off mode: reenabling save must not mirror an empty disk over the copy.
        a.data_vol.reload()
        self.boot["volume_reload_s"] = round(time.time() - t, 2)
        restored = {}
        n = self.persist.restore(f"{a.VOL}/kscope-items-v2", a.STATE, commit=a.data_vol.commit,
                                 still_mine=self.holds_lease, legacy=f"{a.VOL}/kscope", report=restored)
        self._last_good_at = time.time()    # the disk now equals the saved copy
        self.boot["restored_files"] = n
        self.boot["restore_warning"] = restored.get("warning")
        self.boot["restore_s"] = round(time.time() - t, 2)
        # A native restore already read the entire manifest, including the
        # restart notice's timestamp. A legacy migration writes a new one.
        self.boot["packed_files"] = restored.get("packed_files", 0)
        for key in ("restore_checks_s", "manifest_s", "manifest_read_s", "prepare_store_s", "path_check_s",
                    "unpack_s", "archive_bytes", "archive_read_s", "archive_wait_s", "archive_verify_s",
                    "archive_decode_s", "copy_files_s", "metadata_s"):
            if key in restored:
                self.boot[key] = restored[key]
        self.boot["saved_copy_newest"] = (restored["newest_mtime"] if "newest_mtime" in restored
                                           else self.persist.newest_mtime(f"{a.VOL}/kscope-items-v2"))
        self.write_notes()

    def write_notes(self) -> None:
        with self._notes_lock:             # one snapshot and publication at a time
            self._write_notes()

    def _write_notes(self) -> None:
        a = _app()
        rep = self.last_sync or {}
        facts = self._save_facts()
        notes = {"warnings": [w for w in (rep.get("refused") or rep.get("warning"),
                                          self.boot.get("restore_warning")) if w],
                 "restart": {"at": self.boot["t0"],
                             "saved_copy_newest": self.boot.get("saved_copy_newest"),
                             "restored_files": self.boot.get("restored_files")},
                 # Publish timestamps, not cached ages; the consumer derives age with its own clock.
                 "save": facts}
        from rsi_core import distribution
        from rsi_core.io import atomic_write_json
        if distribution.SOURCE_DISTRIBUTION and "door_s" in self.boot:
            from rsi_core.studio_start import report
            notes["studio_start"] = report(self.boot)
        try:
            os.makedirs(os.path.dirname(a.NOTES_FILE), exist_ok=True)
            atomic_write_json(a.NOTES_FILE, notes, fsync=False)   # rebuilt from memory, so never flushed
            self._notes_facts = facts             # published: the loop stops re-writing them
        except OSError as exc:
            print(f"[studio] notes: {exc}", flush=True)

    def mark_dirty(self) -> None:
        """Something changed: the next sync saves it (and its age counts)."""
        with self._dirty_lock:
            self._last_change_at = time.time()
            first = self._dirty_since is None
            if first:
                self._dirty_since = self._last_change_at
            self.dirty.set()
        if first or self._save_facts() != self._notes_facts:
            # Publish dirty state immediately so a hung save cannot leave status claiming nothing unsaved.
            self.write_notes()

    def _commit(self, final: bool) -> "str | None":
        """Commit the Volume: None, or why it failed (each try is counted)."""
        a = _app()
        delays = self.FINAL_RETRY_S if final else ()
        why = None
        for i in range(len(delays) + 1):
            if i:
                if self._closing and time.time() + delays[i - 1] - self._closing > self.FINAL_BUDGET_S:
                    break                             # the exit handler has 30 s in all
                time.sleep(delays[i - 1])
            if not self.holds_lease():
                return "The data lease is no longer fresh; the Volume commit was refused."
            try:
                a.data_vol.commit()
                return None
            except Exception as exc:               # noqa: BLE001 — reported and retried
                self._counts["commit_failures"] += 1
                why = f"{type(exc).__name__}: {exc}"[:300]
                print(f"[studio] Volume commit failed: {why}", flush=True)
        return why

    def _commit_snapshot(self, final: bool) -> "str | None":
        if not self.holds_lease():
            return "The lease heartbeat is late; the saved snapshot was kept."
        err = self._commit(final)
        if not err:
            if not self.holds_lease():
                return "The lease heartbeat is late; the previous snapshot was kept."
            try:
                if self.persist.finish_save(f"{_app().VOL}/kscope-items-v2"):
                    err = self._commit(final)
            except OSError as exc:
                err = f"the previous saved snapshot could not be retired: {exc}"
        return err

    def _not_good(self, why: str, now: float) -> None:
        """This sync left something unsaved: say why, try again after a backoff."""
        self._save_error = why
        if self._dirty_since is None:
            self._dirty_since = now
        # Backoff starts at attempt completion; a slow failure cannot consume its own delay.
        self._retry_at = time.time() + self.RETRY_BACKOFF_S[min(self._retries, len(self.RETRY_BACKOFF_S) - 1)]
        self._retries += 1

    def _pending_paths(self, s: "dict | None" = None) -> dict:
        """What is still unsaved, under ``s``: a save passes the settings it mirrored with, so an owner's change
        of mode or cap during its commit does not change what it reports as failed."""
        a = _app()
        s = self.settings if s is None else s
        return self.persist.pending(a.STATE, f"{a.VOL}/kscope-items-v2", s["persist_mode"],
                                    s["persist_cap_mb"] << 20, paths=True)["paths"]

    def _probe_unsaved(self, now: float) -> None:
        if now - self._probed_at < self.persist.MAX_INTERVAL_S:
            return
        self._probed_at = now
        try:
            paths = self._pending_paths()
        except OSError:
            return
        left = {**self._uncommitted, **paths}
        self._unsaved = {"files": len(left), "bytes": sum(left.values())}

    def _lease_refused(self, t0: float) -> dict:
        self.dirty.set()                          # try again after the next beat
        why = ("fenced: " + self.fenced if self.fenced
               else "the lease heartbeat is late; retrying")
        self._late_syncs += 1
        if self.fenced or self._late_syncs >= self.LATE_SYNCS_WARN:
            self._frozen = f"saving is stopped: {why}"
            self._counts["refused_syncs"] += 1
            self._probe_unsaved(t0)
            self.last_sync = {**(self.last_sync or {}), "refused": f"saving is stopped: {why}",
                              "changed": False}
        self.write_notes()
        return {"refused": why, "changed": False}

    def sync(self, final: bool = False) -> dict:
        """Save now (the loop, a settings change, the exit handler)."""
        try:
            return self._sync(final)
        except Exception as exc:
            self._not_good(f"the save failed: {type(exc).__name__}: {exc}"[:300], time.time())
            self.write_notes()
            raise

    def _sync(self, final: bool) -> dict:
        # Bound lock waits, including shutdown, so a stalled save cannot block final cleanup forever.
        wait = (max(0.1, self._closing + self.FINAL_LOCK_WAIT_S - time.time())
                if final and self._closing else self.SYNC_LOCK_WAIT_S)
        if not self.sync_lock.acquire(timeout=wait):
            run = self._save_running
            self.dirty.set()                      # tried again once the lock is free
            return {"refused": (f"a save running since {_app()._utc(run['since'])} ({run['phase']}) "
                                "still holds the save" if run else
                                "another save still holds the save"),
                    "changed": False, "lock_busy": True}
        try:
            return self._sync_locked(final)
        finally:
            self._save_running = None
            self.sync_lock.release()

    def _save_progress(self, phase: str, done: "int | None" = None,
                       total: "int | None" = None) -> None:
        run = self._save_running
        if run is not None:
            self._save_running = {**run, "phase": phase, "done": done, "total": total}

    def _sync_locked(self, final: bool) -> dict:
        if self.fenced or self.passive or (self.retired and not final) or (self._closing and not final):
            if self.fenced:
                self._frozen = "fenced: " + self.fenced
            return {"refused": "this container does not write the Volume", "changed": False}
        a = _app()
        t0 = time.time()
        self._save_running = {"since": t0, "phase": "selecting the files", "done": None,
                              "total": None, "final": final}
        self.dirty.clear()                    # a change from now on marks it again
        if not self.holds_lease():
            # Fence before touching the mount: Modal can publish mounted bytes without our commit.
            return self._lease_refused(t0)
        s = self.settings
        dst, cap = f"{a.VOL}/kscope-items-v2", s["persist_cap_mb"] << 20

        def should_stop() -> "str | None":
            # Background save stops between files; final save completes and commits the whole set.
            if not final and self._closing:
                return "the shutdown began (its final save does the rest)"
            return None

        def mirror() -> dict:
            return self.persist.mirror(a.STATE, dst, s["persist_mode"], cap, still_mine=self.holds_lease,
                                       should_stop=should_stop, progress=self._save_progress,
                                       defer_log=not final)

        def do_mirror() -> dict:
            result = mirror()
            # An edit overtook the copy. Its unpublished candidate is gone.
            # Reselect once while we still own the save. A carried deletion
            # must be committed first. Real I/O errors and repeated changes
            # take the usual visible retry path. Bound work during shutdown.
            if (not result.get("source_changed") or result["changed"] or final
                    or self._closing or self.fenced):
                return result
            # A build can publish several versions and a plan in one request.
            # Spending the only retry between those writes often loses it too.
            # Do not postpone the first save, or wait on a long-running job
            # past this attempt's budget. Never hold the dirty lock during I/O.
            deadline = t0 + self.persist.MAX_INTERVAL_S
            with self._mutations_drained:
                if self._active_mutations:
                    self._save_progress("waiting for the edit to finish")
                    self._mutations_drained.wait_for(
                        lambda: not self._active_mutations or self._closing or self.fenced,
                        timeout=min(self.EDIT_RETRY_WAIT_S, max(0, deadline - time.time())))
            if self._closing or self.fenced or time.time() >= deadline or not self.holds_lease():
                return result
            self._save_progress("saving the newer edit")
            result = mirror()
            result["source_retries"] = 1
            return result

        rep = do_mirror()
        if rep.pop("commit_only", False):
            err = self._commit_snapshot(final)
            if err:
                rep["commit_error"] = err
                rep["failed_paths"] = self._pending_paths(s)
            else:
                self._commit_pending = False
                self._uncommitted.clear()
                rep = do_mirror()
        self._uncommitted.update(rep.pop("written", None) or {})
        failed_paths = rep.pop("failed_paths", None) or {}
        sig = rep.pop("signature", None)
        if rep["changed"]:
            self._commit_pending = True       # on the mount: needs a commit, whatever follows
        if rep.pop("lease_stop", False):
            return self._lease_refused(t0)
        if rep.get("stopped"):
            # Never commit a stopped partial save.
            self.dirty.set()
            rep["at"] = time.time()
            return rep
        if self.settings_rev >= 0:
            if not self.holds_lease():
                return self._lease_refused(t0)
            self._save_progress("writing the settings copy")
            try:
                if self.write_settings_copy():
                    rep["changed"] = self._commit_pending = True
            except OSError as exc:            # the mount refuses writes: said, retried
                failed_paths[a.SETTINGS_COPY] = 0
                rep["failed"] = rep.get("failed", 0) + 1
                rep["failed_files"] = [*(rep.get("failed_files") or []),
                                       {"file": a.SETTINGS_COPY, "bytes": 0,
                                        "error": f"{type(exc).__name__}: {exc}"[:200]}]
        if self._commit_pending and not rep.get("commit_error"):
            if not self.holds_lease():
                return self._lease_refused(t0)
            t = time.time()
            self._save_progress("committing the Volume")
            err = self._commit_snapshot(final)
            if err:
                rep["commit_error"] = err
            else:
                self._commit_pending = False
                self._uncommitted.clear()
                rep["commit_s"] = round(time.time() - t, 2)
                if rep.get("snapshot_retry") and rep.get("failed"):
                    settings_failed = ({a.SETTINGS_COPY: failed_paths[a.SETTINGS_COPY]}
                                       if a.SETTINGS_COPY in failed_paths else {})
                    failed_paths = {**self._pending_paths(s), **settings_failed}
        if rep.get("failed"):
            self._counts["copy_failures"] += rep["failed"]
        self._late_syncs = 0
        refused = rep.get("refused")          # the hard maximum: nothing was copied
        self._frozen = refused
        if refused:
            self._counts["refused_syncs"] += 1
        if refused or rep.get("commit_error") or rep.get("failed"):
            named = ", ".join(f"{f['file']} ({f['error']})" for f in rep.get("failed_files") or [])
            why = "; ".join(w for w in (
                refused,
                rep.get("commit_error") and f"the Volume commit failed: {rep['commit_error']}",
                rep.get("failed") and f"{rep['failed']} file(s) not copied: {named}") if w)
            self._not_good(why, t0)
            if refused:
                self._probe_unsaved(t0)
            else:
                left = {**self._uncommitted, **failed_paths}
                self._unsaved = {"files": len(left), "bytes": sum(left.values())}
        else:
            self._last_good_at = t0
            self._synced_sig = sig
            with self._dirty_lock:       # a change marked meanwhile keeps an age
                self._dirty_since = t0 if self.dirty.is_set() else None
            self._save_error = self._retry_at = None
            self._retries = 0
            self._unsaved = {"files": 0, "bytes": 0}
            if rep.get("log_pending"):
                self.mark_dirty()
                self._probe_unsaved(t0)
        rep["at"] = time.time()
        self.last_sync = rep
        self.write_notes()
        return rep

    def _save_facts(self) -> dict:
        a = _app()
        mode = (self.settings or {}).get("persist_mode")
        run = self._save_running
        stalled = run is not None and time.time() - run["since"] > self.STALLED_AFTER_S
        if self.fenced:                     # set by holds_lease, maybe before any sync saw it
            state, reason = "frozen", "fenced: " + self.fenced
        elif self._frozen:
            state, reason = "frozen", self._frozen
        elif stalled:
            state, reason = "behind", (f"stalled: a save running since {a._utc(run['since'])} has "
                                       f"not finished ({run['phase']})")
        elif mode == "off":
            state, reason = "off", "saving is off (persist_mode)"
        elif self._retry_at is not None or (self._commit_pending and run is None):
            state, reason = "behind", self._save_error or "a save is waiting for its retry"
        else:
            # The first commit is pending until the Volume replies. Expose
            # commit_pending without announcing a failed save.
            state, reason = "saving", None
        return {"state": state, "last_good_at": self._last_good_at,
                "dirty_since": self._dirty_since if mode != "off" else None,
                "overdue_after_s": self.OVERDUE_S,
                "unsaved_files": self._unsaved["files"], "unsaved_bytes": self._unsaved["bytes"],
                "commit_pending": self._commit_pending, "reason": reason,
                "stalled_since": run["since"] if stalled else None,
                "counts": dict(self._counts)}

    def save_status(self, now: "float | None" = None) -> dict:
        a = _app()
        now = time.time() if now is None else now
        f = self._save_facts()
        run = self._save_running
        if run is not None:
            f["save_running"] = {"since": run["since"], "age_s": round(now - run["since"], 1),
                                 "phase": run["phase"], "done": run["done"], "total": run["total"],
                                 "final": run["final"]}
        if f["stalled_since"] is not None and run is not None:
            n = (f" ({run['done']} of {run['total']})" if run["total"] is not None
                 and run["done"] is not None else "")
            f["state"] = "stalled"
            f["reason"] = (f"a save started {a._ago(now - run['since'])} ago has not finished: "
                           f"{run['phase']}{n}")
        if (f["state"] == "saving" and f["dirty_since"] is not None
                and now - f["dirty_since"] > self.OVERDUE_S):
            f["state"] = "behind"
            f["reason"] = f"a change from {a._ago(now - f['dirty_since'])} ago is overdue for a save"
        f["last_good_age_s"] = (round(now - f["last_good_at"], 1)
                                if f["last_good_at"] is not None else None)
        retry_at = self._retry_at                # once: a sync may clear it meanwhile
        f["next_retry_s"] = round(max(0.0, retry_at - now), 1) if retry_at is not None else None
        f["line"] = a._save_line(f, now)
        return f

    def _save_loop(self) -> None:
        while not self.stop.wait(self.LOOP_POLL_S):
            if self.passive or self.retired or self.retiring:
                continue                # only the active container saves (shutdown does the last)
            try:
                self._save_tick(time.time())
            except Exception as exc:           # noqa: BLE001 — said by save_status; next tick
                print(f"[studio] save: {type(exc).__name__}: {exc}", flush=True)

    def _save_tick(self, now: float) -> None:
        a = _app()
        p = self.persist
        if now - self._looked_at > p.MAX_INTERVAL_S and not self.dirty.is_set():
            self._looked_at = now
            s = self.settings
            if (s["persist_mode"] != "off"
                    and p.signature(a.STATE, s["persist_mode"], s["persist_cap_mb"] << 20)
                    != self._synced_sig):
                self.mark_dirty()
        # A long build can finish well after its request started. Give the next
        # edit the same quiet window even when the previous save was hours ago.
        # A busy studio still saves from the age of the first outstanding edit.
        retry_at = self._retry_at
        with self._dirty_lock:
            quiet = now - max(self.last_activity, self._last_change_at)
            age = now - max(self._synced_at, self._dirty_since or 0.0)
            # A build can still be writing when another request falls quiet.
            # An overlap delays an idle save only until the normal deadline.
            idle = not self._active_mutations and quiet > p.IDLE_S
            due = self.dirty.is_set() and (idle or age >= p.MAX_INTERVAL_S)
        if retry_at is not None:
            due = now >= retry_at  # Failed saves keep their own retry schedule.
        if due:
            self._synced_at = now
            self.sync()
        if self._save_facts() != self._notes_facts:
            self.write_notes()
