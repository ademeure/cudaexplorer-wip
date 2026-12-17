"""Supervisor process orchestration, run command, and scratch-store smoke checks for the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import contextlib
import html
import json
import os
import re
import secrets as _secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
from pathlib import Path

import door_backup
import door_people

import hotupdate
import installer
from _kg_proc import Child
from _kg_common import (
    _kg, SERVE_PORT, VIEWER_PORT, KBOX_PORT, SEED_KERNELS, SEED_ARCH, SEEDED, SEED_FAILED, SEEDING, SERVE_SCHEMA,
    DOOR_MARK, LOGIN_HINT, GiB, OPERATOR_SIZES, SIGNUP_FREE_GIB, GROWTH_FREE_GIB, OPERATOR_PERSON_SETTINGS,
    PERSON_BUDGET_SETTINGS, PERSON_ISOLATION, ISOLATION_KEY, OPERATOR_PATHS, PAGE_ONLY_DROPS, OPERATOR_KBOX,
    KBOX_GPU_CONCURRENCY, KBOX_RESULTS_SHARE, KBOX_PEOPLE_LIVE, KBOX_PERSONS_GPU_CAP, KBOX_MAX_QUEUE, STAMP_KEYS,
    CONSOLE_ACTOR, DELETE_CONFIRM, DELETE_MAX, _LATE_WORDS, SMOKE_KERNEL, KBOX_CODE_COMMIT,
)

#: seconds between two looks of the supervisor's loop at whether tonight's scrub is due (nightly_scrub), and the most
#: scrubs it starts a UTC day (an update cutting one short makes it try again)
SCRUB_LOOK_S = 600
SCRUB_STARTS_A_DAY = 6


class Supervisor:
    """The children and the door, for the release at ``root``, with the store under ``data``."""
    gpu_name = "GPU"        # the GPU the preview names, as start_door read it (read_gpu_name)

    def __init__(self, root: Path, data: Path, logs: Path, ports: dict, cfg: dict,
                 operator_paths: "dict | None" = None,
                 door_dir: "Path | None" = None, people_read_only: bool = False,
                 kbox_tokens: "Path | None" = None, person_tokens: "Path | None" = None):
        """``operator_paths`` (OPERATOR_PATHS) are the serve's directories; None takes the launcher's
        own from its environment. The smoke passes none ({}), so a smoke never shares the live serve's,
        and likewise ``kbox_tokens``, the tokens file configure writes for KernelBox (else the
        install's SHARED_TOKENS), and ``person_tokens``, the persons' token file (else the install's
        PERSON_TOKENS), whose token the smoke makes its own."""
        self.root, self.data, self.logs, self.ports, self.cfg = root, data, logs, ports, cfg
        self.kbox_tokens = kbox_tokens or _kg().config_dir() / installer.SHARED_TOKENS
        self.person_tokens = person_tokens or _kg().config_dir() / installer.PERSON_TOKENS
        if installer.shared_personal_kbox(cfg):
            # An install from before the shared KernelBox (a hot update over "own") gets its persons'
            # token here, as configure gives one its bundle token, so it needs no reinstall. It goes in
            # a file of its own, never in the tokens file older releases read, so a release this one
            # gives way to (a rollback, or a failed update's restore) has nothing of it. One there
            # already that fails the checks is refused by configure, never replaced: the running serve
            # may hold it, and the installer's rerun makes a new one at its switch.
            try:
                installer.set_person_token(self.person_tokens, _kg().config_dir() / installer.KBOX_TOKENS,
                                           True, repair=False)
            except installer.Refused:
                pass
        _kg().prepare_home(logs)
        # the door's state: KG_HOME/door beside the logs; a smoke names the studio's own and reads
        # it without writing, so it checks the agents' owners against the people the start will see
        self.door_dir = door_dir or logs.parent / "door"
        self.door_read_only = people_read_only     # a smoke's door writes nothing there, not even film copies
        self._snapshotting = threading.Lock()      # one copy of the door's folder at a time (snapshot_door)
        self.scrubbing = None                      # tonight's `cudaexplorer scrub --repair`, while it runs (nightly_scrub)
        self.scrub_starts = ("", 0)                # (the UTC day, how many scrubs this supervisor started on it)
        self.snapshot_hours = door_backup.settings(cfg)[0]      # as the last copy read the setting
        self.people = _kg().load_people(self.door_dir, bool(cfg.get("page_only") or _kg().runs_personal(cfg)),
                                  read_only=people_read_only)
        self.door_id = _secrets.token_hex(8)
        self.stopping = threading.Event()
        self.reload_asked = threading.Event()        # SIGHUP: `cudaexplorer update` switched releases
        # configure() and revoke_agents(), so a revoke never lands between a reload's reading of the agents and its
        # handing them to the new children
        self.config_lock = threading.Lock()
        self.reloads = 0
        # a reload's new children and its count change together under it, and the status reads both under it, so
        # `people --load` never pairs one reload's children with another's count
        self.reload_mu = threading.Lock()
        # cmd_run's rewrite of the run record, after the door starts and after each reload (its count, the preview)
        self.rewrite_record = None
        self.preview_said = "off"                    # what the door shows visitors (show_preview), for the record
        self.serve_up = threading.Event()
        self.viewer_up = threading.Event()
        self.door = None
        self.console_actor = f"{CONSOLE_ACTOR}-{_secrets.token_hex(8)}"
        # kept on the instance, because configure() reruns at every reload and reads it there
        self.operator_paths = operator_paths
        self.limits = _kg().raised_limit_keys(cfg)
        self.last_settings = cfg            # install.json as the last read that could read it found it (read_settings)
        self.configure()

    def read_settings(self) -> dict:
        """install.json read afresh for configure, so a start or a reload takes `cudaexplorer people --memory-max` or
        `--isolation`. A file that is missing, or holds an empty object, leaves the last one read, at first the one the
        supervisor started with, and so does a file that cannot be read as an object, with a warning. So such a file
        neither drops a person isolation an earlier read required nor ends the supervisor."""
        try:
            current = _kg().settings()
            if not isinstance(current, dict):
                raise TypeError(f"install.json holds {type(current).__name__}, not an object")
        except (OSError, ValueError, TypeError, RecursionError) as e:
            _kg().say(f"WARNING: install.json cannot be read ({type(e).__name__}: {e}), so the people's memory cap and "
                      "person isolation stay as the last one read set them")
            return self.last_settings
        if current:
            self.last_settings = current
        return self.last_settings

    def take_limits(self) -> None:
        """Reads the owner's raised limits afresh from install.json, for the children the next configure
        makes, so a reload takes a hand edit. A key the file no longer names is back at its default,
        never at the value the supervisor started with, and so is every key of a file that is missing
        or cannot be read as an object: the read fails closed, with a warning. It refuses no reload and
        ends no supervisor, so a reload does with such a file what it did before these limits."""
        try:
            self.limits = _kg().raised_limit_keys(_kg().settings())
        except (OSError, ValueError, TypeError, RecursionError) as e:
            self.limits = {}
            _kg().say(f"WARNING: install.json cannot be read ({type(e).__name__}: {e}), so no raised limit is applied")

    def configure(self) -> None:
        """The children, each with its environment, from the release ``root`` names now: at start,
        and again at each reload, so a hot update's release (and its stamps) reaches every child."""
        with self.config_lock:
            try:
                self._configure()
            except installer.Refused as exc:
                print(f"cudaexplorer: {_kg().refusal_text(exc)}, so nothing was started", file=sys.stderr, flush=True)
                raise SystemExit(_kg().EX_CONFIG) from None

    def _configure(self) -> None:
        root, ports, cfg, logs, data = self.root, self.ports, self.cfg, self.logs, self.data
        # the releases the children run from now on, which the supervisor's record names (supervisor_releases);
        # start_child adds the one a child restarted after a switch runs
        self.serving = {root.resolve().name}
        self.env = _kg().child_env(root, cfg, ports=ports)
        self.secrets = _kg().read_secrets()
        self.secrets["agents"], why = _kg().without_person_agents(self.secrets["agents"])
        if why:
            _kg().say(f"WARNING: {why}")
        py = str(root / "venv/bin/python")
        r = root / "repo"
        serve_env = dict(self.env, KSCOPE_ACTOR_KEY=self.secrets["actor_key"],
                         KSCOPE_ACTOR_TOKENS_JSON=json.dumps({"agents": self.secrets["agents"]}),
                         # the serve answers only what the door signed or an agent's listed token
                         KSCOPE_REQUIRE_PRINCIPAL="1",
                         # the KernelBox bundle's path secret, which the door also passes
                         KSCOPE_KBOX_BUNDLE_TOKEN_FILE=str(_kg().config_dir() / installer.BUNDLE_TOKEN_FILE))
        # an install from before the secret gets one here, so a hot update needs no reinstall
        self.bundle_token = installer.bundle_token(_kg().config_dir())
        if self.door is not None:          # a reload keeps the door, so it takes a re-minted secret
            self.door.RequestHandlerClass.bundle_token = self.bundle_token
        serve_env.pop("KSCOPE_LOCAL_ACTOR", None)
        # it is the owner's box: the owner's turns, and their agents', weigh 3 to anyone else's 1
        serve_env["KSCOPE_ADMINS"] = "owner"
        # the owner console's delete of kernels, on a page-only studio too (Supervisor.delete_kernels)
        serve_env["KSCOPE_OWNER_CONSOLE_ACTOR"] = self.console_actor
        if cfg.get("page_only"):
            # a studio several people share (installer --page-only): the page's own requests only
            serve_env.update(KSCOPE_PUBLIC="1", KSCOPE_MCP="0")
        sizes, why = _kg().box_sizes({k: os.environ.get(k, "").strip() for k in OPERATOR_SIZES})
        serve_env.update(sizes)
        # the operator's settings for signed people, which child_env drops like every KSCOPE_ name
        for name in OPERATOR_PERSON_SETTINGS:
            value = os.environ.get(name, "").strip()
            if value and name in PERSON_BUDGET_SETTINGS and not _kg().whole_number(value):
                _kg().say(f"WARNING: {name}={value!r} is not a whole number, so the serve keeps its default")
            elif value and name == "KSCOPE_PERSON_REQUEST_RATE" and not _kg().request_rate(value):
                _kg().say(f"WARNING: {name}={value!r} is not RATE,BURST (at least 0.01 requests a second, then a whole "
                    f"bucket size from 1 to 1000000, such as 20,150) or 0, so the front keeps its own default")
            elif value:
                serve_env[name] = value
        current = self.read_settings()
        # whether people's serves must be isolated: install.json's require_person_isolation or the environment's
        # switch, which the record names and `cudaexplorer status` prints (person_isolation)
        sent, self.person_isolation, line = _kg().person_isolation(
            os.environ.get(PERSON_ISOLATION, "").strip(), current.get(ISOLATION_KEY) is True)
        if sent is not None:
            serve_env[PERSON_ISOLATION] = sent
        # a KBOX_WORKER_CONFINE word that a studio whose people run kernels leaves out, whose WARNING the record
        # names and `cudaexplorer status` repeats (worker_confine), so the owner learns why GPU runs stay refused: on a
        # studio that starts a KernelBox, and only when a word was given
        _confine, confine_said = _kg().worker_confine_setting(cfg, os.environ)
        self.worker_confine = (confine_said[0] if not cfg.get("cpu_only") and confine_said
                               and confine_said[0].startswith("WARNING") else None)
        # the line of a KBOX_WORKER_PAGEABLE_ACCESS=allow in effect, or of one a page-only studio leaves out, which the
        # record names and `cudaexplorer status` repeats (host_memory), so the owner sees that it holds: on a studio that
        # starts a KernelBox
        _memory, memory_said = _kg().host_memory_setting(cfg, os.environ)
        self.host_memory = memory_said[0] if not cfg.get("cpu_only") and memory_said else None
        if not _kg().runs_personal(cfg):
            self.person_isolation = None          # no personal front, so the switch decides nothing
        else:
            if current.get(ISOLATION_KEY, False) is not False and current.get(ISOLATION_KEY) is not True:
                _kg().say(f"WARNING: install.json's {ISOLATION_KEY} is {current[ISOLATION_KEY]!r}, which is not true, "
                          "so it requires nothing: `cudaexplorer people --isolation required` writes it")
            _kg().say(line)
        # the free disk under which a person's serve stores nothing new (KernelScope's
        # serve/usage.py:disk_low_refusal): install.json's growth_free_gib, 5 GiB unless set, 0 for no floor
        import frontdoor
        serve_env["KSCOPE_GROWTH_FREE_GIB"] = str(frontdoor.free_gib(cfg.get("growth_free_gib"), GROWTH_FREE_GIB))
        # People who seem to be one person share a data limit only when the owner turned that on (# KernelScope's serve/likely.py): install.json's "likely_pooling": true, or the launcher's
        # KSCOPE_LIKELY_POOL=1. Off by default, so no person is ever linked to another.
        if os.environ.get("KSCOPE_LIKELY_POOL", "").strip() == "1" or cfg.get("likely_pooling") is True:
            serve_env["KSCOPE_LIKELY_POOL"] = "1"
        # all persons together (cudaexplorer people --memory-max keeps it in install.json); the environment wins
        people_max = (os.environ.get("KSCOPE_PEOPLE_MEM_MAX", "").strip()
                      or str(current.get("people_memory_max") or ""))
        if people_max:
            serve_env["KSCOPE_PEOPLE_MEM_MAX"] = people_max
        _kg().say(f"sizing the serve: {why}")
        operator_paths = self.operator_paths
        if operator_paths is None:
            operator_paths = {k: os.environ[k].strip() for k in OPERATOR_PATHS
                              if os.environ.get(k, "").strip()}
        serve_env.update({k: v for k, v in operator_paths.items() if k in OPERATOR_PATHS and v})
        if cfg.get("own_gpu") == "off":
            # no Your Modal GPU (installer --own-gpu off): the serve relays nobody's and serves no bundle
            serve_env.pop("KSCOPE_KBOX_BUNDLE_DIR", None)
            serve_env["KSCOPE_OWN_GPU"] = "off"
        if cfg.get("page_only"):
            for k in PAGE_ONLY_DROPS:
                if serve_env.pop(k, None):
                    _kg().say(f"WARNING: {k} is not given to a page-only studio's serve, whose every signed person "
                        "would read under it")
        # the limits the owner raised by hand in install.json, as the start or the last reload read them
        # (take_limits). The studio stays the kind this supervisor started as
        kbox_limits, serve_limits, faults = _kg().operator_limits({**self.limits, "page_only": cfg.get("page_only")})
        for why in faults:
            _kg().say(f"WARNING: {why}")
        serve_env.update(serve_limits)
        if not cfg.get("cpu_only"):
            serve_env["KBOX_MCP_TOKEN"] = _kg().kbox_token("kscope-admin")
            if _kg().kbox_token_flag("kscope-admin", "subclients"):
                # the serve's own calls go as the token itself, which reaches every user's jobs,
                # and each user's as a sub-client of it (serve/op_worker.py:_op_client)
                serve_env.update(KBOX_MCP_CLIENT_ID="kscope-admin", KSCOPE_KBOX_TOKEN_NAME="kscope-admin")
            # guests' GPU work goes to this install's own KernelBox, each person's under a credential the
            # front makes from the persons' token, or to the KernelBox install.json names
            #
            serve_env.update(_kg().personal_kbox_env(cfg, ports, self.person_tokens))
        argv = [py, "-m", "lineinfo_split.cli", "serve", "--host", "127.0.0.1",
                "--port", str(ports["serve"]), "--data", str(data / "data"), "--workdir", str(data / "work")]
        arch = _kg().serve_arch(cfg)
        if arch:
            argv += ["--arch", arch]
        if cfg.get("cpu_only"):
            argv.append("--cpu-only")
        argv += ["--people", str(data / "people")]
        if _kg().runs_personal(cfg):
            argv += ["--retention", "personal"]
        if _kg().previews_build(cfg):
            argv.append("--preview-builds")
        if _kg().shares_links(cfg):
            argv.append("--share-links")
        cap, ceiling, why = _kg().viewer_memory(os.environ, r)
        scope = _kg().child_scope(cap) if cap else None
        _kg().say("the SASS ISA Viewer: no memory cap (KG_VIEWER_MEM_MAX is 0)" if not cap else
            f"the SASS ISA Viewer: {ceiling / 2**30:.1f} GiB of its own under a cap of {cap / 2**30:.1f} GiB ({why}), "
            + ("in a scope with that MemoryMax" if scope else
               "with no scope of its own (not a systemd service here), so only its own ceiling holds it"))
        viewer_env = dict(self.env)
        own = r / "sass-isa/schemas" / (arch or "") / "schema.json"
        if arch and own.is_file():
            # the box's arch is the one it boots with; every other loads when a request names it
            viewer_env["SASS_ISA_SCHEMA"] = str(own)
        if cfg.get("page_only"):
            # a studio several people share: the viewer starts no nvdisasm run and no Followed-by
            # search, which would take the CPUs everyone's work needs (viewer/docs/SERVER.md)
            viewer_env["VIEWER_SHARED"] = "1"
        if cfg.get("preview") == "public":
            viewer_env["VIEWER_PUBLIC"] = "1"
        # Pin the paths to this release even if current moves while a helper is asleep.
        release = root.resolve()
        members = installer.corpus_arches(hotupdate.record(release))
        explicit = bool(members) or viewer_env.get("VIEWER_PUBLIC", "").strip() == "1"
        if explicit:
            for key in ("CORPUS_INDEX", "CORPUS_INDEXES", "CORPUS_INDEX_BIN", "SRC_CORPUS_INDEX",
                        "SRC_CORPUS_INDEXES", "VIEWER_CORPUS_ROOT"):
                viewer_env.pop(key, None)
        if members:
            for key in ("VIEWER_CORPUS", "VIEWER_CORPUS_EXPECTED", "VIEWER_WITNESSES", "VIEWER_WITNESSES_MAP"):
                viewer_env.pop(key, None)
            if os.pathsep in str(release):
                raise installer.Refused(f"the viewer cannot name the corpus members under {release} in CORPUS_INDEXES")
            paths = [release / "corpus" / a for a in members]
            for path in paths:
                if path.is_symlink() or not path.is_dir() or path.resolve() != path:
                    raise installer.Refused(f"the corpus member {path} must be a directory inside the release "
                                            "without symlinks")
            viewer_env["CORPUS_INDEXES"] = os.pathsep.join(map(str, paths))
            viewer_env["CORPUS_INDEX_BIN"] = str(release / "bin/corpus-index")
        self.children = [
            _kg().Child("viewer", [*(scope or []), py, "serve.py", "--corpus", "explicit" if explicit else "auto",
                             "--corpus-expected", "1" if members else "0",
                             "--host", "127.0.0.1", "--port", str(ports["viewer"]),
                             "--memory-max", str(ceiling)],
                  r / "sass-isa/viewer", viewer_env, logs / "viewer.log"),
            _kg().Child("serve", argv, r / "studio/kernelscope", serve_env, logs / "serve.log"),
        ]
        if cfg.get("cpu_only"):
            return
        # its tokens: the install's own plus the persons' token, which personal_kbox_env checked, in a
        # file only this KernelBox reads, made again at each start and reload
        installer.write_shared_tokens(self.kbox_tokens, _kg().config_dir() / installer.KBOX_TOKENS,
                                      self.person_tokens if installer.shared_personal_kbox(cfg) else None)
        # One GPU, one queue, for the owner and every person
        #. Storeless, so it
        # keeps no task, artifact or persistence store, stages nothing, and sends NCU reports and
        # power series back in the reply; its hashed compile caches stay.
        kbox_cap, kbox_why = _kg().kbox_memory(os.environ, cfg)
        kbox_scope = _kg().child_scope(kbox_cap) if kbox_cap else None
        _kg().say("KernelBox: no memory cap (KG_KBOX_MEM_MAX is 0)" if not kbox_cap else
            f"KernelBox: a memory cap of {kbox_cap / 2**30:.1f} GiB ({kbox_why}), "
            + ("in a scope with that MemoryMax" if kbox_scope else
               "with no scope of its own (not a systemd service here), so nothing holds it to that"))
        self.children.append(_kg().Child(
            "kbox", [*(kbox_scope or []), py, "-m", "kernelbox.mcp", "--gpu-backend", "local",
                     "--transport", "streamable-http",
                     "--host", "127.0.0.1", "--gpu-concurrency", str(KBOX_GPU_CONCURRENCY),
                     "--port", str(ports["kbox"]), "--tokens-file", str(self.kbox_tokens), "--storeless"],
            r / "studio/kernelbox", self.kbox_env(kbox_cap, kbox_limits), logs / "kbox.log"))

    def reload(self) -> None:
        """Every child stopped and started again from the release ``current`` names now, while the
        door stays up: a request that comes meanwhile waits for its backend (frontdoor.py
        BACKEND_START_WAIT_S) instead of failing. `cudaexplorer update` asks for it (SIGHUP) when its
        change leaves this process's own code alone (hotupdate.supervisor_touched)."""
        # the start's own checks first, so a reload they refuse leaves every child running
        try:
            # configure() refuses the guests' KernelBox's settings only after every child stopped
            _kg().personal_kbox_env(self.cfg, self.ports, self.person_tokens,
                              then="the reload is refused, and every child keeps running as it was")
        except SystemExit:
            return
        _kg().say("reloading every child from the current release")
        self.serve_up.clear()
        self.viewer_up.clear()
        old = self.children
        for c in old:
            if c.group_alive():
                c.signal(signal.SIGTERM)
        end = _kg().time.monotonic() + _kg().STOP_WAIT_S
        for c in old:
            c.wait_gone(end)
        for c in old:
            if c.group_alive():
                c.signal(signal.SIGKILL)
                c.wait_gone(_kg().time.monotonic() + 5)
        if _kg()._SUBREAPER:
            # what left the children's groups (op workers that called setsid) runs the old code too;
            # as the subreaper, everything still under this process is theirs (the door is a thread)
            _kg().kill_descendants()
        with self.reload_mu:
            self.take_limits()
            self.configure()
            self.reloads += 1
        if self.door is not None:
            self.show_preview()                # never an older snapshot against the new release's page
        self.tick(_kg().time.monotonic())           # each new child's first start
        if self.rewrite_record is not None:
            self.rewrite_record()

    def kbox_env(self, cap: int = 0, raised: "dict | None" = None) -> dict:
        """The environment of the KernelBox child, from the children's. It names no store and no file
        root (KBOX_ONE_OFF_FILE_ROOT), because a storeless KernelBox stages nothing, and an older
        install's task store, KG_HOME/data/kscope/kbox-tasks, is left as it was for a rollback. Under
        a memory ``cap`` the finished results it keeps for their callers get a budget of a quarter of
        it (KBOX_RESULTS_SHARE). Past it a result larger than the whole budget is dropped first, then
        the oldest, so one person's large result never costs everyone else theirs. ``raised`` is the
        owner's raised limits as KernelBox's settings (operator_limits)."""
        # one token serves every user, each a sub-client, and these caps count them together: the
        # batch cap (8 by default), the GPU jobs running or waiting (KBOX_PERSONS_GPU_CAP; 4 by
        # default) and the queue's depth (KBOX_MAX_QUEUE; 20 by default), while KernelBox's share per
        # person (KBOX_MCP_PERSON_GPU_CAP, which an operator may set: OPERATOR_KBOX) bounds each one
        operator, fault = _kg().operator_kbox(os.environ)
        if fault:
            _kg().say(f"KernelBox: {fault}")
        # the operator's undated switch as install.sh recorded it, never this process's environment, which differs
        # between a systemd user service and a background process (installer.undated_choice)
        if self.cfg.get(installer.UNDATED_KEY) is True:
            operator[installer.UNDATED_ENV] = "1"
        limits, faults = _kg().person_limits(os.environ)
        phase, phase_faults = _kg().phase_cap(self.cfg, os.environ)
        host_memory, host_memory_said = _kg().host_memory_setting(self.cfg, os.environ)
        confine, confine_said = _kg().worker_confine_setting(self.cfg, os.environ)
        for why in faults + phase_faults + host_memory_said + confine_said:
            _kg().say(why)
        return dict(self.env, KBOX_MCP_BATCH_PER_AGENT_CAP="32",
                    KBOX_MCP_GPU_PER_AGENT_CAP=str(KBOX_PERSONS_GPU_CAP),
                    KBOX_MCP_MAX_QUEUE=str(KBOX_MAX_QUEUE),
                    KBOX_MCP_SUBCLIENT_MAX=str(KBOX_PEOPLE_LIVE),
                    **({"KBOX_MCP_BATCH_RESULT_MAX_BYTES": str(cap // KBOX_RESULTS_SHARE)} if cap else {}),
                    SASS_ORACLE_CACHE_DIR=str(_kg().home() / "cache/sass-oracle"), **_kg().kbox_fair_env(),
                    **operator, **limits, **phase, **host_memory, **confine, **(raised or {}))

    def seed(self) -> None:
        """The example kernels, the tutorials with their recordings, and the lessons and case
        studies, as the hosted studio's image bakes them (app.py _seed_bake_command,
        _tutorial_bake_command). It runs until a
        seed finishes (the store's .seeded): a store a seed began holds something already, so
        the tutorials then go in through `offer`, which installs only what it lacks. An install
        made with --course-sources-only (install.json's course_sources_only) passes
        --sources-only to the tutorial step, so its tutorials come as sources and builds with no
        recording, as the lessons always do; the store's offered record keeps that for every
        later offer. The option turned on for a store seeded already reaches it too: the
        tutorial offer runs once with --sources-only (_sources_only_offer).

        Either one blocks the loop that takes a reload, so while it runs the store's SEEDING names
        this supervisor, and `cudaexplorer update` restarts instead (an earlier try's SEED_FAILED stays
        until one succeeds, so it cannot say this)."""
        data = self.data
        seeded = (data / SEEDED).is_file()
        new = not seeded and _kg().fresh(data)          # before the mark, which is a file in the store
        installer.private_dir(data)
        (data / SEEDING).write_text(json.dumps({"pid": os.getpid()}) + "\n")
        try:
            self._sources_only_offer() if seeded else self._seed(new)
        finally:
            (data / SEEDING).unlink(missing_ok=True)

    def _seed(self, new: bool) -> None:
        data = self.data
        _kg().say("adding the example kernels, the tutorials and the lessons to the store (once, a few minutes)"
            + ("; the tutorials as sources only, with no recordings" if self.cfg.get("course_sources_only")
               else ""))
        # a GPU install seeds for its own GPU, so the tutorials and lessons it shows run there; a
        # cpu-only one (and an older install.json that names no arch) for sm_90a, as hosted does
        arch = _kg().serve_arch(self.cfg) or SEED_ARCH
        steps = []
        examples = [k for k in SEED_KERNELS if not (data / "data" / f"{k}.json").is_file()]
        if examples:
            steps.append(("the example kernels", [
                "lineinfo_split.cli", "pipeline", *(f"tests/kernels/{k}.cu" for k in examples),
                "--arch", arch, "--out", str(data / "data"), "--workdir", str(data / "work")]))
        sources_only = ["--sources-only"] if self.cfg.get("course_sources_only") else []
        if new:
            steps.append(("the tutorials", ["lineinfo_split.tutorial", "bake",
                                            "--out", str(data), "--arch", arch, *sources_only]))
        else:
            steps.append(("the tutorials", ["lineinfo_split.tutorial", "offer",
                                            "--data", str(data / "data"), "--work", str(data / "work"),
                                            "--arch", arch, *sources_only]))
        # the lessons and case studies (a project the store already holds is kept)
        steps.append(("the lessons", ["lineinfo_split.cli", "presets", "install",
                                      "--data", str(data / "data"), "--workdir", str(data / "work"),
                                      "--arch", arch]))
        with self._seed_log() as out:
            for what, args in steps:
                r = self._kscope_step(args, stdout=out, stderr=subprocess.STDOUT)
                if r.returncode:
                    (data / SEED_FAILED).write_text(json.dumps({
                        "step": what, "code": r.returncode,
                        "at": _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime())}) + "\n")
                    _kg().say(f"the seed failed: {what} exited {r.returncode} (see {self.logs / 'seed.log'}). "
                        "The studio starts without them, and the next start tries again")
                    return
        (data / SEED_FAILED).unlink(missing_ok=True)
        (data / SEEDED).write_text(json.dumps({"at": _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime()),
                                               "release": self.root.resolve().name}) + "\n")

    def _kscope_step(self, args: list, **kw) -> subprocess.CompletedProcess:
        """``python -m <args>`` by the release's own Python in its kernelscope directory, with no
        KernelBox URL, because nothing the seed runs reaches a GPU."""
        env = dict(self.env)
        env.pop("KBOX_MCP_URL", None)
        return subprocess.run([str(self.root / "venv/bin/python"), "-m", *args],
                              cwd=self.root / "repo/studio/kernelscope", env=env, **kw)

    def _seed_log(self):
        """logs/seed.log opened to append (mode 600), where every seed step writes."""
        return os.fdopen(os.open(self.logs / "seed.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a")

    def _store_sources_only(self) -> bool:
        """The store's tutorial record (lineinfo_split.tutorial_bundle.read_offered) says
        sources_only already. The release's own reader reads it, because the item store keeps it
        in its database rather than in a file. A record it cannot read counts as not yet, and the
        reader's words go to seed.log."""
        r = self._kscope_step(["lineinfo_split.tutorial", "offered", "--data", str(self.data / "data")],
                              capture_output=True, text=True)
        if r.returncode:
            with self._seed_log() as out:
                out.write(f"cudaexplorer: `tutorial offered` exited {r.returncode}: {r.stderr.strip()}\n")
            return False
        try:
            rec = json.loads(r.stdout)
        except ValueError:
            return False
        return isinstance(rec, dict) and rec.get("sources_only") is True

    def _sources_only_offer(self) -> None:
        """A seeded store whose install turned --course-sources-only on later: run the tutorial
        offer with --sources-only once, which records it in the store, so no later offer (the
        serve's tutorial_offer, which installs a new release's tutorials) seeds a recording
        there. Recordings the store holds already stay. A failure is logged and tried again at
        the next start."""
        if not self.cfg.get("course_sources_only") or self._store_sources_only():
            return
        data = self.data
        with self._seed_log() as out:
            r = self._kscope_step(["lineinfo_split.tutorial", "offer", "--data", str(data / "data"),
                                   "--work", str(data / "work"), "--arch", _kg().serve_arch(self.cfg) or SEED_ARCH,
                                   "--sources-only"], stdout=subprocess.PIPE, stderr=out, text=True)
            out.write(r.stdout or "")
        try:
            rep = json.loads(r.stdout) if r.returncode == 0 else None
        except ValueError:
            rep = None
        # An offer that runs to its end records the policy in the store. One that refuses (a state
        # it cannot read) records nothing and says so in its report.
        if isinstance(rep, dict) and rep.get("sources_only") is True and not rep.get("refused"):
            _kg().say("the store's tutorials are sources only from now on (recordings it holds stay)")
        else:
            _kg().say(f"recording the store's tutorials as sources only failed (exit {r.returncode}, see "
                f"{self.logs / 'seed.log'}); the next start tries again")

    def hooks(self):
        import frontdoor
        sup = self

        class H(frontdoor.Hooks):
            erases_people = _kg().runs_personal(sup.cfg)      # a serve with a workspace per person (door_erase.py)

            def backend_ready(self, backend, wait_s):
                ev = sup.viewer_up if backend == frontdoor.VIEWER else sup.serve_up
                return ev.wait(wait_s)

            def backend_is_ours(self, sock):
                # viewer_up and serve_up stay set until tick() sees their child gone, so each connection's other end
                # must be this user's, or another user's program that took the port then would get the request and
                # its owner signature
                return _kg().peer_uid(sock) == os.getuid()

            def status(self):
                # which supervisor (its door_id, new at each start) and how many times it made every child anew,
                # which `people --load` tells a child's restarts from new children by
                with sup.reload_mu:
                    children, reloads = list(sup.children), sup.reloads
                return {"children": {c.name: {"up": c.alive(), "starts": c.starts} for c in children},
                        "supervisor": sup.door_id, "reloads": reloads}

            def delete_kernels(self, body):
                return sup.delete_kernels(body)

            def starting_kernels(self, body):
                return sup.starting_kernels(body)

            def remove_person_workspace(self, person, erase=None):
                return sup.remove_person_workspace(person, erase)

            def person_homes(self):
                return sup.person_homes()

            def prepare_person(self, person):
                return sup.prepare_person(person)

            def person_workspaces(self, body):
                return sup.person_workspaces(body)

            def revoke_agents(self, person):
                return sup.revoke_agents(person)
        return H()

    def remove_person_workspace(self, person: str, erase: "str | None" = None) -> dict:
        """Remove one personal workspace through the serve's own admin operation, and with ``erase`` ("reset",
        "delete" or "expire") every mark the serve keeps of it too; after a delete or expire the serve refuses the id,
        and an expire keeps the account's share links alive for their 7 days detached from the person
        (people.py:PersonalFront.remove)."""
        if erase == "delete":
            body = {"erase": person, "deleted": True}
        elif erase == "expire":
            body = {"erase": person, "deleted": True, "keep_links": True}
        elif erase:
            body = {"erase": person}
        else:
            body = {"remove": person}
        code, out = self._console_call("workspaces", body)
        if code == 404 and out.get("code") == "unknown_workspace":
            return {"ok": True, "removed": person, "already_absent": True}
        if code != 200 or not out.get("ok"):
            raise door_people.PeopleRefusal(out.get("code") or "workspace_unavailable",
                                           out.get("error") or "the workspace could not be removed",
                                           code if code >= 400 else 503)
        return out

    def revoke_agents(self, person: str) -> "list[str]":
        """Remove the agent tokens owned by ``guest-<person>`` from studio.json and from the environment the serve
        starts with (the door drops them from its own table, door_erase.py), and return their ids, [] when there
        were none. An agent reaches a person's workspace only through the door, so the running serve's copy (on
        loopback only) goes at its next start, without a reload that would stop every other person's work. The
        door runs one revoke at a time (door_erase.py:Erasing._settings)."""
        with self.config_lock:
            path = _kg().config_dir() / "studio.json"
            s = json.loads(path.read_text())
            gone = sorted(aid for aid, pid in _kg().guest_owned_agents(s["agents"]).items() if pid == person)
            if not gone:
                return []
            s["agents"] = {aid: rec for aid, rec in s["agents"].items() if aid not in gone}
            installer.write_private(path, json.dumps(s, indent=1) + "\n")
            self.secrets["agents"], _ = _kg().without_person_agents(s["agents"])
            for c in self.children:
                if "KSCOPE_ACTOR_TOKENS_JSON" in c.env:
                    c.env["KSCOPE_ACTOR_TOKENS_JSON"] = json.dumps({"agents": self.secrets["agents"]})
            return gone

    def person_homes(self) -> "list[str] | None":
        """The person ids the serve keeps a workspace for, or None when it cannot say now."""
        code, out = self._console_call("workspaces", {})
        rows = out.get("workspaces") if code == 200 and out.get("ok") else None
        return [r["person"] for r in rows if isinstance(r, dict) and isinstance(r.get("person"), str)] \
            if isinstance(rows, list) else None

    def prepare_person(self, person: str) -> None:
        """Have the serve build a new person's starting kernels now (its ``workspaces {prepare}``),
        so the invite link opens on built kernels. The serve queues people one at a time."""
        code, out = self._console_call("workspaces", {"prepare": person}, timeout=60)
        if code != 200 or not out.get("ok"):
            raise RuntimeError(out.get("error") or f"HTTP {code}")

    def person_workspaces(self, body: dict) -> dict:
        code, out = self._console_call("workspaces", body)
        return out if code else dict(out, ok=False)

    def delete_kernels(self, body: dict) -> dict:
        """The owner console's delete of the kernels ``body["names"]`` names, exactly, each through
        the serve's artifact_delete. ``dry_run`` lists what would go, with each kernel's
        fingerprint. A delete needs ``"confirm": DELETE_CONFIRM`` and ``"fingerprints"``, the dry
        run's fingerprint of every name, which the serve must still match: so what goes is what
        the owner reviewed, and a kernel rebuilt or made again since is kept. Each delete is a
        journal line naming it as an owner action. The door's console API calls it for the owner
        alone (frontdoor.py:Door._api)."""
        unknown = sorted(set(body) - {"names", "dry_run", "confirm", "fingerprints"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}: names, dry_run, confirm, fingerprints")
        names, dry = body.get("names"), body.get("dry_run", False)
        if (not isinstance(names, list) or not 1 <= len(names) <= DELETE_MAX
                or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names)):
            raise ValueError(f"names is a list of 1 to {DELETE_MAX} different kernel names")
        if not isinstance(dry, bool):
            raise ValueError("dry_run is true or false")
        prints = body.get("fingerprints", {})
        if not dry:
            if body.get("confirm") != DELETE_CONFIRM:
                raise ValueError(f'a delete needs "confirm": "{DELETE_CONFIRM}" (or "dry_run": true)')
            if (not isinstance(prints, dict) or set(prints) != set(names)
                    or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
                               for v in prints.values())):
                raise ValueError("a delete names every kernel's fingerprint from a dry run "
                                 '("fingerprints": {name: fingerprint}), and only those kernels')
        results = []
        for name in names:
            if dry:
                code, plan = self._console_call("artifact_delete", {"name": name, "dry_run": True})
                fingerprint = (plan.get("would_delete") or {}).get("fingerprint")
                if code == 200 and plan.get("ok") and isinstance(fingerprint, str):
                    results.append({"name": name, "ok": True, "fingerprint": fingerprint,
                                    "would_delete": plan.get("would_delete")})
                else:
                    results.append({"name": name, "ok": False, "code": plan.get("code") or f"http_{code}",
                                    "error": plan.get("error") or ""})
                continue
            code, out = self._console_call("artifact_delete", {"name": name,
                                                               "expect_fingerprint": prints[name]})
            failed = out.get("failed") if isinstance(out.get("failed"), list) else []
            if code == 200 and out.get("ok") is True and not failed:
                _kg().say(f"owner action: deleted kernel {name}")
                results.append({"name": name, "ok": True})
            elif code == 200 and out.get("ok") is True:
                _kg().say(f"owner action: deleted kernel {name}, but {len(failed)} of its files stay")
                results.append({"name": name, "ok": False, "code": "partly_deleted",
                                "error": f"the kernel is gone, but {len(failed)} of its files were "
                                         "not removed: " + "; ".join(str(f) for f in failed[:5]),
                                "failed": failed})
            else:
                _kg().say(f"owner action: kernel {name} not deleted ({out.get('code') or f'HTTP {code}'})")
                results.append({"name": name, "ok": False, "code": out.get("code") or f"http_{code}",
                                "error": out.get("error") or ""})
        if not dry:
            _kg().say(f"owner action: delete-kernels deleted {sum(r['ok'] for r in results)} of "
                f"{len(names)} named kernels")
        return {"ok": True, "dry_run": dry, "results": results}

    def starting_kernels(self, body: dict) -> dict:
        """The owner console's install of starting kernels into the shared workspace (``cudaexplorer
        starting-kernels``): the serve's ``tutorial_offer {starting: true}``, with ``only`` and ``arch``
        when given, which builds each one the workspace lacks and keeps every kernel it holds. It goes
        as the console, because a page-only studio's serve answers no other caller for it."""
        if set(body) - {"only", "arch"}:
            raise ValueError("starting-kernels takes only and arch")
        # the op's child may run 1800 s after it queues behind the lanes it holds
        code, out = self._console_call("tutorial_offer", {"starting": True, **body}, timeout=3600,
                                       late="the install may still finish; `cudaexplorer delete-kernels --list "
                                            "demo_` shows the kernels it has made")
        return out if code == 200 else {"ok": False, **out}

    def _console_call(self, op: str, body: dict, timeout: float = 120,
                      late: "str | None" = None) -> "tuple[int, dict]":
        """One signed call of the owner console's to the serve. It is sent only while the serve is
        up and every listener on its port is this user's (port_is_ours), checked before each call:
        another user who took the port while the serve restarted would get a signature it could
        replay for minutes."""
        from http.client import HTTPException
        port = self.ports["serve"]
        if not (self.serve_up.is_set() and _kg().port_is_ours(port)):
            return 0, {"code": "serve_not_ready",
                       "error": "the serve is not up on its own port; try again once `cudaexplorer "
                                "status` says it is"}
        try:
            status, raw = _kg().http(f"http://127.0.0.1:{port}/api/{op}",
                               headers={**_kg().signed_owner(self.secrets["actor_key"], self.console_actor),
                                        "Content-Type": "application/json"},
                               data=json.dumps(body).encode(), timeout=timeout)
        except (OSError, HTTPException) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                return 0, {"code": "no_answer",
                           "error": f"the serve did not answer in {timeout:.0f} s, so "
                                    + (late or _LATE_WORDS.get(op)
                                       or f"the {op} may still finish; ask again to see what it did")}
            return 0, {"code": "serve_unreachable", "error": f"the serve did not answer ({exc})"}
        try:
            out = json.loads(raw)
        except ValueError:
            out = {}
        return status, out if isinstance(out, dict) else {}

    def call_logs(self) -> "list[Path]":
        """The serve's call log and every copy of it a rollback keeps (a snapshot, a store set aside), which
        rotate_logs ages out alike, because each names people by id (studio/cloud/docs/PERSON_DATA.md)."""
        h = self.data.parent.parent
        return [self.data / "work/.calllog", *sorted(h.glob("snapshots/*/kscope/work/.calllog")),
                *sorted(self.data.parent.glob(f"{self.data.name}.before-rollback-*/work/.calllog")),
                # a failed smoke keeps its scratch store for a look, and a smoke from before this kept the call log
                *sorted(h.glob("tmp/smoke-*/store/work/.calllog"))]

    def start_door(self) -> None:
        import door_film
        import frontdoor
        frontdoor.AUDIT_FILE = self.logs / "door.log"          # rotated with the others (rotate_logs)
        frontdoor.KSCOPE = ("127.0.0.1", self.ports["serve"])
        frontdoor.VIEWER = ("127.0.0.1", self.ports["viewer"])
        toks = frontdoor.Tokens(json.dumps({"owner": self.secrets["owner"], "agents": self.secrets["agents"]}))
        # the mark says which supervisor's door answers: a readiness check wants this one's
        open_command = _kg().owner_open_command()
        hint = (LOGIN_HINT.format(open=html.escape(open_command))
                + f'<span hidden {DOOR_MARK.format(self.door_id)}></span>')
        self.door = frontdoor.make_server(
            "127.0.0.1", self.ports["door"], toks, self.secrets["actor_key"].encode(), self.hooks(),
            login_html=frontdoor.login_page("CUDA Explorer", hint), forwarded_proto="http",
            signin_html=frontdoor.signin_page(f'<span hidden {DOOR_MARK.format(self.door_id)}></span>'),
            # a page-only studio is shared: each sign-in code names a person, never the owner
            guest_codes=bool(self.cfg.get("page_only") or _kg().runs_personal(self.cfg)), bundle_token=self.bundle_token,
            people=self.people if self.cfg.get("page_only") or _kg().runs_personal(self.cfg) else None,
            forwarded_for=bool(self.cfg.get("forwarded_for")),
            signup_limits=self.cfg,                # install.json may set door_logins.SIGNUP_LIMITS' names
            # no new account under this much free disk, so sign-ups never fill the disk the door lives on
            signup_free_gib=frontdoor.free_gib(self.cfg.get("signup_free_gib"), SIGNUP_FREE_GIB),
            # how many accounts the door makes, in all and within 24 hours; unset, there is no cap
            max_people=self.cfg.get("max_people", 0), max_people_per_day=self.cfg.get("max_people_per_day", 0),
            # how many people work at once, the rest waiting in line with the demo, and
            # the room's other settings when install.json sets them (door_room.ROOM_SETTINGS)
            seats=self.cfg.get("seats", frontdoor.SEATS), seat_times=self.cfg,
            # the invites each person may make of their own (install.sh --person-invites; 0, unset, gives none)
            person_invites=self.cfg.get("person_invites", 0),
            # no new account and no visitor's build while this box is busy (frontdoor.py door_load.py)
            sheds_load=True,
            # a public preview offers visitors a temporary account, deleted 1 hour after its last action, or 2 hours
            # while a tab of it stays open, unless install.json says "temporary_accounts": false (door_temporary.py)
            temporary_accounts=self.cfg.get("temporary_accounts", True) is not False,
            # who may register, known from the start: under "invite" the door makes and keeps no temporary account,
            # with or without a preview (show_preview passes it again with one). A value the installer refuses reads
            # as "invite", so it fails closed, as _kg_common.preview_snapshot shows no preview for it.
            registration="open" if self.cfg.get("registration", "open") == "open" else "invite",
            # the Welcome's film, for every reader, checked on a thread of the door's own and copied into the door's
            # folder, which door-snapshots does not copy (studio/cloud/door_film.py); a smoke's door shows none, and
            # an install that never named a folder and has no KG_HOME/film logs nothing about it
            film_folder=None if self.door_read_only else self.film_folder(),
            film_copies=self.door_dir / door_film.COPIES, film_named="welcome_film" in self.cfg,
            open_command=open_command)
        # the GPU the preview names, read once here, before the door serves; a reload reuses it (read_gpu_name)
        if (self.cfg.get("preview") or "off") != "off" and _kg().preview_gpu(self.cfg, "GPU") is not None:
            self.gpu_name = _kg().read_gpu_name()
        self.show_preview()
        frontdoor.serve_in_thread(self.door)

    def film_folder(self) -> "Path | None":
        """The folder the Welcome's film is delivered to (studio/cloud/door_film.py): install.json's welcome_film when
        it names an absolute folder, or KG_HOME/film when install.json has no welcome_film, read at the door's start as
        the install's other settings are. Any other value, null and an outside address among them, reads as no film
        with one line in the log, and never stops the start: the door's check of the folder decides everything else, on
        a thread of its own."""
        if "welcome_film" not in self.cfg:
            return _kg().home() / "film"
        value = self.cfg["welcome_film"]
        if isinstance(value, str) and os.path.isabs(value) and "\0" not in value:
            return Path(value)
        _kg().say("install.json's welcome_film is not an absolute folder, so the door shows no film")
        return None

    def show_preview(self) -> None:
        """Give the door the preview install.json asks for, from KG_HOME/preview checked against the release that
        ``current`` names now: at the door's start and again at each reload, so a hot update's new page never shows
        an older snapshot. The outcome goes to the log when the preview is on, and to the run record. With the
        preview off the door is left as it starts, with none."""
        import frontdoor
        # self.cfg, as every child reads it: install.json's settings change only with a rerun of the installer,
        # which restarts the supervisor, so the preview always says what the running children give
        snap, self.preview_said = _kg().preview_snapshot(self.root, self.cfg, self.gpu_name)
        if self.preview_said == "off":
            return
        if snap is None:
            frontdoor.show_preview(self.door, None)
        else:
            frontdoor.show_preview(self.door, snap, self.cfg["preview"], self.cfg.get("registration", "open"),
                                   self.cfg.get("registration_contact", ""), self.cfg.get("invite_opens", "preview"))
        _kg().say(f"the preview: {self.preview_said}")

    def _watch_up(self, child: Child, check, ev: threading.Event) -> None:
        ev.clear()
        end = _kg().time.monotonic() + 600
        while _kg().time.monotonic() < end and not self.stopping.is_set() and child.alive():
            if check():
                ev.set()
                return
            _kg().time.sleep(0.2)

    def _name_serving(self) -> None:
        """Add the release `current` names now to the releases the children run ("serving", which the record
        names), and rewrite the record if it is new."""
        release = self.root.resolve().name
        if release not in self.serving:
            self.serving = self.serving | {release}
            if self.rewrite_record is not None:
                self.rewrite_record()

    def start_child(self, c: Child) -> None:
        # the release `current` names now: a child restarted after a switch (before the reload that
        # follows it) runs the new release's code, so it carries the new release's stamps, and none
        # of the old ones (a release patched by hand stamps no commit)
        stamps = _kg().release_stamps(self.root)
        for k in STAMP_KEYS + (KBOX_CODE_COMMIT,):
            c.env.pop(k, None)
        c.env.update(stamps)
        if c.name == "kbox":
            c.env.update(_kg().kbox_stamps(stamps))
        self._name_serving()                  # before the child runs it, so no prune removes it under the child
        c.start()
        self._name_serving()                  # and after, as a switch can move `current` while the child starts
        if c.name == "serve":
            port, key = self.ports["serve"], self.secrets["actor_key"]
            threading.Thread(target=self._watch_up, daemon=True, args=(
                c, lambda: _kg().port_is_ours(port) and _kg().serve_ready(f"http://127.0.0.1:{port}", _kg().signed_owner(key)),
                self.serve_up)).start()
        elif c.name == "viewer":
            port = self.ports["viewer"]
            base = f"http://127.0.0.1:{port}"
            threading.Thread(target=self._watch_up, daemon=True, args=(
                c, lambda: _kg().port_is_ours(port) and _kg().viewer_ready(base), self.viewer_up)).start()

    def tick(self, now: float) -> None:
        """One pass of the monitor loop, the only place children start: a child that exited is
        given a start time (its delay doubles from 1 s up to BACKOFF_MAX_S, and goes back to 1 s once it
        had stayed up STEADY_S), and a child whose time has come is started."""
        for c in self.children:
            if c.alive():
                continue
            if c.next_start_at is None:
                code = c.proc.returncode if c.proc else None
                # the door sends nothing to the port until the new instance answers as ours
                ready = getattr(self, f"{c.name}_up", None)       # serve_up, viewer_up
                if ready is not None:
                    ready.clear()
                if c.group_alive():           # what the old instance left behind goes first
                    c.stop()
                c.backoff = (1.0 if now - c.started_at >= _kg().STEADY_S
                             else min(_kg().BACKOFF_MAX_S, max(1.0, c.backoff * 2)))
                c.next_start_at = now + c.backoff
                _kg().say(f"{c.name} exited ({code}); starting it again in {c.backoff:.0f} s")
            if now >= c.next_start_at:
                self.start_child(c)
        _kg().reap_orphans()

    def run(self, *, seed: bool = True) -> None:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if installer.old_store(self.data):
            raise installer.Refused("this release refuses the saved storage layout, and the installer no "
                                    "longer switches a store between layouts, so nothing was started")
        if seed:
            self.seed()
        if self.stopping.is_set():            # a stop asked for while the seed ran
            return
        self.tick(_kg().time.monotonic())           # every child's first start
        self.start_door()
        if self.rewrite_record is not None:
            self.rewrite_record()             # the record says what the door shows visitors
        rotated = ""                          # the UTC day the logs were last rotated
        copied_at = None                      # when the door's folder was last copied: not yet, at every start
        scrub_looked = _kg().time.monotonic()  # when nightly_scrub last looked: not at the start, which is busy enough
        while not self.stopping.wait(0.5):
            if self.reload_asked.is_set():
                self.reload_asked.clear()
                self.reload()
            self.tick(_kg().time.monotonic())
            if copied_at is None or _kg().time.monotonic() >= copied_at + self.snapshot_hours * 3600:
                # on a thread of its own: this loop restarts the studio's children every half second, and a
                # copy waits for the door's sign-up lock and for the disk. The hours are the setting as the
                # last copy read it, so an edit of install.json changes the pace as it changes the age limit.
                copied_at = _kg().time.monotonic()
                threading.Thread(target=self.snapshot_door, daemon=True, name="door-snapshot").start()
            today = _kg().time.strftime("%Y%m%d", _kg().time.gmtime())
            if today != rotated:
                _kg().rotate_logs(self.logs, _kg().time.time(), self.call_logs())
                _kg().prune_backups(Path.home(), _kg().time.time())
                rotated = today
            if _kg().time.monotonic() >= scrub_looked + SCRUB_LOOK_S:
                scrub_looked = _kg().time.monotonic()
                self.nightly_scrub()

    def nightly_scrub(self) -> None:
        """Start tonight's `cudaexplorer scrub --repair` (scrub.py) when scrub.due says so: from its hour once a UTC day,
        unless install.json switches it off, as a process of its own at the lowest CPU and IO priority, whose lines go
        to KG_HOME/logs/scrub.log. One runs at a time (the scrub's own lock covers one a former supervisor started),
        and at most SCRUB_STARTS_A_DAY a UTC day, so a scrub that fails before its report never loops. A smoke's
        supervisor never starts one, and nothing a start meets may stop this loop, which restarts the studio's
        children: a failure is said by its error's kind."""
        if self.door_read_only or (self.scrubbing is not None and self.scrubbing.poll() is None):
            return
        try:
            import scrub
            home, now = _kg().home(), _kg().time.time()
            day = _kg().time.strftime("%Y-%m-%d", _kg().time.gmtime(now))
            if self.scrub_starts[0] != day:
                self.scrub_starts = (day, 0)
            if self.scrub_starts[1] >= SCRUB_STARTS_A_DAY or not scrub.due(home, _kg().settings() or self.cfg, now):
                return
            # the current release's own CLI for this KG_HOME, as its launcher runs it (installer.install_launcher),
            # since ~/.local/bin/cudaexplorer may be another install's on this box
            cur = home / "current"
            cli = [str(cur / "venv/bin/python"), str(cur / "repo/studio/cloud/selfhost/kernelgod.py")]
            # one descriptor, as rotate_logs opens a log: never through a link, never waiting on a FIFO
            fd = os.open(self.logs / "scrub.log",
                         os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                    raise OSError("logs/scrub.log is not a regular file of its own")
                self.scrub_starts = (day, self.scrub_starts[1] + 1)
                self.scrubbing = subprocess.Popen(
                    [*_kg().lowest_priority(), *cli, "scrub", "--repair"], env=dict(os.environ, KG_HOME=str(home)),
                    stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT)
            finally:
                os.close(fd)
        except Exception as exc:                  # noqa: BLE001 - see the docstring
            _kg().say(f"tonight's scrub of the release did not start ({type(exc).__name__})")

    def snapshot_door(self) -> int:
        """Copy the door's folder to KG_HOME/door-snapshots (door_backup.py) when this studio
        keeps people and the folder changed, and answer the hours until the next copy. The door's
        sign-up lock is held while the files are read. Nothing a copy meets may stop this loop, which
        is what restarts the studio's children: whatever fails (a full disk, a settings file edited
        badly, a strange folder among the copies) is said by its error's kind alone, because the
        folder holds password hashes, and the copy is tried again next time."""
        hours, keep = door_backup.settings(self.cfg)
        if not self._snapshotting.acquire(blocking=False):       # the copy before this one still runs
            return hours
        try:
            hours, keep = door_backup.settings(_kg().settings() or self.cfg)        # read afresh, as a reload would
            self.snapshot_hours = hours
            if self.people is None or self.people.read_only:
                return hours
            lock = self.door.RequestHandlerClass.used_lock if self.door is not None else None
            damaged = []
            try:
                name = door_backup.take(self.door_dir, self.door_dir.parent / door_backup.SNAPSHOTS, keep, hours,
                                        lock, damaged=damaged)
            finally:
                for fname in damaged:               # a file's name is no secret, and the owner must hear of it
                    _kg().say(f"{fname} in the door's folder is damaged (not JSON): the copies in "
                        f"{door_backup.SNAPSHOTS}/ keep its last good state, see docs/self-hosting.md")
        except Exception as exc:                    # noqa: BLE001 - see above
            _kg().say(f"the door's folder was not copied to {door_backup.SNAPSHOTS}/ ({type(exc).__name__}"
                + (f", errno {exc.errno})" if isinstance(exc, OSError) else ")"))
        else:
            if name:
                _kg().say(f"copied the door's folder to {door_backup.SNAPSHOTS}/{name}")
        finally:
            self._snapshotting.release()
        return hours

    def stop(self, final: bool = False) -> None:
        """Stop the door and every child's group, all at once. ``final`` (the supervisor's own
        exit) also stops each process left under this one, such as op workers that left the
        serve's group with setsid."""
        self.stopping.set()
        if self.door is not None:
            self.door.shutdown()
        for c in self.children:
            if c.group_alive():            # a group gone already may have a new owner by now
                c.signal(signal.SIGTERM)
        end = _kg().time.monotonic() + _kg().STOP_WAIT_S
        for c in self.children:
            c.wait_gone(end)
        for c in self.children:
            if c.group_alive():
                c.signal(signal.SIGKILL)
                c.wait_gone(_kg().time.monotonic() + 5)
        if final:
            _kg().kill_descendants()
        if self.door is not None:
            self.door.server_close()       # after the serve is gone, so an erase pass under way ends at once


def ports_for(cfg: dict) -> dict:
    return {"door": cfg.get("port", installer.DEFAULT_PORT), "serve": cfg.get("serve_port", SERVE_PORT),
            "viewer": cfg.get("viewer_port", VIEWER_PORT), "kbox": cfg.get("kbox_port", KBOX_PORT)}


def run_record() -> Path:
    return _kg().home() / "run/supervisor.json"


def rollback_done(job: dict) -> bool:
    """The journal's changes are all in place (an interrupt came only before its removal)."""
    h = _kg().home()
    try:
        return (Path(os.readlink(h / "current")).name == job["to"]
                and Path(os.readlink(h / "previous")).name == job["from"]
                and not (job["restore"] and Path(job["snap"]).is_dir()))
    except OSError:
        return False


def interrupted_rollback() -> "str | None":
    try:
        job = json.loads(_kg().rollback_journal().read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return f"{_kg().rollback_journal()} cannot be read: look at it, then remove it"
    if _kg().rollback_done(job):
        _kg().rollback_journal().unlink(missing_ok=True)
        return None
    return "a rollback was interrupted: run `cudaexplorer rollback` to finish it"


def own_files() -> list:
    """The repo paths of every module this process loaded from its release, by the path it was
    loaded through: never resolved now, since `current` may name another release by then."""
    roots = [_kg().HERE.parents[2], _kg().home() / "current/repo", _kg().home().absolute() / "current/repo"]
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not isinstance(f, str):
            continue
        p = Path(os.path.abspath(f))
        for root in roots:
            if p.is_relative_to(root):
                out.add(p.relative_to(root).as_posix())
                break
        else:
            # another spelling of the release (at start, while `current` still names it); cmd_run
            # keeps what it found at start, so a later switch loses none of it
            real = p.resolve()
            if real.is_relative_to(roots[0]):
                out.add(real.relative_to(roots[0]).as_posix())
    return sorted(out)


def cmd_run(a) -> int:
    why = _kg().interrupted_rollback()
    if why:                                   # never a release against another release's store
        _kg().say(why)
        return _kg().EX_CONFIG
    cfg = _kg().settings()
    ports = _kg().ports_for(cfg)
    _kg().check_ports(ports, cfg)
    _kg().sweep_old_persons_shm(cfg)
    who = hotupdate.identity((_kg().home() / "current").resolve())
    if who["problems"]:
        _kg().say(f"the current release does not say what it is: {'; '.join(who['problems'])}")
        if not (_kg().home() / "current/.complete").is_file():
            return _kg().EX_CONFIG                  # never a half-built release
    _kg().become_subreaper()
    _kg().fetch_libraries(_kg().home() / "current", _kg().LIBRARIES_START_S)
    sup = _kg().Supervisor(_kg().home() / "current", _kg().home() / "data/kscope", _kg().home() / "logs", ports, cfg)
    started = _kg().time.time()
    mods = set(_kg().own_files())
    phase = "starting"

    def write_record():
        # "reload" says this supervisor takes SIGHUP, "modules" the files it runs, which a reload
        # does not bring in (cudaexplorer update reads both); "person_isolation" is what the last start or reload
        # decided, on a studio with a workspace per person, "worker_confine" the WARNING that a setting which would
        # lower KernelBox's workers' confinement there was left out, and "host_memory" the line of the operator's
        # KBOX_WORKER_PAGEABLE_ACCESS=allow, in effect or left out (`cudaexplorer status` prints all three)
        installer.write_private(_kg().run_record(), json.dumps({
            "pid": os.getpid(), "start": _kg().proc_start(os.getpid()), "door_id": sup.door_id,
            "started": started, "release": _kg().HERE.parents[2].parent.name, "reload": 1,
            "reloads": sup.reloads, "serving": sorted(sup.serving), "phase": phase, "preview": sup.preview_said,
            **({"person_isolation": sup.person_isolation} if sup.person_isolation else {}),
            **({"worker_confine": sup.worker_confine} if sup.worker_confine else {}),
            **({"host_memory": sup.host_memory} if sup.host_memory else {}),
            "modules": sorted(mods.union(_kg().own_files()))}) + "\n")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: sup.stopping.set())
    signal.signal(signal.SIGHUP, lambda *_: sup.reload_asked.set())
    sup.rewrite_record = write_record
    write_record()
    try:
        import frontdoor                      # noqa: F401  (its file counts among this process's own)
        write_record()
        sup.run()
    finally:
        sup.stop(final=True)
        try:
            if json.loads(_kg().run_record().read_text()).get("pid") == os.getpid():
                _kg().run_record().unlink()
        except (OSError, ValueError):
            pass
    return 0


def owner_get(port: int, path: str, owner: str, body: "bytes | None" = None, timeout=120):
    """(status, body) for an owner request to the door on ``port``. The owner token goes only to a port this user
    listens on, and never through a proxy (loopback_open): a refusal to send it is an OSError, which each
    command reports through say_no_answer."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body,
                                 headers={"Authorization": f"Bearer {owner}",
                                          **({"Content-Type": "application/json"} if body else {})})
    try:
        with _kg().loopback_open(req, timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:       # a refusal: its body says why, for the smoke's message
        return e.code, e.read(1 << 16)


def reply_json(code: int, body: bytes) -> dict:
    """A reply's JSON object, or ``{"ok": False, "error"}`` naming the HTTP code when the body is
    no JSON object (an error page, or a refusal cut short)."""
    try:
        out = json.loads(body)
    except ValueError:
        out = None
    if isinstance(out, dict):
        return out
    text = body[:200].decode(errors="replace").strip()
    return {"ok": False, "error": f"HTTP {code}: {text}" if text else f"HTTP {code}"}


def corpus_member_reason(port: int, owner: str, arch: str) -> str:
    """The viewer's own reason for not admitting ``arch``'s corpus member: its arch-scoped corpus_meta names it
    ("corpus member for sm_120a is unavailable (...)")."""
    code, body = _kg().owner_get(port, f"/isa/api/corpus_meta?arch={arch}", owner)
    answer = _kg().reply_json(code, body)
    return str(answer.get("error") or f"no reason given (HTTP {code})")[:300]


def smoke_failed(msg: str) -> SystemExit:
    return SystemExit(f"cudaexplorer smoke: {msg}")


def smoke_store(scratch: Path, empty: bool) -> Path:
    """The store the smoke runs on: a copy of the real one (cp -a --reflink=auto), so the new
    release opens what the old one wrote, or an empty one for a fresh store, for one larger than
    installer.STORE_COPY_MAX, or with ``empty``."""
    store = scratch / "store"
    real = _kg().home() / "data/kscope"
    if empty or not real.is_dir() or _kg().fresh(real):
        return store
    if installer.old_store(real):
        _kg().say("the store is in a storage layout this release does not read, so the smoke runs on an "
            "empty store")
        return store
    size = installer.retained_store_bytes(real)
    if size > installer.STORE_COPY_MAX:
        _kg().say(f"the store is {size / 1e9:.1f} GB, more than {installer.STORE_COPY_MAX / 1e9:.0f} GB, "
            "so the smoke runs on an empty store instead of a copy")
        return store
    if any((real / d).is_symlink() for d in ("data", "work")):
        _kg().say("the store's data or work is a link, which a copy would share with the live store, "
            "so the smoke runs on an empty store")
        return store
    t0 = _kg().time.time()
    installer.copy_tree(real, store, exclude={"people", "work/.calllog"})
    _kg().say(f"the smoke runs on a copy of the store ({size / 1e6:.0f} MB, copied in {_kg().time.time() - t0:.1f} s)")
    return store


def cmd_smoke(a) -> int:
    """The release at --root (default the current one) on spare ports with a scratch copy of the
    store: the page loads through the door, the status answers, the viewer answers, a small
    kernel compiles, and on a GPU install a kernel runs on the GPU, and KernelBox says it is storeless,
    to the persons' token too when the guests use it. A GPU run that KernelBox refuses fails the smoke as any
    failed run does, a refusal over the host's driver or kernel included, with the refusal's own words."""
    cfg = dict(_kg().settings())
    if a.cpu_only is not None:
        cfg["cpu_only"] = a.cpu_only
    if a.arch:
        cfg["arch"] = a.arch
    if getattr(a, "retention", None) is not None:
        cfg["retention"] = a.retention
    if getattr(a, "preview", None) is not None:
        cfg["preview"] = a.preview
    # the installer smokes the page-only choice it is about to record, which decides its KernelBox's worker word
    if getattr(a, "page_only", None) is not None:
        cfg["page_only"] = a.page_only
    if getattr(a, "personal_kbox", None) is not None:
        # the installer smokes the guests' KernelBox it is about to install, {} for none
        try:
            chosen = json.loads(a.personal_kbox)
        except ValueError:
            chosen = None
        if not isinstance(chosen, dict) or not set(chosen) <= set(installer.PERSONAL_KBOX_KEYS) \
                or not all(isinstance(v, str) for v in chosen.values()):
            _kg().say("--personal-kbox is not a JSON object of personal_kbox")
            return _kg().EX_CONFIG
        for k in installer.PERSONAL_KBOX_KEYS + installer.OLD_PERSONAL_KBOX_KEYS:
            cfg.pop(k, None)
        cfg.update(chosen)
    if getattr(a, "undated_credentials", None) is not None:
        # and the undated switch it is about to record (installer.undated_choice), not the running install's
        cfg.pop(installer.UNDATED_KEY, None)
        if a.undated_credentials == "on":
            cfg[installer.UNDATED_KEY] = True
    root = Path(a.root) if a.root else _kg().home() / "current"
    _kg().prepare_home()
    scratch = _kg().home() / f"tmp/smoke-{os.getpid()}"
    shutil.rmtree(scratch, ignore_errors=True)
    installer.private_dir(scratch)
    ports: dict = {}
    while len(set(ports.values())) < 4:
        ports = {k: installer.free_port() for k in ("door", "serve", "viewer", "kbox")}
    store = _kg().smoke_store(scratch, a.empty_store)
    _kg().become_subreaper()

    def stopped(*_):
        # a SIGTERM (the installer's time limit) ends the smoke through its finally, which stops
        # every server it started, a GPU-holding KernelBox included
        raise SystemExit("cudaexplorer smoke: stopped")
    signal.signal(signal.SIGTERM, stopped)
    # KernelBox's tokens file and the persons' token file are the smoke's own, with a persons' token
    # of its own (none when the guests will not use it), so a smoke neither reads nor makes the
    # install's, which the installer changes only at the switch (installer.mint_personal_kbox_tokens)
    kbox_tokens, person_tokens = scratch / installer.SHARED_TOKENS, scratch / installer.PERSON_TOKENS
    if not cfg.get("cpu_only") and installer.shared_personal_kbox(cfg):
        installer.set_person_token(person_tokens, _kg().config_dir() / installer.KBOX_TOKENS, True)

    def forget():
        # the copy of the install's own tokens configure wrote, and the smoke's persons' token
        kbox_tokens.unlink(missing_ok=True)
        person_tokens.unlink(missing_ok=True)
    try:
        sup = _kg().Supervisor(root, store, scratch / "logs", ports, cfg, operator_paths={},
                         door_dir=_kg().home() / "door", people_read_only=True, kbox_tokens=kbox_tokens,
                         person_tokens=person_tokens)
    except BaseException:
        forget()
        raise
    t0 = _kg().time.time()
    ok = False
    try:
        for c in sup.children:
            sup.start_child(c)
        sup.start_door()
        owner = sup.secrets["owner"]
        if not sup.serve_up.wait(600):
            raise _kg().smoke_failed(f"the serve did not start; its log: {scratch / 'logs/serve.log'}")
        _kg().say(f"the serve is up ({_kg().time.time() - t0:.0f} s)")
        if not _kg().door_ready(ports["door"], sup.door_id):
            raise _kg().smoke_failed("the front door's sign-in page did not answer")
        code, page = _kg().owner_get(ports["door"], "/lineinfo/", owner)
        if code != 200 or b"<html" not in page.lower():
            raise _kg().smoke_failed(f"the page did not load through the door (HTTP {code})")
        code, st = _kg().owner_get(ports["door"], "/lineinfo/api/status", owner)
        st = _kg().reply_json(code, st)
        if st.get("schema") != SERVE_SCHEMA:
            raise _kg().smoke_failed(f"the status is not the serve's ({str(st)[:200]})")
        personal = _kg().runs_personal(cfg)
        # the root of personal workspaces says so; its own block is "shared" since the top bar's
        # workspace item, and a serve from before it said "personal"
        ws = st.get("workspace") or {}
        if (ws.get("personal_workspaces") is True or ws.get("policy") == "personal") != personal:
            raise _kg().smoke_failed("the serve did not start with the proposed retention policy")
        mode = (st.get("serve_mode") or {}).get("cpu_only")
        if mode is not bool(cfg.get("cpu_only")):
            raise _kg().smoke_failed(f"the serve's cpu_only is {mode}, but the install's is {bool(cfg.get('cpu_only'))}")
        name = f"kg_smoke_{os.getpid()}"
        # a GPU install builds for its own GPU, as every build there does
        arch = SEED_ARCH if cfg.get("cpu_only") else cfg.get("arch") or SEED_ARCH
        body = json.dumps({"name": name, "source": SMOKE_KERNEL, "arch": arch}).encode()
        code, res = _kg().owner_get(ports["door"], "/lineinfo/api/kernel_new", owner, body, timeout=600)
        res = _kg().reply_json(code, res)
        if code != 200 or res.get("ok") is False:
            raise _kg().smoke_failed(f"a compile failed: {json.dumps(res)[:800]}")
        if not sup.viewer_up.wait(120) or not _kg().viewer_ready(f"http://127.0.0.1:{ports['door']}/isa",
                                                            {"Authorization": f"Bearer {owner}"}):
            raise _kg().smoke_failed(f"the SASS ISA Viewer did not answer; its log: {scratch / 'logs/viewer.log'}")
        members = installer.corpus_arches(hotupdate.record(root))
        if members:
            # The viewer can serve its page while it is still loading the search members.
            deadline = _kg().time.monotonic() + 120
            while True:
                code, body = _kg().owner_get(ports["door"], "/isa/api/corpus_meta", owner)
                answer = _kg().reply_json(code, body)
                if not answer.get("warming") or _kg().time.monotonic() >= deadline:
                    break
                _kg().time.sleep(0.5)
            if code != 200 or answer.get("ok") is not True:
                raise _kg().smoke_failed(f"the viewer's corpus is unavailable ({answer.get('error') or code})")
            meta = answer.get("meta")
            admitted = meta.get("selected_arches") if isinstance(meta, dict) else None
            missing = [a for a in members if not isinstance(admitted, list) or a not in admitted]
            if missing:
                # each missing member with the viewer's own reason (public 26's sm_120a: "packed corpus reader exited",
                # a bit flipped in its search.v3 on the install's disk)
                why = "; ".join(f"{a}: {corpus_member_reason(ports['door'], owner, a)}" for a in missing)
                raise _kg().smoke_failed(f"the viewer did not admit the corpus for {', '.join(missing)} ({why})")
        what = "the page, the status, the viewer and a compile"
        if not cfg.get("cpu_only"):
            # a run on this box's GPU: a template kernel comes with its launch plan
            kb = next(c for c in sup.children if c.name == "kbox")
            end = _kg().time.time() + 300
            while not _kg().kbox_ready(ports["kbox"], _kg().kbox_token()):
                if _kg().time.time() > end or not kb.alive():
                    raise _kg().smoke_failed(f"KernelBox did not start; its log: {scratch / 'logs/kbox.log'}")
                _kg().time.sleep(0.5)
            body = json.dumps({"name": f"{name}_run", "arch": cfg["arch"]}).encode()
            code, res = _kg().owner_get(ports["door"], "/lineinfo/api/kernel_new", owner, body, timeout=600)
            res = _kg().reply_json(code, res)
            if code != 200 or res.get("ok") is False:
                raise _kg().smoke_failed(f"the template failed: {json.dumps(res)[:800]}")
            fn = (res.get("kernels") or [{}])[0]
            fn = fn.get("function") or fn.get("name") if isinstance(fn, dict) else fn
            body = json.dumps({"name": f"{name}_run", **({"function": fn} if fn else {})}).encode()
            code, run = _kg().owner_get(ports["door"], "/lineinfo/api/sassrun", owner, body, timeout=900)
            run = _kg().reply_json(code, run)
            if code != 200 or run.get("ok") is False:
                # Every failed or refused GPU run fails the smoke, so an install stops and an update keeps the release
                # it had. A refusal over the host (the driver's HMM, pageable_host_memory, or a worker that cannot
                # confine itself whole, confinement_unavailable) refuses every GPU run on the box, the owner's
                # included. The serve's reply holds KernelBox's words in its error (serve/run/execute.py _run_fail),
                # the worker's own stderr line among them past the first 800 characters, so they are said whole. This
                # smoke's KernelBox takes its settings from this process's environment (kbox_env), not the running
                # studio's
                raise _kg().smoke_failed(f"a GPU run failed: {run.get('error') or json.dumps(run)[:800]}\nThis check "
                                         "runs a KernelBox of its own with the environment of this command, not the "
                                         "running studio's")
            what += " and a run on the GPU"
            # the one KernelBox keeps nothing of anyone's runs, which the persons' serves rely on
            if _kg().kbox_status(ports["kbox"], _kg().kbox_token()).get("storeless") is not True:
                raise _kg().smoke_failed("KernelBox did not answer server_status as a storeless KernelBox; its "
                                   f"log: {scratch / 'logs/kbox.log'}")
            what += ", on a storeless KernelBox"
            if installer.shared_personal_kbox(cfg):
                if not _kg().persons_kbox_up(ports["kbox"], sup.person_tokens):
                    raise _kg().smoke_failed("KernelBox did not answer server_status to the persons' token as a "
                                       f"storeless KernelBox; its log: {scratch / 'logs/kbox.log'}")
                what += " that answers the persons' token"
        ok = True
        _kg().say(f"smoke passed in {_kg().time.time() - t0:.0f} s: {what}")
    finally:
        sup.stop(final=True)
        forget()
        if ok:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0

