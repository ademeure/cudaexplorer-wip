"""`cudaexplorer` (this file, kernelgod.py): run and manage a self-hosted studio (docs/self-hosting.md).

One supervisor process runs the front door (frontdoor.py, the hosted studio's own) on
127.0.0.1:<port>, and behind it, on loopback ports, the CUDA Explorer serve with its page and MCP
and the SASS ISA Viewer, plus the KernelBox MCP on a GPU install, which keeps no runs (--storeless) and
serves the owner and every person in one GPU queue. It restarts a child that exits.

    cudaexplorer run                 the supervisor, in the foreground (what the service runs)
    cudaexplorer start | stop | status
    cudaexplorer quiet               one line of counts of what a restart would cut now, for a release
                                  loop's window (docs/self-hosting.md)
    cudaexplorer notice --in S | --clear
                                  every open page counts down to a restart in S seconds (a
                                  release's warning), or the notice is withdrawn
    cudaexplorer open [--label TEXT | --owner]
                                  a one-time sign-in link; on a shared studio it signs in a new
                                  person, or with --owner the owner. No link signs in a person who
                                  exists, so a person's workspace is theirs alone
    cudaexplorer invite [--uses N] [--label TEXT] [--days N] [--base URL]
                                  an invite link: each of N people (1 unless given) signs up with a
                                  username and a password of their own
    cudaexplorer invite --list | --revoke ID
                                  the invites sent and their state; withdraw an unused one
    cudaexplorer people [--forget PERSON | --remove-workspace PERSON --yes | --erase-orphans [--yes]]
                                  the shared studio's people: id, label, when each was made;
                                  PERSON is an id, or a label no other person has
    cudaexplorer people --load       a personal studio's load: its front's counters by kind of action,
                                  its children's starts, the free disk, and one health line naming
                                  what went wrong since the last look (exit 3 when it names trouble,
                                  1 when nothing answers on the studio's port)
    cudaexplorer activity [--hours N]
                                  what runs now on a personal studio and what waits, its finished
                                  operations, and how many people are active, as one JSON document,
                                  naming nobody and no kernel, read from this user's
                                  private files alone (no port answers it); activity_page.py runs it
                                  over ssh and draws it as a page on your own machine
    cudaexplorer supervisor          one JSON line for a watcher off the box: the supervisor's children
                                  with their starts, its id and reloads, and the free disk against
                                  the sign-up floor where the door applies one; it writes nothing
                                  (exit 1 when the door did not answer, which the line says)
    cudaexplorer mcp claude|codex    how to add the agent configs
    cudaexplorer mcp-headers NAME    an MCP server's Authorization header, for Claude Code's helper
    cudaexplorer smoke               check a release on spare ports against a scratch store
    cudaexplorer bake-fastload [--root R] [--arch A] [--guests|--no-guests]
                                  build a release's fast-load cache of scheduler tables before it
                                  serves, and the guests' folder with --guests, or with neither flag
                                  where visitors build and R is the current release (an update and
                                  the installer run it; exit 3 when the release's own bake failed)
    cudaexplorer update PATCH        a hot update: a code-only fix in a minute (hotupdate.py)
    cudaexplorer update PATCH --bake-only
                                  build the release and bake its fast-load cache, switch nothing
                                  (exit 1 when the bake fails); the update after it keeps both
    cudaexplorer rollback [--yes]    back to the previous release
    cudaexplorer delete-kernels [--from FILE] NAME...  > PLAN
    cudaexplorer delete-kernels --yes --from PLAN
                                  the owner's delete of named kernels from the shared workspace,
                                  through the door's console: a dry run prints the plan, and
                                  --yes deletes what a plan names, unless it changed since;
                                  --list [PREFIX...] prints the kernels to choose from
    cudaexplorer door-snapshots [--restore NAME [--yes]]
                                  the copies of the front door's folder kept on this box (the
                                  accounts and the spent invites), and with --restore one put
                                  back, with the studio stopped
    cudaexplorer snapshots [--remove NAME]
                                  the store's data/work pairs kept under KG_HOME/snapshots, with
                                  their sizes, and with --remove one older pair
                                  (<release>.before-<hex>) removed
    cudaexplorer scrub [--repair] [--json]
                                  the current release read back from the disk against its bundle
                                  (the layers its install recorded, from the bundle cache), at nice
                                  19 and the idle IO class; --repair writes a file that differs
                                  again; the supervisor runs it so once a night (scrub.py), and
                                  status prints the last report (exit 3 when a file still differs,
                                  4 when a part was not checked)
    cudaexplorer releases [--prune]  what the next prune of KG_HOME/releases removes and frees, and why
                                  each other folder stays; --prune removes those folders now. An
                                  install and each update that ends well (not --dry-run or
                                  --bake-only) prune at their end: they keep current, previous, the
                                  releases the supervisor and its children run, the releases a
                                  rollback journal or a snapshot names and the 3 newest others,
                                  and remove at most 20 older folders, or none while a release
                                  prepared from current in the last two hours waits for the next
                                  update
    cudaexplorer preview-build [--python PY] [--timeout S]
                                  the snapshot the door's preview shows, built for the current
                                  release in KG_HOME/preview (docs/self-hosting.md); --python
                                  names one with Playwright, which a release's own Python leaves out
    cudaexplorer uninstall [--purge]

KG_HOME (default ~/.local/share/cudaexplorer) holds releases/, current, previous, data/,
snapshots/, cache/, logs/, door/ (the front door's person registry, people.json) and door-snapshots/
(its rotating copies); ~/.config/cudaexplorer holds the settings and the secrets (mode 600).
Secrets stay in mode-600 files and never go in a process's arguments. Three commands print a
credential for whoever runs them, so keep their output out of shared logs: `open` (a one-time
sign-in link), `invite` (an invite link) and `mcp-headers` (an agent token's Authorization header,
for Claude Code's helper).
"""
from __future__ import annotations

import argparse
import json  # noqa: F401
import os  # noqa: F401
import shutil  # noqa: F401
import signal  # noqa: F401
import subprocess  # noqa: F401
import sys
import time  # noqa: F401
from pathlib import Path  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]      # installer.py and the _kg_* modules beside this file, frontdoor.py above
# The _kg_* modules read this module's state as sys.modules["kernelgod"] (_kg_common._kg), whenever one of their
# functions runs. Run as a script this module is __main__, so it takes that name too, and a later `import kernelgod`
# gives this module, not a second one. It takes the name at its last line, so a load that fails leaves no half-made
# module under it. A process holds one copy of those modules and so one supervisor's state: a second copy of this
# file, loaded under another name (selfhost.kernelgod), would have its functions read the first copy's state, so it
# is refused.
if sys.modules.get("kernelgod", sys.modules[__name__]) is not sys.modules[__name__]:
    raise ImportError(f"cudaexplorer is loaded already, and {__name__} would be a second copy that shares its state")
import installer                                  # noqa: E402  (the same unit, stdlib only)
import hotupdate                                  # noqa: E402  (the same unit, stdlib only)
import door_people                                # noqa: E402,F401  (the same unit, stdlib only)
import door_backup                                # noqa: E402,F401  (the same unit, stdlib only)
# who owns the other end of a loopback socket: door_peer.py rides in a hot patch beside this file
# (hotupdate.APPLIER_FILES), because an older release's studio/cloud has no such module
from door_peer import peer_uid                    # noqa: E402,F401  (the same unit, stdlib only)
# Every name of the _kg_* modules that the old single file defined is this module's too, so `kernelgod.NAME` is
# what the command line, the installer and the tests use, as before the split.
from _kg_common import (                          # noqa: E402,F401
    BACKOFF_MAX_S, BACKUP_RE, BAKE_KILL_S, CONSOLE_ACTOR, CREDENTIAL_HEADERS,
    DELETE_CONFIRM, DELETE_MAX, DESCENDANT_WAIT_S, DOOR_MARK, DRAIN_CONFIRM_S,
    DRAIN_HELD_ENV, DRAIN_LOCK_WAIT_S, DRAIN_MAX_S, DRAIN_POLL_S, DRAIN_READ_S,
    EX_CONFIG, FASTLOAD_BAKE_LOG, FASTLOAD_BAKE_MEMORY, FASTLOAD_BAKE_S,
    FASTLOAD_BAKE_SCRIPT, GPU_NAME_S, GROWTH_FREE_GIB, GUEST_BUILDS_PEOPLE_MIN,
    GUEST_PREFIX, GiB, HOST_MEMORY_ENV, INVITE_BASE_FILE, INVITE_USES_MAX, ISOLATION_KEY, KBOX_CODE_COMMIT,
    KBOX_GPU_CONCURRENCY, KBOX_MAX_QUEUE, KBOX_MEM_MAX, KBOX_PAGE_ONLY_MEM_MAX, KBOX_PEOPLE_LIVE,
    KBOX_PERSONS_GPU_CAP, KBOX_PORT, KBOX_RESULTS_SHARE, LIBRARIES_START_S,
    LIBRARIES_UPDATE_S, LOAD_ASK_S, LOAD_KINDS, LOAD_SEEN, LOAD_SEEN_MAX,
    LOAD_UNMEASURED_S, LOAD_WAIT_KINDS, LOAD_WAIT_S, LOG_KEEP_DAYS, LOGIN_HINT,
    LOOPBACK_LISTEN, MIN_PARALLEL_OPS, NOT_FOR_BUILDER, OPERATOR_KBOX, OPERATOR_LIMITS,
    OPERATOR_PATHS, OPERATOR_PERSON_LIMITS, OPERATOR_PERSON_SETTINGS, OPERATOR_SIZES,
    PAGE_ONLY_DROPS, PERSON_BUDGET_SETTINGS, PERSON_ISOLATION, PHASE_CAP_ENV, PREVIEW_BUILD_MEMORY,
    PREVIEW_BUILD_S, PREVIEW_DIR, PREVIEW_OVERRUN_S, PREVIEW_STOP_S, PREVIEWS_DIR, PROBE_CLIENT,
    PRUNE_SETTLE_S, QUIET_FRESH_MS, QUIET_GAP_S, QUIET_READS, RELOAD_ACK_S,
    SEED_ARCH, SEED_FAILED, SEED_KERNELS, SEEDED, SEEDING, SERVE_PORT,
    SERVE_SCHEMA, SERVED_POLL_S, SHARED_PHASE_MAX_MS, SIGNUP_FREE_GIB, SMOKE_KERNEL, STAMP_KEYS,
    START_WAIT_S, STEADY_S, STOP_WAIT_S, SUPERVISOR_ASK_S, SUPERVISOR_STOP_S,
    SYSTEM_CUDA, UNIT, UPDATE_READY_S, VIEWER_FULL_USE, VIEWER_MARKS,
    VIEWER_MEM_HEADROOM, VIEWER_MEM_MAX, VIEWER_MEM_TOP, VIEWER_PORT,
    VIEWER_PROCESS, WORKER_CONFINE_ENV, WORKER_SANITIZER_ENVS, _LATE_WORDS, _LOOPBACK_OPENER, _OWN, _SUBREAPER,
    _drain_held, _kg, box_cpus_and_mem, box_sizes, cap_setting, child_env,
    child_scope, clear_ephemeral_shm, config_dir, fetch_libraries, fresh, home, host_memory_setting,
    kbox_fair_env, kbox_memory, kbox_stamps, kbox_token, kbox_token_flag, libraries_dir,
    lock_pin, operator_kbox, operator_limits, own_unit, owner_open_command, person_isolation, person_limits,
    personal_kbox_env,
    phase_cap, prepare_home, preview_arch, preview_gpu, preview_snapshot, previews_build, raised_limit_keys,
    read_gpu_name, read_secrets, refusal_text, release_cuda_version,
    release_stamps, request_rate, runs_personal, say, serve_arch, settings,
    shares_gpu, shares_links, size_bytes, sweep_old_persons_shm, system_ncu, utc,
    viewer_full_use, viewer_memory, whole_number, worker_confine_setting,
)
from _kg_proc import (                            # noqa: E402,F401
    Child, PortNotOurs, _probe, _proc_table,
    become_subreaper, carries_credential, check_ports,
    descendants, door_ready, guest_owned_agents, http, kbox_ready, kbox_status,
    kill_descendants, listener_uids, load_people, loopback_open, no_answer,
    not_ready, persons_kbox_up, port_is_ours, reap_orphans,
    say_no_answer, serve_ready, signed_owner, viewer_ready, without_person_agents, _kill,
    _loopback_opener,
)
from _kg_supervisor import (                      # noqa: E402,F401
    Supervisor, cmd_run, cmd_smoke, interrupted_rollback, own_files,
    owner_get, ports_for, reply_json, rollback_done, run_record,
    smoke_failed, smoke_store,
)
from _kg_service import (                         # noqa: E402,F401
    _drain_lock, _exit_on_signal, _wait_drained, bake_fastload, bake_guest_sched, bake_release, bake_starting_ahead,
    bake_takes_guests,
    cmd_bake_fastload, cmd_notice, cmd_open, cmd_preview_build, cmd_quiet,
    cmd_release_pch, cmd_release_sass_reference, cmd_scrub, cmd_start, cmd_status, cmd_stop, drain_serve, end_build,
    front_status, is_our_supervisor, lowest_priority, memory_cap, namespace_view, notice_seconds, pidfile,
    proc_start, prune_backups, quiet_counts, release_pch_command,
    release_pch_line, rotate_logs, run_fastload_bake, running_pid, sd_quote,
    seed_state, start_env, stop_supervisor, supervisor_record,
    supervisor_releases, systemd_user, unit_active, unit_exited, unit_state,
    unit_text, wait_ready,
)
from _kg_activity import (                        # noqa: E402,F401
    FRONT_QUIET_S, HOURS, HOURS_MAX, activity_hours, cmd_activity, front_counters, people_activity, people_dir,
)
from _kg_admin import (                           # noqa: E402,F401
    _counts, _late, _over, _people_load, _seconds, _slow, _when,
    cmd_delete_kernels, cmd_door_snapshots, cmd_invite, cmd_mcp,
    cmd_mcp_headers, cmd_people, cmd_releases, cmd_snapshots,
    cmd_starting_kernels, cmd_supervisor, duration, erase_orphans, invite_list,
    invite_uses, more_invites, people_load, person_named, public_invite,
    public_line, serve_answers, signups_line, signups_switch,
)
from _kg_update import (                          # noqa: E402,F401
    _prune_before_start, _serve_status, _start_release, _status_commit, _switch_and_restart,
    _update, cmd_rollback, cmd_uninstall, cmd_update, finish_rollback,
    restart_supervised, rollback_journal, service_starting, start_restored,
    unused, update_lock,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cudaexplorer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    for name in ("start", "rollback"):
        p = sub.add_parser(name)
        p.add_argument("--no-systemd", action="store_true", help="a background process, not a unit")
        if name == "rollback":
            p.add_argument("--yes", action="store_true", help="put the store's snapshot back without asking")
            p.add_argument("--keep-store", action="store_true", help="keep the store as it is")
    p = sub.add_parser("stop")
    p.add_argument("--drain", action="store_true",
                   help=f"let people's work finish first, for up to {DRAIN_MAX_S} s (the bundle installer's restart)")
    sub.add_parser("status")
    p = sub.add_parser("scrub", help="the current release read back against its bundle at idle priority, and with "
                                     "--repair a file that differs written again (scrub.py)")
    p.add_argument("--repair", action="store_true", help="write each file that differs again from the bundle")
    p.add_argument("--json", action="store_true", help="the report as one JSON document")
    sub.add_parser("quiet", help="one line of counts of what a restart would cut now, for a release loop's window")
    p = sub.add_parser("notice", help="every open page counts down to a restart in --in seconds (a release's warning)")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--in", dest="seconds", type=notice_seconds, metavar="1..3600",
                      help="the restart comes in this many seconds")
    what.add_argument("--clear", action="store_true", help="withdraw the notice (a release called off)")
    p = sub.add_parser("open")
    p.add_argument("--ttl", type=int, default=600)
    p.add_argument("--code-only", action="store_true")
    p.add_argument("--base", help="the studio's public address, such as https://HOST/PREFIX/lineinfo, to print "
                                  "the link there and not on 127.0.0.1")
    # No --person: no link signs in a person who exists, so their workspace is theirs alone
    who = p.add_mutually_exclusive_group()
    who.add_argument("--label", help="a shared studio: the link signs in a new person with this label")
    who.add_argument("--owner", action="store_true",
                     help="the link signs in the owner, also on a shared studio (the installer's link)")
    p = sub.add_parser("invite", help="a link with which people sign up with a username and a password")
    p.add_argument("--uses", type=invite_uses, metavar="1..10000",
                   help="how many people may sign up with the link (default 1); never unlimited. For a link many "
                        "will use, set max_people_per_day in install.json as its daily bound, and max_people under "
                        "10000, the most accounts the studio holds")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--label", help="your note of whom the link is for, shown by --list")
    who.add_argument("--list", action="store_true", help="the invites sent, newest first: id, state "
                                                         "(open, used, withdrawn, expired), person and expiry")
    who.add_argument("--revoke", metavar="ID", help="withdraw an unused invite by its id (--list shows them), so "
                                                     "it can never be used")
    who.add_argument("--pause", action="store_true", help="stop every sign-up at once, on every link, until "
                                                          "--resume; no invite is spent or withdrawn")
    who.add_argument("--resume", action="store_true", help="take sign-ups again after --pause")
    who.add_argument("--public", nargs="?", const="", metavar="N|off",
                     help="the public invite, whose link every visitor's Welcome shows: N lets anyone register "
                          "until N accounts in all are made through it (a new N raises or lowers that and makes "
                          "a new link), off withdraws it, and --public alone prints the counts")
    p.add_argument("--days", type=int, default=7, choices=range(1, 8), metavar="1..7",
                   help="how long the link waits to be used (default 7)")
    p.add_argument("--base", help="the studio's public address, such as https://HOST/PREFIX/lineinfo; kept "
                                  "for the next invite")
    p = sub.add_parser("people", help="the studio's people, activity and workspace usage")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--forget", metavar="PERSON", help="sign this person out and remove their workspace "
                                                         "(an id, or a label no other person has)")
    action.add_argument("--remove-workspace", metavar="PERSON", help="remove this person's workspace (an id, "
                                                                   "or a label no other person has)")
    action.add_argument("--suspend", metavar="PERSON", help="sign this person out and refuse their sign-in, "
                                                           "stop their serve, and keep their data until "
                                                           "--resume or --forget")
    action.add_argument("--resume", metavar="PERSON", help="let a suspended person sign in again")
    action.add_argument("--erase-orphans", action="store_true", help="the workspaces whose person the registry "
                                                                    "no longer holds; with --yes, erase them")
    action.add_argument("--load", action="store_true", help="a personal studio's load: its front's counters, its "
                                                           "children's starts, the free disk and a health line")
    action.add_argument("--activity", action="store_true", help="a personal studio's activity log: one line per "
                                                               "operation, naming nobody, with its times")
    action.add_argument("--memory-max", metavar="SIZE", help="the memory all persons together may use, such as "
                                                            "24G (0: three quarters of the box's), kept in "
                                                            "install.json; from the studio's next start. Under "
                                                            "5G a preview's visitors cannot build")
    action.add_argument("--isolation", choices=("required", "off"),
                        help="required: start no person's serve without its own filesystem view, CPU share and memory "
                             "cap, under a cap on all persons together, as a fresh install with a workspace per person "
                             "does; off: start them without those, kept in install.json as false (the studio's "
                             "KSCOPE_REQUIRE_PERSON_ISOLATION=1 still requires it); from the studio's next start")
    action.add_argument("--more-invites", nargs="+", metavar=("N", "PERSON"),
                        help="let PERSON (an id, or a label no other person has) make N more invites of their own, "
                             "1 to 100; with --everyone instead of PERSON, every person now and later "
                             "(install.sh --person-invites sets how many each makes to start with)")
    p.add_argument("--everyone", action="store_true", help="with --more-invites N: every person")
    p.add_argument("--yes", action="store_true", help="confirm the removal of personal data")
    p = sub.add_parser("activity", help="one JSON document of what runs on a personal studio, what waits and how many "
                                        "people are active, naming nobody (activity_page.py draws it)")
    p.add_argument("--hours", type=activity_hours, default=HOURS, metavar=f"1..{HOURS_MAX}",
                   help=f"how far back the operations go (default {HOURS})")
    sub.add_parser("supervisor", help="one JSON line of the supervisor's children, id and reloads and the free disk, "
                                      "for a watcher off the box; it writes nothing")
    p = sub.add_parser("door-snapshots", help="the copies of the front door's folder kept on this box")
    p.add_argument("--restore", metavar="NAME", help="put this snapshot back, with the studio stopped")
    p.add_argument("--yes", action="store_true", help="confirm the restore")
    p = sub.add_parser("releases", help="what the next prune of KG_HOME/releases removes; it writes nothing")
    p.add_argument("--prune", action="store_true", help="remove those folders now, as an update does before its switch")
    p = sub.add_parser("snapshots", help="the data/work pairs kept under KG_HOME/snapshots, with their sizes")
    p.add_argument("--remove", metavar="NAME", help="remove this older pair, kept as <release>.before-<hex>")
    p = sub.add_parser("mcp")
    p.add_argument("client", choices=("claude", "codex"))
    p = sub.add_parser("mcp-headers")
    p.add_argument("server", choices=tuple(installer.TOKEN_FILE))
    p = sub.add_parser("smoke")
    p.add_argument("--preview", choices=installer.PREVIEW_MODES, help="use the proposed preview setting")
    p.add_argument("--retention", choices=("shared", "personal"),
                   help="smoke the proposed retention policy before changing the install")
    p.add_argument("--root", help="a release directory (default KG_HOME/current)")
    p.add_argument("--cpu-only", dest="cpu_only", action="store_const", const=True, default=None)
    p.add_argument("--gpu", dest="cpu_only", action="store_const", const=False)
    p.add_argument("--arch", help="the arch a GPU smoke runs for (default install.json's)")
    p.add_argument("--empty-store", action="store_true", help="an empty store, not a copy of the real one")
    p.add_argument("--personal-kbox", help="the guests' KernelBox as a JSON object of install.json's "
                                           "personal_kbox, {} for none (default install.json's)")
    p.add_argument("--undated-credentials", choices=("on", "off"),
                   help="KernelBox's switch for persons' undated credentials (default install.json's)")
    p.add_argument("--page-only", dest="page_only", action="store_const", const=True, default=None,
                   help="smoke a page-only studio before changing the install (default install.json's)")
    p.add_argument("--no-page-only", dest="page_only", action="store_const", const=False)
    p = sub.add_parser("bake-fastload", help="build a release's fast-load cache before it serves (an update and the "
                                             "installer run it)")
    p.add_argument("--root", help="a release directory (default KG_HOME/current)")
    p.add_argument("--cpu-only", dest="cpu_only", action="store_const", const=True, default=None)
    p.add_argument("--gpu", dest="cpu_only", action="store_const", const=False)
    p.add_argument("--arch", help="the arch to bake for (default install.json's)")
    p.add_argument("--guests", dest="guests", action="store_const", const=True, default=None,
                   help="bake the guests' scheduler folder too (default: where install.json lets visitors build, "
                        "for the current release only)")
    p.add_argument("--no-guests", dest="guests", action="store_const", const=False)
    p = sub.add_parser("delete-kernels", help="the owner's delete of named kernels from the shared workspace")
    p.add_argument("names", nargs="*", help="the kernels' exact names")
    p.add_argument("--from", dest="from_file",
                   help="a file of names, one a line, or a dry run's plan ('-' reads stdin)")
    p.add_argument("--yes", action="store_true",
                   help="delete what the --from plan names (without it, a dry run that prints the plan)")
    p.add_argument("--list", nargs="*", metavar="PREFIX",
                   help="print the kernels whose names start with a PREFIX (all without one), and stop")
    p = sub.add_parser("release-sass-reference", help="build the inline SASS reference in the serve's environment")
    p.add_argument("root", help="the release directory")
    p = sub.add_parser("release-pch", help="build a release's header precompile set in its serve's environment "
                       "(the installer and a hot update run it)")
    p.add_argument("root", help="the release directory")
    p.add_argument("--arch", action="append", required=True, help="an arch the release serves; repeat")
    p = sub.add_parser("starting-kernels", help="install the starting kernels the shared workspace lacks, "
                                                "keeping every kernel it holds")
    p.add_argument("--only", action="append", metavar="NAME",
                   help="just this starting kernel (repeatable), such as demo_saxpy_fma")
    p.add_argument("--arch", help="the arch to build for (default the serve's)")
    p = sub.add_parser("preview-build", help="build the snapshot the door's preview shows, for the current release")
    p.add_argument("--python", help="a Python with Playwright and its Chromium, which the release's own Python "
                                    "leaves out (default the release's)")
    p.add_argument("--timeout", type=float, default=PREVIEW_BUILD_S,
                   help=f"seconds the whole build may take (default {PREVIEW_BUILD_S})")
    p = sub.add_parser("uninstall")
    p.add_argument("--purge", action="store_true")
    p = sub.add_parser("update", help="a hot update (docs/self-hosting.md)")
    p.add_argument("patch", nargs="?", help="a patch from hotupdate.py build ('-' reads stdin)")
    p.add_argument("--repo", help="build the patch here, from this repo (a box that has it)")
    p.add_argument("--commit", help="with --repo: the commit to run")
    p.add_argument("--no-fetch", action="store_true", help="with --repo: no git fetch first")
    p.add_argument("--accept-recipe", action="store_true",
                   help="with --repo: as hotupdate.py build --accept-recipe")
    p.add_argument("--no-restart", action="store_true", help="switch only")
    p.add_argument("--dry-run", action="store_true", help="build and check the release, switch nothing")
    p.add_argument("--bake-only", action="store_true",
                   help="build and check the release and bake its fast-load cache, switch nothing; exit 1 when the "
                        "bake fails (a release window runs it before its countdown)")
    p.add_argument("--verify-all", action="store_true",
                   help="check every shipped file by content, not only the changed ones (reads ~650 MB)")
    p.add_argument("--ready-s", type=float, default=UPDATE_READY_S)
    p.add_argument("--no-systemd", action="store_true", help="a restart starts a background process")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "start": cmd_start, "stop": cmd_stop, "status": cmd_status, "scrub": cmd_scrub,
            "quiet": cmd_quiet,
            "notice": cmd_notice, "activity": cmd_activity,
            "open": cmd_open, "invite": cmd_invite, "people": cmd_people, "supervisor": cmd_supervisor,
            "door-snapshots": cmd_door_snapshots, "snapshots": cmd_snapshots, "releases": cmd_releases,
            "mcp": cmd_mcp, "mcp-headers": cmd_mcp_headers, "smoke": cmd_smoke,
            "rollback": cmd_rollback, "uninstall": cmd_uninstall, "update": cmd_update,
            "delete-kernels": cmd_delete_kernels, "starting-kernels": cmd_starting_kernels,
            "preview-build": cmd_preview_build, "release-pch": cmd_release_pch,
            "release-sass-reference": cmd_release_sass_reference,
            "bake-fastload": cmd_bake_fastload}[a.cmd](a)


if sys.modules.setdefault("kernelgod", sys.modules[__name__]) is not sys.modules[__name__]:    # see the top
    raise ImportError("a module that kernelgod imports imported it by name while it loaded, and so made a second copy")
if __name__ == "__main__":
    sys.exit(main())
