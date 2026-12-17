"""Shared constants, path/settings helpers, sizing, and facade lookup for the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import calendar
import json
import os
import re
import secrets as _secrets
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import hotupdate
import installer


def _kg():
    """The kernelgod module. It holds the state a run changes (_SUBREAPER, _LOOPBACK_OPENER, _drain_held) and the
    names a test replaces, so the _kg_* modules read those through it. kernelgod.py registers itself under this
    name when it runs as a script, so a process has one such module however the file was started."""
    return sys.modules["kernelgod"]


UNIT = installer.UNIT
SERVE_PORT, VIEWER_PORT, KBOX_PORT = installer.SERVE_PORT, installer.VIEWER_PORT, installer.KBOX_PORT
START_WAIT_S = installer.START_WAIT_S             # the installer's start waits as long, plus a margin
SEED_KERNELS = ("complex_math", "gemm", "loopy")  # app.py SEED_KERNELS: the example kernels
SEED_ARCH = "sm_90a"                              # app.py SEED_ARCH, TUTORIAL_ARCH
SEEDED, SEED_FAILED = ".seeded", ".seed-failed"   # in the store: the seed finished / stopped
SEEDING = ".seeding"     # in the store while a supervisor seeds it: its pid, which a reload waits out
STOP_WAIT_S = 10                                  # a child's group gets this long after SIGTERM
DESCENDANT_WAIT_S = 5                             # and what is left under the supervisor, this long
SUPERVISOR_STOP_S = 45                            # `cudaexplorer stop` waits this long, then SIGKILLs
RELOAD_ACK_S = 60                                 # `cudaexplorer update` waits this long for a reload to begin
UPDATE_READY_S = 300                              # and this long for the reloaded serves to answer
# A release's drain of the serve (drain_serve) waits this long at most: the longest GPU call a person may make
# (60 s), so a call that began before the drain can finish, and no longer, because the serve refuses people's
# new work meanwhile.
DRAIN_MAX_S = 60
DRAIN_POLL_S = 1                                  # its reads of the serve's status while work is held
DRAIN_CONFIRM_S = 5                               # and the second empty read, this long after the first
DRAIN_READ_S = 5                                  # one status read's limit
# One drain at a time holds the lock beside the drain file (drain_serve); another waits this long for it, then
# restarts without a drain of its own. The bundle installer's `cudaexplorer stop --drain` must fit in its 180 s.
DRAIN_LOCK_WAIT_S = 60
# Set by a process that holds the drain for the `cudaexplorer start` it runs itself (start_env): that start's own
# drain is already in place, so it neither waits for the lock nor drains again. Its value is the holder's pid.
DRAIN_HELD_ENV = "KG_DRAIN_HELD"
BACKOFF_MAX_S = 60                                # a restart's delay doubles up to this
STEADY_S = 60                                     # a child up this long restarts after 1 s again
EX_CONFIG = 78                                    # a refusal no restart can fix (the unit's
                                                  # RestartPreventExitStatus)
SERVE_SCHEMA = "lineinfo-split/serve-status@1"    # serve/status.py: every status reply carries it
# sass-isa/viewer/index.html's title, then the one before it, for this CLI judging an older viewer (a hot
# update back to an older commit, or `status` while an older release still runs after `update --no-restart`). The
# page keeps the old bytes in a comment for the older releases' CLIs, which judge a hot update onto this one.
VIEWER_MARKS = (b"<title>SASS Encyclopedia", b"<title>ISA Viewer")
DOOR_MARK = 'data-kernelgod-door="{}"'            # in this supervisor's sign-in page
# The preview's snapshot (docs/self-hosting.md): `cudaexplorer preview-build` makes it in KG_HOME/preview for the
# current release, and the door shows it while install.json's preview is not off and it matches the release. A
# release may come with its own, KG_HOME/previews/<its door_preview.inputs_hash>, which a release loop can place
# before the update switches. That one is read first, so a switch and a rollback each find their own release's
# snapshot.
PREVIEW_DIR = "preview"
PREVIEWS_DIR = "previews"
# the builder's own bound (--timeout): cold builds took 53 to 78 s on a quiet box and over 120 s at load 93
PREVIEW_BUILD_S = 300
PREVIEW_OVERRUN_S = 60           # how long past --timeout a builder may run before it is stopped from outside
PREVIEW_STOP_S = 20              # how long a builder told to stop has for its own cleanup before it is killed
PREVIEW_BUILD_MEMORY = "10G"     # its cgroup's memory.peak was 7054 MiB in a measured build
# A release's fast-load bake before it serves (bake_fastload): the script in its tree, its scope's MemoryMax and its
# bound, both the installer's (with the measured bake they rest on), and its log in KG_HOME/logs
FASTLOAD_BAKE_SCRIPT = "repo/studio/cloud/selfhost/fastload_bake.py"
FASTLOAD_BAKE_MEMORY, FASTLOAD_BAKE_S = installer.FASTLOAD_BAKE_MEMORY, installer.FASTLOAD_BAKE_S
FASTLOAD_BAKE_LOG = "fastload-bake.log"
BAKE_KILL_S = 10                 # how long `timeout` in the bake's scope waits after its SIGTERM before SIGKILL
# "{open}" is owner_open_command's, escaped for the page
LOGIN_HINT = ("It is the <code>owner</code> key of <code>~/.config/cudaexplorer/studio.json</code> "
              "on the box that runs this studio. <code>{open}</code> there prints a "
              "one-time link instead.")
_SUBREAPER = False                                # orphans of our children are reparented to us
_OWN: "set[int]" = set()                          # child pids a Popen of ours will reap


#: how long the supervisor waits for nvidia-smi to name the GPU, once, before its door serves (read_gpu_name)
GPU_NAME_S = 5.0


# where a system CUDA install lives: CUDA X.Y in SYSTEM_CUDA-X.Y and a link to the default one at
# SYSTEM_CUDA. The release ships no Nsight Compute, so Profile uses the system's (system_ncu).
SYSTEM_CUDA = "/usr/local/cuda"


GiB = 1 << 30
# The serve size an operator may set in the launcher's environment; child_env drops every other
# KSCOPE_ name, and without it the box's own size decides it (box_sizes).
OPERATOR_SIZES = ("KSCOPE_MAX_PARALLEL_OPS",)
# The free-disk floors of an install whose people share one disk with the door's own files, in GiB:
# under the first the door makes no new account, under the second a person's serve stores nothing new.
# install.json's signup_free_gib and growth_free_gib change them, and 0 turns one off.
SIGNUP_FREE_GIB, GROWTH_FREE_GIB = 20, 5
# The operator's settings for signed people, which the supervisor passes to the serve when the launcher's environment
# sets them, because child_env drops every KSCOPE_ name: the op slots kept for them (KernelScope's
# worker_pool.person_ops; 0 switches them off), each one's memory cap in a personal serve (person_cgroups.py), each
# one's hourly budget of builds and shared-GPU runs at the personal front (person_budget.py; 0 switches one off), and
# each one's request rate there (person_rate.py; "RATE,BURST", or 0 for none; unset is the front's own default).
# Whether people's serves must be isolated (PERSON_ISOLATION) is passed on its own, because install.json can require
# it too (person_isolation).
OPERATOR_PERSON_SETTINGS = ("KSCOPE_PERSON_OPS", "KSCOPE_PERSON_MEM_MAX", "KSCOPE_PERSON_BUILDS_PER_HOUR",
                            "KSCOPE_PERSON_GPU_RUNS_PER_HOUR", "KSCOPE_PERSON_REQUEST_RATE")
# The personal front's fail-closed switch (KernelScope's serve/people.py:PersonalFront): "1" starts no person's serve
# without its own filesystem view and its CPU share and memory cap, under a cap on all persons together, "0" or unset
# starts it without them, and any other value refuses the front's start. install.json's ISOLATION_KEY, true, requires
# it as well, so the choice survives the unit's rewrite at every start: a fresh install with a workspace per person
# writes true (installer.isolation_choice), and `cudaexplorer people --isolation off` writes false, which requires nothing.
PERSON_ISOLATION, ISOLATION_KEY = "KSCOPE_REQUIRE_PERSON_ISOLATION", "require_person_isolation"
# The two of them the serve refuses to start on unless each is a whole number (person_budget.py:_per_hour), so a typo
# would stop the whole front at every start: the supervisor passes one on only when it is such a number (whole_number)
# and otherwise says so and leaves it out, so the serve keeps its default.
PERSON_BUDGET_SETTINGS = ("KSCOPE_PERSON_BUILDS_PER_HOUR", "KSCOPE_PERSON_GPU_RUNS_PER_HOUR")


# The directories only the operator can name, which the supervisor hands the serve alone when the
# launcher's environment sets them, because child_env drops every KSCOPE_ name.
# KSCOPE_KBOX_BUNDLE_DIR is the built KernelBox bundles a page user deploys for "My Modal GPU"
# (python -m kernelbox.page_bundle build --out DIR); unset, the serve offers none.
# KSCOPE_H5_ROOTS is the directories (os.pathsep between them) a plan may bind h5 inputs and references from
# beside the serve's own (KernelScope's launch/roots.py allowed_roots), so a suite's captured cases need no
# copy into the workspace; a person's own workspace never reads them, and a page-only studio gets none
# (PAGE_ONLY_DROPS), because there every signed person shares the one serve.
OPERATOR_PATHS = ("KSCOPE_KBOX_BUNDLE_DIR", "KSCOPE_H5_ROOTS")
# the operator paths a page-only studio's serve never gets: a host-read root its guests would all read
PAGE_ONLY_DROPS = ("KSCOPE_H5_ROOTS",)
# The KernelBox settings an operator may set in the launcher's environment, which the supervisor hands
# the KernelBox child alone, because child_env drops every KBOX_MCP_ name; unset, KernelBox's default
# holds. KBOX_MCP_PERSON_GPU_CAP is each person's share of the persons' token's GPU caps.
OPERATOR_KBOX = ("KBOX_MCP_PERSON_GPU_CAP",)
# The most GPU time one person's launch, and one person's GPU call, may take on the install's one
# KernelBox, which an operator may set in the launcher's environment. child_env drops every
# KBOX_MCP_ name, so the supervisor hands these to the KernelBox child alone (person_limits), and unset,
# KernelBox's defaults (10 s, 60 s) hold.
OPERATOR_PERSON_LIMITS = ("KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S", "KBOX_MCP_PERSON_GPU_CALL_MAX_S")
# The most milliseconds any one phase of a Power run may take on the install's KernelBox (its setting
# phased_max_phase_ms). Set, KernelBox runs Power as a quick estimate: the measured phase alone, with no
# settle wait, no cool-down and no idle baseline, and warm-ups cut to the cap's time. On a public,
# page-only GPU studio, where everyone shares the one GPU (shares_gpu), it is SHARED_PHASE_MAX_MS unless
# the operator sets it in the launcher's environment, because there a default Power press held the GPU for
# up to 2.6 s and a Power Compare for about 21 s, and 0.9 s and 3.6 s of phases were still too long. At 200 ms a press is 0.2 s of phases and a Compare, 2 rounds of them, 0.8 s
#. The operator's value 0 removes the cap there. On an owner's own box
# it is unset unless the operator sets it, so KernelBox's own bounds hold, and that includes a studio whose
# invited people run on its KernelBox: an owner who invites people should set it. child_env drops the
# name, so only the KernelBox child gets it, and only a value KernelBox takes (phase_cap).
PHASE_CAP_ENV = "KBOX_PHASED_MAX_PHASE_MS"
SHARED_PHASE_MAX_MS = 200
# KernelBox's worker turns the driver's HMM off for its own process where the driver lets it, and starts on a GPU
# whose driver still lets a kernel reach the worker's host memory only where the operator set this to "allow" in the
# launcher's environment, for a box that runs only its owner's kernels (docs/self-hosting.md "Kernels and the host's
# memory (HMM)"). While it is set, a person's kernel is refused on every GPU whose driver has HMM on. child_env drops
# the name, so only the KernelBox child gets it (host_memory_setting). A page-only studio's never does: there signed
# people's kernels can reach KernelBox through the shared serve, whose KernelBox token is not of the person tier, so
# KernelBox could not tell theirs from the owner's.
HOST_MEMORY_ENV = "KBOX_WORKER_PAGEABLE_ACCESS"
# How KernelBox's workers confine themselves (studio/kernelbox/src/confine.c). A storeless KernelBox, as every
# install's is, starts a worker only under its Landlock rule set on every thread, which needs Landlock version 8
# (Linux 7.0 has it), unless its environment says "on" (the rule set from Landlock version 6, and otherwise go on
# unconfined) or "off". child_env drops the name, so only the KernelBox child gets it (worker_confine_setting): an
# install for its owner alone gets "on", so an older kernel keeps the owner's GPU runs, and an install whose people
# run kernels gets none, whatever its launcher says.
WORKER_CONFINE_ENV = "KBOX_WORKER_CONFINE"
# KernelBox's deploy-wide compute-sanitizer settings (studio/kernelbox/ENV_VARS.md): the first names the sanitizer and
# puts every worker but an NCU profile's or a coredump run's under it (_worker_spawn._spawn_worker_daemon), and the
# other two choose its tool and its log, which alone start no sanitizer. Its
# worker keeps both layers of its Landlock rule set, but the sanitizer's own process holds at most the outer layer and
# no system call filter, and the worker can send it anything over their connection. So they are the KernelBox child's
# alone too, and only an install for its owner alone gets them (worker_confine_setting).
WORKER_SANITIZER_ENVS = ("KBOX_WORKER_SANITIZER", "KBOX_WORKER_SANITIZER_TOOL", "KBOX_WORKER_SANITIZER_LOG")
# why worker_confine_setting leaves them out there, after their names in its WARNING line: SANITIZER_LEFT_OUT when the
# sanitizer itself is named, and SANITIZER_SETTINGS_LEFT_OUT when only its tool or its log is
SANITIZER_LEFT_OUT = ("is not given to a KernelBox that runs people's kernels, because it would run every person's "
                      "worker but an NCU profile's or a coredump run's under compute-sanitizer, whose own process "
                      "holds no system call filter")
SANITIZER_SETTINGS_LEFT_OUT = ("is not given to a KernelBox that runs people's kernels, which gets none of the "
                               "deploy-wide compute-sanitizer's settings (without KBOX_WORKER_SANITIZER no worker "
                               "runs under it anyway)")
# The limits an owner may raise for their own work, by hand in install.json (installer.OPERATOR_LIMITS names the
# keys and their ranges), as the settings each becomes: the KernelBox child's names, then the serve's.
# No person gets a raised limit. KernelBox holds its person tier to its constants whatever these are,
# the serve's two names are not marked personal, so they cross into no person's serve
#, and a page-only studio, where signed people share the one serve, is given
# none (operator_limits).
OPERATOR_LIMITS = {
    "limit_eval_timeout_s": (("KBOX_MCP_EVAL_TIMEOUT_MAX_S",), ("KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S",)),
    "limit_run_total_bytes": (("KBOX_MCP_MAX_OUTPUT_BYTES",), ("KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES",)),
}
# the serve's own default, kept on a box too small for more (worker_pool._max_parallel_ops)
MIN_PARALLEL_OPS = 3
# The ISA viewer's memory, apart from KernelScope's (viewer_memory). KG_VIEWER_MEM_MAX in the launcher's
# environment sets its cap, a size like 11G (0 is no cap). Unset, the cap is a third of the memory this
# process may use (box_cpus_and_mem: the box's, cut to its cgroups' limits), never under VIEWER_MEM_MAX,
# never over VIEWER_MEM_TOP and never over what every arch the release ships needs in full use
# (viewer_full_use). What the viewer needs grows with the arches people use at once, so under the top
# the cap grows with the box: 8 GiB of its own refused engine starts on a 59 GB box with several
# persons, and past full use more would only sit unused. This cap and the persons' shared
# cap (three quarters of the box, person_cgroups.py) are ceilings, not reservations, so together they
# can pass the box's memory. Two people on the two largest arches, both building their Atlas at once,
# already fill the viewer's ceiling where the top binds (VIEWER_MEM_TOP), and its idle sweep (memory.py
# release_idle) gives back what nobody used for 10 minutes. On a systemd box the viewer runs in a scope of its own
# with that MemoryMax (child_scope), so the kernel stops the viewer, never KernelScope, if it ever
# gets there, and the viewer keeps itself VIEWER_MEM_HEADROOM below it (its memory_max,
# sass-isa/viewer/server/memory.py), because what the requests running at that moment load can pass
# its own ceiling between its checks: four users in full use at once peaked 2.06 GiB over it. The least
# cap, 11 GiB, leaves the viewer 8 of its own, which holds the largest arch in full use, its two engines
# (about 1.9 GiB each) beside the process's own 2.6 GiB, with another arch's atlas. Below about 7 GiB of
# its own, those two engines stop each other on every request: 100 requests took 367 s at 6 GiB, against
# 7 s with no ceiling.
VIEWER_MEM_MAX = 11 << 30
VIEWER_MEM_HEADROOM = 3 << 30
# The most the default cap may be, 14 GiB, so at most 11 GiB of the viewer's own. It binds on a box with more than three times it
# (42 GiB) while every arch in full use needs more than 11 GiB, which today's schemas pass by far. A load
# test measured 15.28 GiB for two people on the two largest arches with both Atlas builds in progress.
# Under 14 GiB the second of those builds gets room from what nobody holds
# (memory.py make_room), or is refused with a sentence that names what holds the memory.
VIEWER_MEM_TOP = 14 << 30
# the viewer process's own memory beside what its arches load (docs/SERVER.md "Memory")
VIEWER_PROCESS = int(2.6 * GiB)
# What one arch holds in full use, as the names of memory.py's estimates (bytes per byte of the arch's
# schema.json), each with how many of it the arch holds: its parsed schema, its Atlas inputs, its
# Encoding lab index and two `sass serve` engines, the decoder's and the assembler's, each holding
# its own parsed copy
VIEWER_FULL_USE = {"CTX_PER_BYTE": 1, "ATLAS_PER_BYTE": 1, "LAB_PER_BYTE": 1, "ENGINE_PER_BYTE": 2}
# The GPU jobs the install's KernelBox runs at once (its --gpu-concurrency), whatever the GPU count.
KBOX_GPU_CONCURRENCY = 1
# KernelBox's CPU memory (kbox_memory): its server, which holds the results of recent GPU runs
# and the requests it is reading, and what it starts (CUDA workers, profilers, nvdisasm). It should
# need a few GiB, so needing more means something went wrong.
# KG_KBOX_MEM_MAX in the launcher's environment sets the cap (0 is no cap). Unset, it is 16 GiB, and
# 6 GiB on a page-only studio, which several people share. On a systemd box KernelBox
# runs in a scope of its own with that MemoryMax (child_scope), so past it the kernel stops a process
# of KernelBox's, never the supervisor, the door or a person's serve. When the process stopped is
# KernelBox's server, every run it held fails and the supervisor starts it again (tick); when it is an
# nvdisasm, a worker or a profiler, only that run fails.
KBOX_MEM_MAX = 16 << 30
KBOX_PAGE_ONLY_MEM_MAX = 6 << 30
# The share of that cap the finished results KernelBox keeps for their callers may hold, a quarter
# (kbox_env, KBOX_MCP_BATCH_RESULT_MAX_BYTES), so results nobody read do not pile up
KBOX_RESULTS_SHARE = 4
# The sub-clients the install's KernelBox keeps apart at once (its KBOX_MCP_SUBCLIENT_MAX). A person
# takes one, the client id their own KernelBox credential names (KernelScope's
# private_remote.person_kbox), whatever their serve sends. An id holds its place
# for an hour after its last call, and once the places are full a new id takes the place of the one
# seen least recently, which loses nothing by it (MCP_AUTH.md), so the number bounds memory
# and never who gets in. The front is designed for 100 people connected and has no count of its own to size this from, so this is
# twice that number, with room to spare.
KBOX_PEOPLE_LIVE = 256
# The persons' token is every person's, so KernelBox's caps on it count all people together.
# Each person may hold KernelBox's share per person, 3 GPU jobs running or waiting
# (KBOX_MCP_PERSON_GPU_CAP), so the token's cap is six full shares: more than the 4 people on the
# GPU at once that the front is built for (100 connected, 10 working, 4 on the GPU). It is not more, because every job let in waits for all those ahead of it on
# the one GPU, and a person's call may hold the GPU for up to a minute: 18 such jobs are 18 minutes,
# about as long as KernelScope's client waits for a queued run (kbox_client._granted) before it gives
# up and cancels. A person's call past the cap is refused by KernelBox and waits outside the line in
# their serve, which sends it again every 2 to 4 s, for at most 5 minutes, until a place frees
# (kbox_client.waiting_for_a_place): people's calls hold the GPU for a median of 0.29 s, so a burst
# waits seconds, and the line itself never grows past this cap, so no call let in times out behind it.
# Past the 5 minutes the person is told the line stayed full and for how long they waited.
KBOX_PERSONS_GPU_CAP = 18
# KernelBox's queue depth counts the waiting jobs of one class (people's or agents') from every
# caller, the owner's token and its agents too (on a plain queue, all waiting jobs). All the persons'
# jobs can wait there while the owner's run holds the GPU, so the depth is 10 places more, for the
# owner's own work: the persons' cap binds before it unless the owner has more than 10 jobs waiting.
KBOX_MAX_QUEUE = KBOX_PERSONS_GPU_CAP + 10


#: waits for it, and before a start, where the front door is not up until it ends.
LIBRARIES_UPDATE_S, LIBRARIES_START_S = 300.0, 60.0




STAMP_KEYS = ("KSCOPE_DEPLOY_HOST", "KSCOPE_DEPLOYED_AT", "KSCOPE_RELEASE_NAME", "KSCOPE_RELEASE_SHA",
              "KSCOPE_BUILT_AT")



# what makes a request worth stealing: the owner token, a KernelBox token, or the owner's signature (signed_owner)
CREDENTIAL_HEADERS = ("authorization", "x-kscope-actor-sig")
_LOOPBACK_OPENER = None


# The start of the owner console's actor at the serve (KSCOPE_OWNER_CONSOLE_ACTOR). Each supervisor
# adds a random part (Supervisor.console_actor), so no user name a gateway signs can be it; the door
# signs only "owner" and "guest-<id>" for a browser, so only the supervisor, which holds the
# signing key, signs it. A public serve answers its owner console's ops
# (page_surface.py:OWNER_CONSOLE_OPS) for it alone.
CONSOLE_ACTOR = "owner-console"
# What a delete of kernels must say, so a stray call or a dry run's body deletes nothing.
DELETE_CONFIRM = "delete these kernels"
DELETE_MAX = 500
# What a console call that timed out says may have happened, for an op with words of its own: a delete
# is seen again by its dry run. Any other op is asked again.
_LATE_WORDS = {"artifact_delete": "the delete may still finish; run the dry run again to see"}
# The guest prefix of a person's user name at the serve (frontdoor.py:Door._proxy signs guest-<id>).
GUEST_PREFIX = "guest-"


# 127.0.0.1 and 0.0.0.0, and in tcp6 :: and ::ffff:127.0.0.1
LOOPBACK_LISTEN = {"0100007F", "00000000", "00000000000000000000000000000000",
                   "0000000000000000FFFF00000100007F"}



# The client id the supervisor's own calls with the persons' token go as: a person-tier call needs a
# sub-client of its own (kernelbox/mcp/auth.py), and one fixed id keeps the probes to one client.
PROBE_CLIENT = "kernelgod-probe"



SMOKE_KERNEL = "__global__ void kg_smoke(float *x) { x[threadIdx.x] *= 2.0f; }\n"




# A log line names a person by their id at most (never their username), and it may outlive their delete by a bounded
# time only (studio/cloud/docs/PERSON_DATA.md): each log is copied aside once a day and its copies go after this many
# days, so a line lives at most LOG_KEEP_DAYS + 1 days. The account page says so (frontdoor.py:ACCOUNT_HTML).
LOG_KEEP_DAYS = 14


# What a release script may leave in the studio user's home before a full install: a copy of the root store, and
# of ~/.config/cudaexplorer, whose studio.json holds a deleted person's revoked agent token. They age out here too, so that holds whether or not another release comes.
BACKUP_RE = re.compile(r"(?:store|config)-backup-(\d{8}T\d{6}Z)")




_drain_held = False                               # this process holds a drain now, inside drain_serve



#:   scan's own rule for a loopback URL with a port still refuses that address in any reply but a page file.
NOT_FOR_BUILDER = (*STAMP_KEYS, "KBOX_MCP_URL")



# copy from its last visit: quiet reads the status again, QUIET_GAP_S apart, QUIET_READS times at most
QUIET_FRESH_MS = 5000
QUIET_READS, QUIET_GAP_S = 4, 1.0




INVITE_BASE_FILE = "invite_base"




INVITE_USES_MAX = 10_000          # the most people one link signs up (frontdoor.py INVITE_USES_MAX)



# `cudaexplorer people --load`: the wait past which a kind of action is trouble, and how long the command waits for the
# door's answer.
LOAD_WAIT_S = 60.0
LOAD_ASK_S = 150
# The kinds of action the front's counters count by, serve/admission.py KINDS (a test holds the two equal): a count
# under any other name is dropped. And of them the kinds whose long waits are trouble: not an agent's, which waits
# behind people's own actions by design
LOAD_KINDS = ("start", "page", "install", "read", "build", "action", "agent")
LOAD_WAIT_KINDS = tuple(kind for kind in LOAD_KINDS if kind != "agent")
LOAD_SEEN = "run/load-seen.json"    # under KG_HOME (run/ goes with an uninstall): what the last look read, counts only
LOAD_SEEN_MAX = 1 << 16
# The front samples the people's memory once a minute (people.py _write_tally), traffic or none: a period older than
# this with no sample has no per-person cgroups, so nothing measures or guards the people's memory.
LOAD_UNMEASURED_S = 180



# (Supervisor.hooks().status), so a door slower than this is itself what a watcher should hear of.
SUPERVISOR_ASK_S = 10



#: person_cgroups.guests_refusal): their 2.5 GiB comes out of that cap, and at least as much must stay for people
GUEST_BUILDS_PEOPLE_MIN = 5 << 30



#: it to 0 rather than replacing time.sleep, which is the whole process's
SERVED_POLL_S = 1
#: how long after its prune an update waits before any child can start: more than rsi_core.identity's racy window
#: (RACY_NS, 100 ms) and a clock tick (_prune_before_start)
PRUNE_SETTLE_S = 0.25





def home() -> Path:
    return installer.home_dir(None)


def owner_open_command() -> str:
    """The command that prints a new owner sign-in link for this installation, which the door names: the
    `cudaexplorer` launcher when it runs this KG_HOME, else the launcher told this KG_HOME, as the launcher reads it."""
    cmd = "cudaexplorer open --owner"
    here = _kg().home()
    if installer.launcher_home(installer.launcher_path()) == str(here):
        return cmd
    return f"KG_HOME={shlex.quote(str(here))} {cmd}"


def config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "cudaexplorer"


def settings() -> dict:
    p = _kg().config_dir() / "install.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def runs_personal(cfg: dict) -> bool:
    """Whether the install runs retention personal: install.json's ``retention``, else the default
    for an install that records none (installer.DEFAULT_RETENTION)."""
    return installer.runs_personal(cfg)


def personal_kbox_env(cfg: dict, ports: dict, person_tokens: Path, then: str = "nothing was started") -> dict:
    """The serve's names for its guests' KernelBox (serve/zygote.py:person_kernelbox): the install's
    own on ``ports["kbox"]`` with the persons' token of ``person_tokens`` (installer.shared_personal_kbox,
    installer.person_token), which must be none of this install's own KernelBox tokens. Empty for an
    install whose guests have none, whose personal forks are then GPU-off, and refused by name, so
    nothing starts, when the token is wrong."""
    own = _kg().config_dir() / installer.KBOX_TOKENS
    if not installer.shared_personal_kbox(cfg):
        return {}
    try:
        url, token = f"http://127.0.0.1:{ports['kbox']}/mcp", installer.person_token(person_tokens, own)
    except installer.Refused as exc:
        print(f"cudaexplorer: {_kg().refusal_text(exc)}: rerun the installer, which makes a new persons' token, "
              f"so {then}", file=sys.stderr, flush=True)
        raise SystemExit(_kg().EX_CONFIG) from None
    return {"KSCOPE_PERSONAL_KBOX_URL": url, "KSCOPE_PERSONAL_KBOX_TOKEN": token}


def say(msg: str) -> None:
    print(f"cudaexplorer: {msg}", flush=True)


def preview_arch(cfg: dict) -> str:
    """The arch the preview's kernel is built for: install.json's own `arch`, so a visitor reads the SASS of the
    GPU a person gets here, and SEED_ARCH for a cpu-only install or one whose install.json names none or no arch
    of the snapshot's form. The door's load and `preview-build` both ask here, so they reckon one inputs hash."""
    import door_preview
    arch, why = door_preview.checked_arch(None if cfg.get("cpu_only") else cfg.get("arch"))
    if why:
        _kg().say(f"install.json's arch {why}")
    return arch


def preview_snapshot(root: Path, cfg: dict, gpu_name: str = "GPU") -> "tuple[object, str]":
    """The snapshot the door shows for install.json's ``preview`` with the release at ``root``, or None, and one
    plain line for the log and `cudaexplorer status`. The snapshot is marked with what a person who registers here
    gets (preview_gpu, with ``gpu_name`` as read_gpu_name gave it). It fails closed: a snapshot that is missing,
    cannot be read or was built from other inputs than this release's (door_preview.inputs_hash) shows no preview,
    nor does a "public" one the installer would refuse (installer.preview_choice), as after install.json's
    registration went from "invite" to open by hand, nor one whose registration or line on how to ask for an invite
    the installer would refuse, and the line says why. The snapshot is the release's own
    (KG_HOME/previews/<inputs hash>) when there is one, else KG_HOME/preview's."""
    mode = cfg.get("preview") or "off"
    if mode == "off":
        return None, "off"
    if mode not in installer.PREVIEW_MODES:
        return None, f"none is shown: install.json's preview is {mode!r}, not off, public or link"
    # a missing key reads as open, and a value other than open or invite, which the installer refuses
    # (installer.registration_choice), shows no preview, and with none the door takes no sign-up without an invite
    # (frontdoor.py Door._join's open_door)
    registration = cfg.get("registration", "open")
    if registration not in installer.REGISTRATIONS:
        return None, f"{mode}, but none is shown: install.json's registration is {registration!r}, not open or invite"
    why = installer.registration_contact_problem(cfg.get("registration_contact", ""))
    if why:
        return None, f"{mode}, but none is shown: install.json's registration_contact {why}"
    # a value the installer refuses (installer.invite_opens_choice) shows no preview, rather than stop the door's start
    # (frontdoor.show_preview refuses it)
    opens = cfg.get("invite_opens", "preview")
    if opens not in installer.INVITE_OPENS:
        return None, f"{mode}, but none is shown: install.json's invite_opens is {opens!r}, not preview or signup"
    retention = "personal" if installer.runs_personal(cfg) else "shared"
    if installer.public_preview_unguarded(mode, bool(cfg.get("page_only")), retention, registration):
        why = ("which is not page-only; rerun the installer with --page-only" if retention == "personal" else
               "where everyone who registers shares one workspace; rerun the installer with --retention personal")
        return None, (f"public, but none is shown: anyone could register on this studio, {why}, with --registration "
                      "invite, or with --preview link")
    import door_preview
    try:
        # inside: a release it cannot hash shows no preview. The arch is the install's, as `preview-build` passes it
        inputs = door_preview.inputs_hash(root / "repo", _kg().preview_arch(cfg))
        own = _kg().home() / PREVIEWS_DIR / inputs
        snap = door_preview.load(own if own.is_dir() else _kg().home() / PREVIEW_DIR, inputs)
    except (OSError, ValueError, TypeError) as exc:         # TypeError: a garbled starting list
        return None, f"{mode}, but none is shown: {exc}; `cudaexplorer preview-build` builds one for this release"
    gpu = _kg().preview_gpu(cfg, gpu_name)
    builds = _kg().previews_build(cfg)
    try:
        snap = snap.for_box(gpu, _kg().serve_arch(cfg), builds=builds, shares=_kg().shares_links(cfg))
    except ValueError as exc:
        return None, f"{mode}, but none is shown: {exc}"
    return snap, (f"{mode}, on the kernel {snap.kernel}, " + ("no GPU for a person" if gpu is None else f"on {gpu}")
                  + (", where a visitor may compile one file" if builds else "")
                  + (", sign-up by invite only" if mode == "public" and registration == "invite" else ""))


def previews_build(cfg: dict) -> bool:
    """Whether the preview's visitors may compile one file each (installer.preview_builds_choice): the door sends
    their builds on, and the serve's people front starts its guest serve (--preview-builds)."""
    return cfg.get("preview_builds") is True and installer.runs_personal(cfg) and (cfg.get("preview") or "off") != "off"


def shares_links(cfg: dict) -> bool:
    """Whether people may share one kernel by a link a visitor opens as a compile-only guest
    (installer.share_links_choice): the serve's people front keeps the links (--share-links), and the door sends a
    visitor's read of one on."""
    return cfg.get("share_links") is True and _kg().previews_build(cfg) and cfg.get("preview") == "public"


def preview_gpu(cfg: dict, gpu_name: str) -> "str | None":
    """What the preview's GPU chip says a person who registers here gets (door_preview.Snapshot.for_box): None when
    they get no GPU, which is a cpu-only install and a personal one whose guests have no KernelBox
    (installer.guests_gpu says GUESTS_OFF_GPU: the people an invite brings are its guests), else ``gpu_name``."""
    if cfg.get("cpu_only") or installer.guests_gpu(cfg) == installer.GUESTS_OFF_GPU:
        return None
    return gpu_name



def read_gpu_name() -> str:
    """The first GPU's name as nvidia-smi gives it, or plain "GPU" when it cannot say within GPU_NAME_S. The
    supervisor asks once, before its door serves, and every reload reuses the answer, so the preview never makes a
    signed-in person wait on nvidia-smi.

    An nvidia-smi that has not answered by then is killed and left behind, never waited for: one stuck in the driver
    outlives even SIGKILL until the driver lets it go, and subprocess.run, which waits for the process it killed with
    no bound, kept the door from starting, so nobody could sign in. A daemon thread reaps it whenever it ends."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "GPU"
    try:
        proc = subprocess.Popen([smi, "--query-gpu=name", "--format=csv,noheader"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return "GPU"
    try:
        out, _ = proc.communicate(timeout=_kg().GPU_NAME_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.stdout.close()
        threading.Thread(target=proc.wait, name="nvidia-smi reaper", daemon=True).start()
        return "GPU"
    names = [n.strip() for n in out.splitlines() if n.strip()] if proc.returncode == 0 else []
    return names[0] if names else "GPU"


def refusal_text(exc: BaseException) -> str:
    """The reason in ``exc`` without the "cudaexplorer: " that installer.Refused puts first, for say()."""
    return str(exc).removeprefix("cudaexplorer: ")


def prepare_home(*more: Path) -> None:
    """KG_HOME's logs/, run/ and tmp/ (and ``more``): every start path comes through here."""
    for d in (_kg().home() / "logs", _kg().home() / "run", _kg().home() / "tmp", *more):
        installer.private_dir(d)


def serve_arch(cfg: dict) -> "str | None":
    """The arch the serve compiles for by default: the install's (cpu-only: sm_90a, where the
    tutorials were recorded; GPU: the GPU's). An older install.json without one passes none on
    a GPU box, where the serve asks KernelBox."""
    arch = cfg.get("arch")
    if isinstance(arch, str) and installer.ARCH_RE.fullmatch(arch):
        return arch
    return installer.CPU_ARCH if cfg.get("cpu_only") else None



def lock_pin(root: Path, pkg: str) -> "str | None":
    """The version the release's lock/nvidia.txt pins NVIDIA's wheel ``pkg`` at, or None."""
    try:
        m = re.search(rf"^{re.escape(pkg)}==(\S+)", (root / "lock/nvidia.txt").read_text(), re.M)
    except OSError:
        return None
    return m.group(1) if m else None


def release_cuda_version(root: Path) -> "str | None":
    """The release's CUDA as major.minor ("13.5"), from the nvcc pin in its lock/nvidia.txt."""
    m = re.match(r"(\d+\.\d+)\.", _kg().lock_pin(root, "nvidia-cuda-nvcc") or "")
    return m.group(1) if m else None


def system_ncu(root: Path) -> "str | None":
    """The system's ncu for the release at ``root``: the one of a system CUDA of the release's own
    version first, because an older Nsight Compute may not know the GPU or the release's cubins,
    then the default install's, which is what every release used before."""
    ver = _kg().release_cuda_version(root)
    base = _kg().SYSTEM_CUDA
    for ncu in ([f"{base}-{ver}/bin/ncu"] if ver else []) + [f"{base}/bin/ncu"]:
        if os.access(ncu, os.X_OK):
            return ncu
    return None


def whole_number(value: str) -> bool:
    """The person budget's rule for its settings (KernelScope's serve/person_budget.py:_per_hour), restated here
    because the supervisor runs on the standard library alone: ASCII digits that int() reads."""
    try:
        return value.isascii() and value.isdigit() and int(value) >= 0
    except ValueError:
        return False                # past the interpreter's digit limit for int()


def request_rate(value: str) -> bool:
    """Whether ``value`` is a request rate the personal front takes (KernelScope's serve/person_rate.py:parse_rate),
    restated here for the same reason as whole_number: "0", or RATE,BURST with RATE a finite decimal number of at least
    0.01 and BURST a whole number from 1 to 1000000 (person_rate.RATE_MIN and BURST_MAX). The front keeps its default
    for any other value and says so, so it is passed on only when it is one, and the operator is told here, where they
    read the supervisor's warnings. ASCII digits only, as there."""
    if value == "0":
        return True
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+)", value)
    try:
        return match is not None and 0.01 <= float(match[1]) < float("inf") and 1 <= int(match[2]) <= 1_000_000
    except ValueError:
        return False                # past the interpreter's digit limit for int()


def person_isolation(env_value: str, required: bool) -> tuple:
    """What the serve gets for PERSON_ISOLATION, from the launcher's value of it (stripped, "" when unset) and whether
    install.json's ISOLATION_KEY is true -> (the serve's value, or None to pass none; "required" or "off", or None for a
    value the front refuses; the supervisor's start line). It fails closed: the key gives the serve "1" whatever the
    environment says, except that a value other than "0" or "1" goes on as it is, so the front refuses to start on it
    as it does without the key. Without the key it is as before the key: a value goes on as it is, and none passes
    none, so the serve's environment then holds no PERSON_ISOLATION at all."""
    if env_value not in ("", "0", "1"):
        return env_value, None, (f"person isolation: {PERSON_ISOLATION}={env_value!r} is neither 0 nor 1, so the "
                                 "serve refuses to start on it")
    if required:
        where = "install.json and the environment" if env_value == "1" else "install.json"
        return "1", "required", f"person isolation: required ({where})"
    if env_value == "1":
        return "1", "required", "person isolation: required (the environment)"
    return env_value or None, "off", "person isolation: off"


def size_bytes(raw: str) -> int:
    """Bytes from a size like 6G, 512M or 1073741824 (powers of 1024); ValueError when it is not one."""
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)i?B?\s*", raw or "", re.IGNORECASE)
    if not m:
        raise ValueError(f"not a size: {raw!r}")
    return int(float(m.group(1)) * 1024 ** " KMGT".index(m.group(2).upper() or " "))


def viewer_full_use(repo: Path) -> "int | None":
    """The bytes the ISA viewer of the release at ``repo`` holds with every arch it ships in full use:
    VIEWER_PROCESS, and for each sass-isa/schemas/<arch>/schema.json its size times the per-byte
    estimates of sass-isa/viewer/server/memory.py that VIEWER_FULL_USE names, each as many times as it
    says. The estimates are read from memory.py's source, because this process imports no viewer
    code; None when they do not read as whole numbers."""
    import ast
    try:
        tree = ast.parse((repo / "sass-isa/viewer/server/memory.py").read_text())
    except (OSError, SyntaxError, ValueError):
        return None
    per = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in VIEWER_FULL_USE):
            try:
                per[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    if set(per) != set(VIEWER_FULL_USE) or not all(type(v) is int and v > 0 for v in per.values()):
        return None
    per_byte = sum(per[name] * times for name, times in VIEWER_FULL_USE.items())
    schemas = 0
    for p in (repo / "sass-isa/schemas").glob("*/schema.json"):
        try:
            schemas += p.stat().st_size
        except OSError:
            continue                # a dangling link loads nothing, and the supervisor still starts
    return VIEWER_PROCESS + per_byte * schemas


def cap_setting(name: str, raw: "str | None") -> "int | None":
    """The memory cap that the launcher's environment variable ``name`` sets to ``raw``, in bytes (0 is
    no cap), or None when it is unset or blank. A value that is no size stops the start, because a
    cap the owner meant must not quietly become the default."""
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        return _kg().size_bytes(raw)
    except ValueError:
        raise SystemExit(f"cudaexplorer: {name}={raw!r} is not a size like 8G (0 is no cap), "
                         "so nothing was started") from None


def kbox_memory(environ: dict, cfg: dict) -> "tuple[int, str]":
    """(KernelBox's memory cap in bytes, why that cap in words): KG_KBOX_MEM_MAX when it is set (0 is
    no cap), else KBOX_PAGE_ONLY_MEM_MAX on a page-only studio and KBOX_MEM_MAX on any other."""
    cap = _kg().cap_setting("KG_KBOX_MEM_MAX", environ.get("KG_KBOX_MEM_MAX"))
    if cap is not None:
        return cap, "set by KG_KBOX_MEM_MAX"
    if cfg.get("page_only"):
        return KBOX_PAGE_ONLY_MEM_MAX, "a page-only studio's default"
    return KBOX_MEM_MAX, "the default"


def viewer_memory(environ: dict, repo: "Path | None" = None, ram: "int | None" = None) -> "tuple[int, int, str]":
    """(the viewer's hard cap, its own ceiling, why that cap) in bytes and words. The cap is
    KG_VIEWER_MEM_MAX when it is set, else a third of ``ram`` (default the memory this process may use,
    box_cpus_and_mem: the box's, cut to its own and every enclosing cgroup's limit, so a container's
    limit holds and not the host's RAM), at most what
    every arch of the release at ``repo`` needs in full use with VIEWER_MEM_HEADROOM above it, at most
    VIEWER_MEM_TOP, and at least VIEWER_MEM_MAX. The ceiling sits VIEWER_MEM_HEADROOM under the cap,
    and at half a cap too small for that; 0 is neither."""
    cap = _kg().cap_setting("KG_VIEWER_MEM_MAX", environ.get("KG_VIEWER_MEM_MAX"))
    if cap is not None:
        why = "set by KG_VIEWER_MEM_MAX"
    else:
        ram = _kg().box_cpus_and_mem()[1] if ram is None else ram
        full = _kg().viewer_full_use(repo) if repo is not None else None
        cap, why = ram // 3, f"a third of this box's {ram / GiB:.0f} GiB"
        if full is not None and full + VIEWER_MEM_HEADROOM < cap:
            cap, why = full + VIEWER_MEM_HEADROOM, f"every arch in full use, under a third of this box's {ram / GiB:.0f} GiB"
        if cap < VIEWER_MEM_MAX:
            cap, why = VIEWER_MEM_MAX, (f"the least cap, over a third of this box's {ram / GiB:.0f} GiB" if ram
                                        else "the least cap, since this box's memory does not read")
        if cap > VIEWER_MEM_TOP:
            cap, why = VIEWER_MEM_TOP, (f"the most a default cap may be, under a third of this box's "
                                        f"{ram / GiB:.0f} GiB")
        if repo is not None and full is None:
            why += ", with no full-use bound because memory.py's estimates did not read"
    return cap, max(cap // 2, cap - VIEWER_MEM_HEADROOM), why


def own_unit() -> "str | None":
    """The systemd service this process runs as (the last .service in its cgroup path), or None outside
    one: INVOCATION_ID is what systemd sets for a service, and a shell's cgroup path names the user
    manager's own user@.service too."""
    if not os.environ.get("INVOCATION_ID"):
        return None
    try:
        path = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    except OSError:
        return None
    units = [part for part in path.split("/") if part.endswith(".service")]
    return units[-1] if units else None


def child_scope(cap: "int | None" = None) -> "list | None":
    """The command that starts a child in a scope of its own with no swap (MemorySwapMax=0), and
    MemoryMax ``cap`` when given, bound to this supervisor's unit (it stops when the unit stops,
    even after a crash), or None where this is no systemd service or systemd-run cannot make the
    scope (tried once with `true`). systemd-run --scope runs the command in its own process, so the
    child's pid, process group and exit code stay the supervisor's."""
    unit, run = _kg().own_unit(), shutil.which("systemd-run")
    if not unit or not run:
        return None
    # OOMPolicy=continue: when the kernel stops one of its processes at the cap (a viewer's engine, a
    # KernelBox worker), the rest goes on, where systemd's default would stop the whole scope
    argv = [run, "--user", "--scope", "--quiet", "--collect",
            *([f"--property=MemoryMax={cap}"] if cap else []),
            "--property=MemorySwapMax=0", "--property=OOMPolicy=continue",
            f"--property=BindsTo={unit}", f"--property=After={unit}", "--"]
    try:
        done = subprocess.run(argv + ["true"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return argv if done.returncode == 0 else None


def clear_ephemeral_shm(port: int, root: Path = Path("/dev/shm")) -> None:
    """Remove what an older release's ephemeral KernelBox left in memory for ``port``: its temp directory, which may hold a person's files, and the scratch directories of standbys that
    have exited. Only while this process holds the port's lock, so a server still on the port keeps
    all of it. The empty lock file stays, as ServeLock never removes it: a server waiting on a removed
    file would lock another than the next one's."""
    import fcntl
    from rsi_core import pidreclaim
    uid, base = os.getuid(), f"kbox-mcp-{os.getuid()}-{port}"
    try:
        # a server makes the port's directory only once it holds this lock, so none means nothing
        fd = os.open(root / f"{base}.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
            return                                      # no lock of ours, which ServeLock refuses too
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return                                      # a server holds the port
        standby, sees_all = f"{base}.standby-", pidreclaim.sees_all_processes()
        for p in root.glob(f"{base}*"):
            pid = p.name[len(standby):].split("-", 1)[0] if p.name.startswith(standby) else ""
            # another port's (8802 against 88021) stays, and so does a standby that may still run
            if not (p.name == base or pid.isdigit() and sees_all and not Path(f"/proc/{pid}").exists()):
                continue
            try:
                st = p.lstat()
            except OSError:
                continue                                # gone meanwhile: a standby removes its own at exit
            if st.st_uid == uid and stat.S_ISDIR(st.st_mode):
                shutil.rmtree(p, ignore_errors=True)
    finally:
        os.close(fd)


def sweep_old_persons_shm(cfg: dict, root: Path = Path("/dev/shm")) -> None:
    """At a supervisor's start, what an older release's persons' KernelBox left in memory on the port
    install.json still names (personal_kbox_port, which a hot update over "own" keeps): an old
    supervisor that was killed, or crashed, before its own stop never removed it, and it may hold a
    person's files. Nothing runs there now, so only another server holding the port's lock keeps it."""
    port = cfg.get("personal_kbox_port")
    if installer.shared_personal_kbox(cfg) and isinstance(port, int) and not isinstance(port, bool):
        _kg().clear_ephemeral_shm(port, root)


def box_cpus_and_mem() -> "tuple[int, int]":
    """(CPUs, memory bytes) this process may use: its CPU affinity and the machine's memory, each cut
    to the limits of its own cgroup and every cgroup above it (a systemd unit's CPUQuota and
    MemoryMax, or a container's)."""
    from rsi_core import proc
    return proc.effective_cpu_count(), proc.effective_ram_bytes()


def operator_kbox(environ: dict) -> "tuple[dict, str]":
    """The OPERATOR_KBOX settings the operator set in ``environ``, and one line naming each value left
    out ('' when none was) -> ({name: value}, line). Each is a whole number of at least 1; any other
    value would stop KernelBox at start-up, so it is left out and KernelBox's default holds."""
    kept, faults = {}, []
    for name in OPERATOR_KBOX:
        raw = environ.get(name, "").strip()
        if not raw:
            continue
        try:
            value = int(raw)        # as KernelBox's own parser reads it (settings._strict)
        except ValueError:
            value = 0
        if value >= 1:
            kept[name] = str(value)
        else:
            faults.append(f"{name}={raw!r} is not a whole number of at least 1, so it is left out "
                          f"and KernelBox's default holds")
    return kept, "; ".join(faults)


def person_limits(environ: dict, names=OPERATOR_PERSON_LIMITS) -> "tuple[dict, list]":
    """The person limits (OPERATOR_PERSON_LIMITS, or the KernelBox settings ``names``) an operator set
    in ``environ`` that KernelBox's own settings parser takes -> ({name: value}, one line per value left
    out, naming it and its fault). KernelBox refuses a bad value at start, so passing one on would stop
    the KernelBox child at every restart; left out, KernelBox's default holds."""
    from kernelbox.mcp.settings import FIELDS
    parsers = {name: field.parse for field in FIELDS for name in field.env}
    limits, faults = {}, []
    for name in names:
        raw = (environ.get(name) or "").strip()
        if not raw:
            continue
        parse = parsers.get(name)
        if parse is None:
            # an older KernelBox (a rollback) that predates the setting would refuse the name
            faults.append(f"{name} is left out, because this KernelBox has no such setting")
            continue
        try:
            parse(raw, name)
        except ValueError as exc:
            faults.append(f"{name} is left out, so KernelBox's default holds: {exc}")
            continue
        limits[name] = raw
    return limits, faults


def shares_gpu(cfg: dict) -> bool:
    """Whether the install is a public studio whose people share its one GPU: a GPU install that is
    page-only, where every signed person shares the one serve and its KernelBox. An install
    whose invited people run on its KernelBox (installer.shared_personal_kbox) is the owner's own box,
    where the owner decides, so it is not counted here."""
    return not cfg.get("cpu_only") and bool(cfg.get("page_only"))


def phase_cap(cfg: dict, environ: dict) -> "tuple[dict, list]":
    """KernelBox's cap on each phase of a Power run (PHASE_CAP_ENV) -> ({name: value}, one line per value
    left out). The operator's value in ``environ`` wins when KernelBox's settings parser takes it, and a
    bad one is left out with a line (person_limits). The operator's value 0 means no cap, so nothing is
    passed on and no line is written. Without a value it takes, a public page-only GPU studio (shares_gpu)
    gets SHARED_PHASE_MAX_MS, and an owner's own box, invited people or not, gets none. A KernelBox too
    old to know the setting ignores the variable."""
    if (environ.get(PHASE_CAP_ENV) or "").strip() == "0":
        return {}, []
    kept, faults = _kg().person_limits(environ, (PHASE_CAP_ENV,))
    if not kept and _kg().shares_gpu(cfg):
        kept = {PHASE_CAP_ENV: str(SHARED_PHASE_MAX_MS)}
        # the operator's line names what holds instead of their value: the shared GPU's cap
        faults = [why.replace("KernelBox's default holds", f"the shared GPU's {SHARED_PHASE_MAX_MS} ms holds")
                  for why in faults]
    return kept, faults


def host_memory_setting(cfg: dict, environ: dict) -> "tuple[dict, list]":
    """The operator's HOST_MEMORY_ENV for the KernelBox child -> ({name: "allow"} or {}, the lines to say). Only
    the word "allow" is passed on, with a line that says what it costs, and never on a page-only studio, with a
    line that says its worker starts there only where HMM is off or it turns HMM off for itself. Any other value is
    left out, and the worker's own refusal names the setting. The supervisor's record keeps the first line, which
    `cudaexplorer status` repeats (host_memory) while the setting is in effect or left out."""
    if (environ.get(HOST_MEMORY_ENV) or "").strip() != "allow":
        return {}, []
    if cfg.get("page_only"):
        return {}, [f"WARNING: {HOST_MEMORY_ENV}=allow is not given to a page-only studio's KernelBox, where signed "
                    "people's kernels would run under it, so its worker starts only on a GPU whose driver says a "
                    "kernel reaches device memory alone: where HMM is off, or where the worker turns it off for "
                    "itself"]
    return {HOST_MEMORY_ENV: "allow"}, [
        f"KernelBox: {HOST_MEMORY_ENV}=allow, so its worker starts even on a GPU whose driver lets a kernel read and "
        "write the worker's host memory (HMM) where the worker cannot turn that off for its own process. Run only "
        "kernels you trust; while this is set, a person's kernel is refused on every GPU whose driver has HMM on"]


def worker_confine_setting(cfg: dict, environ: dict) -> "tuple[dict, list]":
    """WORKER_CONFINE_ENV and WORKER_SANITIZER_ENVS for the KernelBox child -> ({name: value} or {}, the lines to
    say). An install whose people run kernels (retention personal, or page-only) gets none of them, so its storeless
    KernelBox starts its plain workers under their rule set: the launcher's "on" or "off", and any deploy-wide
    sanitizer setting, are left out there with a WARNING line each, as host_memory_setting leaves out "allow" on a
    page-only studio, and its GPU runs are refused wherever the kernel lacks Landlock version 8 (Linux 7.0 has it).
    An install for its owner alone gets "on", so an older kernel keeps the owner's GPU runs, with workers confined
    from their own thread on Landlock version 6 or 7 and workers that say they are not confined below that, or the
    launcher's exact "off" (with a line) or "required", and the launcher's sanitizer settings as they are."""
    asked = (environ.get(WORKER_CONFINE_ENV) or "").strip()
    sanitizer = {name: environ[name] for name in WORKER_SANITIZER_ENVS if environ.get(name)}
    if _kg().runs_personal(cfg) or cfg.get("page_only"):
        said = []
        if asked in ("on", "off"):
            said.append(f"WARNING: {WORKER_CONFINE_ENV}={asked} is not given to a KernelBox that runs people's "
                        "kernels, which starts their workers under their Landlock rule set, so GPU runs are refused "
                        "wherever the kernel lacks Landlock version 8 (Linux 7.0 has it)")
        elif asked and asked != "required":
            said.append(f"WARNING: {WORKER_CONFINE_ENV}={asked} is not on, off or required, so it is left out and "
                        "the KernelBox that runs people's kernels starts their workers under their Landlock rule set")
        if sanitizer:
            why = SANITIZER_LEFT_OUT if WORKER_SANITIZER_ENVS[0] in sanitizer else SANITIZER_SETTINGS_LEFT_OUT
            said.append(f"WARNING: {', '.join(sanitizer)} {why}")
        return {}, said
    word = asked if asked in ("off", "required") else "on"
    said = ([f"KernelBox: {WORKER_CONFINE_ENV}=off, so its workers run without their Landlock rule set"]
            if word == "off" else [])
    return {WORKER_CONFINE_ENV: word, **sanitizer}, said


def raised_limit_keys(cfg) -> dict:
    """install.json's keys for the owner's raised limits (OPERATOR_LIMITS), out of its whole content. A
    content that is no JSON object raises TypeError, which a reload reads as no limit (Supervisor.take_limits)."""
    if not isinstance(cfg, dict):
        raise TypeError(f"install.json holds {type(cfg).__name__}, not an object")
    return {key: cfg[key] for key in OPERATOR_LIMITS if key in cfg}


def operator_limits(cfg: dict) -> "tuple[dict, dict, list]":
    """The limits the owner raised in install.json (OPERATOR_LIMITS) -> (the KernelBox child's settings,
    the serve child's, one line per key left out). A key that is unset or at its least sets nothing, so
    the defaults hold. A value that is not a whole number in the key's range is left out, because
    KernelBox refuses a bad value at start. A page-only studio is given none of them: every signed
    person shares its one serve, whose KernelBox token is not of the person tier."""
    kbox, serve, faults = {}, {}, []
    for key, (kbox_names, serve_names) in OPERATOR_LIMITS.items():
        least, most = installer.OPERATOR_LIMITS[key]
        value = cfg.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
            faults.append(f"install.json's {key}={value!r} is not a whole number from {least} to {most}, so it "
                          f"is left out and the default, {least}, holds")
        elif value == least:
            continue
        elif cfg.get("page_only"):
            faults.append(f"install.json's {key} is not applied on a page-only studio, where every signed person "
                          f"would get it, so the default, {least}, holds")
        else:
            kbox.update(dict.fromkeys(kbox_names, str(value)))
            serve.update(dict.fromkeys(serve_names, str(value)))
    return kbox, serve, faults


def box_sizes(environ: dict) -> "tuple[dict, str]":
    """The serve's sizes for this box, and one plain line saying why -> ({name: value}, line).
    KSCOPE_MAX_PARALLEL_OPS (ops at once in the retention serve): a quarter of the CPUs, at most an
    op per 8 GB and 16 in all, never under the serve's own 3. A value the operator set in
    ``environ`` is kept as it is."""
    cpus, mem = _kg().box_cpus_and_mem()
    ops = environ.get("KSCOPE_MAX_PARALLEL_OPS")
    if ops:
        word = f"{ops} parallel ops (set by KSCOPE_MAX_PARALLEL_OPS)"
    else:
        ops = str(max(MIN_PARALLEL_OPS, min(cpus // 4, mem // (8 * GiB), 16)))
        word = f"{ops} parallel ops"
    return {"KSCOPE_MAX_PARALLEL_OPS": ops}, f"{word}, from {cpus} CPUs and {mem / GiB:.0f} GiB"


#: How long a fetch of the header libraries may take: before a hot update switches, where nothing

def libraries_dir() -> Path:
    """Where the header libraries a kernel may include beyond the toolkit's lie, for every release."""
    return _kg().home() / "toolchains/libraries"


def fetch_libraries(root: Path, limit: float) -> None:
    """The release at ``root`` lays its pinned header libraries down in :func:`libraries_dir`
    (lineinfo_split/libraries.py: each from its commit's archive, kept only when the tree has the
    pin's sha256, and a tree already there with its pin is kept). A hot update runs it for the new
    release before it switches, and a start runs it for the current one, so the tree is there when
    the serve starts and the serve itself never downloads. Never in a reload: `cudaexplorer update`
    waits RELOAD_ACK_S for one, and a download would outlast that. A failure is one WARNING line and
    nothing more (the tool's --warn): the serve searches a library only while its tree is whole, so
    it starts without that library."""
    tool = root / "repo/studio/kernelscope/src/lineinfo_split/libraries.py"
    if not tool.is_file():
        return                                # a release from before the tool
    env = {k: v for k, v in os.environ.items() if not k.startswith("KSCOPE_")}   # the release's own pins
    try:
        # stdout is one line, what was laid down or a WARNING; a tool that was killed says nothing
        said = subprocess.run([str(root / "venv/bin/python"), "-s", "-P", str(tool), "fetch", str(_kg().libraries_dir()),
                               "--warn", "--limit", f"{limit:g}"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
                              timeout=limit + 30, env=env).stdout.strip().splitlines()[-1:]
    except (OSError, subprocess.TimeoutExpired):
        said = []
    _kg().say(said[0] if said else "WARNING libraries: the fetch ended without saying whether it worked, so a library "
        f"may be missing from {_kg().libraries_dir()}")


def endpoint_key_file(environ) -> Path:
    """The serve's endpoint key, in the install's config folder, where an older release's key is copied once
    (installer.carry_endpoint_key)."""
    if said := installer.carry_endpoint_key(_kg().config_dir(), environ):
        _kg().say(said)
    return _kg().config_dir() / installer.ENDPOINT_KEY_FILE


def child_env(root: Path, cfg: dict, *, ports: dict, environ=None) -> dict:
    """The environment every child runs with, from the release at ``root``. ``root`` is
    KG_HOME/current for the service, so paths the store records stay valid across upgrades."""
    from rsi_core import paths, serve_mode   # core is on the release venv's .pth (installer.SOURCE_DIRS)
    if environ is None:
        environ = os.environ
    why = serve_mode.retired_mode_refusal(environ)
    if why:
        # A refusal no restart can fix, and every child would refuse it too, so nothing starts.
        print(f"cudaexplorer: {why}", file=sys.stderr, flush=True)
        raise SystemExit(_kg().EX_CONFIG)
    r = root / "repo"
    env = {k: v for k, v in environ.items()
           if not k.startswith(("KBOX_MCP_", "KSCOPE_", "SASS_", "CUDA_", "KG_STUDIO_"))
           # KBOX_CODE_COMMIT is the supervisor's to give, from the release's record (kbox_stamps)
           and k not in ("PYTHONPATH", "VIRTUAL_ENV", "NVCC_CCBIN", "NVCC_PREPEND_FLAGS",
                         "NVCC_APPEND_FLAGS", "LD_PRELOAD", "KG_ORACLE_BUILD", KBOX_CODE_COMMIT)
           # the cap on each Power phase is the KernelBox child's alone, checked first (phase_cap), and so are
           # the operator's word on a GPU whose kernels reach host memory (host_memory_setting) and the
           # workers' confinement and deploy-wide sanitizer (worker_confine_setting)
           and k not in (PHASE_CAP_ENV, HOST_MEMORY_ENV, WORKER_CONFINE_ENV, *WORKER_SANITIZER_ENVS)
           # the agents' tokens that `cudaexplorer mcp` asks a shell to export, which no child reads
           # and which would otherwise reach every person's backend
           and k not in installer.TOKEN_ENV.values()}
    env.update({
        "PYTHONPATH": ":".join(str(r / d) for d in installer.SOURCE_DIRS) + f":{root / 'pylink'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        # bin/ holds the bundle's programs (zstd, cuda-edit, kg-edge, the KernelBox worker)
        "PATH": (f"{root / 'hostbin'}:{root / 'cuda/bin'}:{root / 'bin'}:{root / 'venv/bin'}"
                 ":/usr/bin:/bin"),
        "CUDA_HOME": str(root / "cuda"), "NVDISASM": str(root / "cuda/bin/nvdisasm"),
        # the compiler picker offers the release's own toolkit and the older ones KG_CUDA_ROOTS names, never the
        # machine's /usr/local/cuda-X.Y, which a person's serve would otherwise run under its jail
        "KG_CUDA_ROOTS_ONLY": "1",
        # the oracle of record is the nvdisasm the lock installed, which an older release's lock may pin
        # apart from this tree's rsi_core.toolkit.ORACLE_VERSION
        **({"KG_ORACLE_BUILD": oracle} if (oracle := _kg().lock_pin(root, "nvidia-cuda-nvdisasm")) else {}),
        "CUOBJDUMP": str(root / "cuda/bin/cuobjdump"),
        # KernelScope's tools look in CUDA_BIN before PATH, and its default is /usr/local/cuda/bin,
        # so without it a box with a system CUDA would run that one's ptxas, not the release's
        "CUDA_BIN": str(root / "cuda/bin"),
        # the import check's exact ptxas builds, shared by every release (installer.build_import_ptxas)
        "KSCOPE_IMPORT_PTXAS_DIR": str(_kg().home() / "toolchains/import-ptxas"),
        # the endpoint key beside the install's other secrets, which --purge removes (installer.ENDPOINT_KEY_FILE),
        # carried there from where an older release's serve made it before any child starts
        "KSCOPE_ENDPOINT_KEY_FILE": str(endpoint_key_file(environ)),
        # the header libraries a kernel may include beyond the toolkit's (fetch_libraries)
        "KSCOPE_LIBRARY_DIR": str(_kg().libraries_dir()),
        # the release's header precompile, which a person's parses read where their view keeps it
        # read-only (installer.build_release_pch, lineinfo_split/release_pch.py). By the release's
        # real path, as found now: a person's read jail binds the set it names at the serve's start,
        # so a serve still running when `current` moves (an update's switch before its restart, or
        # --no-restart) keeps reading its own release's set, never one its jail cannot open
        "LINEINFO_SPLIT_RELEASE_PCH": str(root.resolve() / "pch"),
        # the guests' scheduler folder where the release has one, by its real path for the same reason (KernelScope's
        # serve/guest_sched.py): the guest serve reads it only once the release's bake has made it read-only
        # (kernelgod.py:bake_guest_sched)
        **({"KSCOPE_GUEST_SCHED": str(root.resolve() / installer.GUEST_SCHED)}
           if (root / installer.GUEST_SCHED).is_dir() else {}),
        # every engine name, so an inherited SYNTH_SASS_BIN (the filter above keeps it) cannot
        # name another engine, which rsi_core.paths.sass_bin would refuse
        **paths.sass_bin_env(root / "bin/sass"), "CUDA_EDIT": str(root / "bin/cuda-edit"),
        "SASS_SCHED_DATA": str(root / "sched"),
        "SASS_RW_LEARNED": str(root / "sched/learned_rw_v3.json"),
        "XDG_CACHE_HOME": str(_kg().home() / "cache/xdg"),
        # caches that name ~/.cache themselves, kept under KG_HOME so uninstall takes them too
        "KSCOPE_FN_PRODUCT_MEMO_DIR": str(_kg().home() / "cache/kscope-prodmemo"),
        "SASS_ISA_CACHE": str(_kg().home() / "cache/sass-isa"),
        # user nvcc flags stay on the safe list: `arbitrary` lets a flag name host programs
        "KSCOPE_NVCC_FLAGS_POLICY": "safe",
        "KG_REPO": str(r),
        **_kg().release_stamps(root),
    })
    ncu = env.get("NCU") or _kg().system_ncu(root)
    if ncu:
        # CUDA_BIN names the release's toolkit, which has no Nsight Compute, so KernelScope (NCU)
        # gets the system's by name. KernelBox runs Profile and finds ncu only through KBOX_NCU_BIN
        # or PATH, which holds no system CUDA bin (_ncu_profile.normalize_ncu_config), so it gets
        # the same one. An operator's own NCU or KBOX_NCU_BIN wins.
        env.setdefault("NCU", ncu)
        env.setdefault("KBOX_NCU_BIN", ncu)
    if cfg.get("cpu_only"):
        env["KG_CPU_ONLY"] = "1"
    else:
        env.update({"KBOX_MCP_URL": f"http://127.0.0.1:{ports['kbox']}/mcp",
                    "KBOX_MCP_OPEN_GPU_TYPES": "all",
                    "LD_LIBRARY_PATH": str(root / "cuda/lib64")})
    return env


def utc(t: float) -> str:
    return _kg().time.strftime("%Y-%m-%dT%H:%M:%SZ", _kg().time.gmtime(t))


def release_stamps(root: Path) -> dict:
    """The serve's build stamps (lineinfo_split/build_info.py), from the release's own record: the
    commit its sources are, which a hot update makes another than its bundle's. A release patched by
    hand, or one whose record does not check, names no commit, so the serve says it is unstamped
    rather than show the bundle's commit for sources that are not that commit's."""
    who = hotupdate.identity(root.resolve())
    rec = hotupdate.record(root.resolve())
    out = {"KSCOPE_DEPLOY_HOST": "selfhost", "KSCOPE_DEPLOYED_AT": _kg().utc(_kg().time.time())}
    if who["bundle_commit"]:
        out["KSCOPE_RELEASE_NAME"] = f"{'hot-on' if who['kind'] == 'hot' else who['kind']}-{who['bundle_commit'][:10]}"
    if who["code_commit"] and not who["problems"]:
        out["KSCOPE_RELEASE_SHA"] = who["code_commit"]
    built = (rec.get("hot") or {}).get("updated_at") if who["kind"] == "hot" else rec.get("built")
    if isinstance(built, str) and len(built) == 20:
        out["KSCOPE_BUILT_AT"] = built
    return out


#: KernelBox's name for the commit its code is, which its server_status reports as code_version
#: (kernelbox/mcp/settings.py:code_commit)
KBOX_CODE_COMMIT = "KBOX_CODE_COMMIT"


def kbox_stamps(stamps: dict) -> dict:
    """The KernelBox child's own stamp, from a release's ``stamps`` (release_stamps): the commit of
    the release's sources, when its record checks. A release is no git checkout, so without it
    KernelBox reports no commit at all, and for a release patched by hand that is the right
    answer, as it is for the serve."""
    sha = stamps.get("KSCOPE_RELEASE_SHA")
    return {KBOX_CODE_COMMIT: sha} if sha else {}


def read_secrets() -> dict:
    s = json.loads((_kg().config_dir() / "studio.json").read_text())
    for need in ("owner", "agents", "actor_key"):
        if need not in s:
            raise SystemExit(f"cudaexplorer: {_kg().config_dir() / 'studio.json'} has no {need}")
    return s


def kbox_token(tier: str = "agent") -> str:
    return json.loads((_kg().config_dir() / "kbox-server-tokens.json").read_text())["agents"][tier]["token"]


def kbox_fair_env() -> dict:
    """A KernelBox's settings for fair turns between the serve's people, when the serve's token in the
    install's tokens file is fair. The priority scheduler is the one that
    weighs sub-clients' turns (the plain queue is first come, first served). A person's rate bucket
    holds their own clicks and their agents' runs, and until the door signs a name per person everyone
    behind it is one person, so the bucket is four times the default 30 a minute (a measurement
    saw 4 users refused at 30). An agent calling KernelBox directly with the install's
    agent token runs in the llm class, which the priority scheduler serves after every person's work
    unless it has a share of its own: a quarter of the GPU time. So does an agent's run through the
    serve, which the serve marks background. Background evals keep their own timeout (no cap). A
    background batch runs in chunks that hand the GPU to a waiting person, and a chunk that runs too
    long for a waiting person may be killed and run again (``KBOX_MCP_SCHED_BG_PREEMPT_MAX``)."""
    if not (_kg().kbox_token_flag("kscope-admin", "subclients") and _kg().kbox_token_flag("kscope-admin", "fair")):
        return {}
    return {"KBOX_MCP_PRIORITY_SCHED": "1", "KBOX_MCP_RPM": "120", "KBOX_MCP_BURST": "20",
            "KBOX_MCP_LLM_MIN_SHARE": "0.25", "KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S": "0"}


def kbox_token_flag(tier: str, flag: str, tokens: "Path | None" = None) -> bool:
    """Whether this KernelBox token, of the install's own tokens file or of ``tokens``, has ``flag`` on
    (installer.mint_secrets): "subclients", each caller a client of their own, or "fair", their turns
    weighed by role."""
    rec = json.loads((tokens or _kg().config_dir() / "kbox-server-tokens.json").read_text())["agents"][tier]
    return rec.get(flag) is True


def fresh(data: Path) -> bool:
    return installer.fresh(data)


