"""One fixed-root ordinary serve per person, supervised by the authenticated front."""
from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import http.client
import io
import json
import math
import os
import re
import socket
import sys
import threading
from rsi_core import forksafe
import time
import urllib.parse
from dataclasses import dataclass

from .. import box_level
from . import activity_log, admission, csp, drain, likely, person_budget, person_links, person_rate, person_usage, \
    personal_upkeep, queued_presses, release_notice, shellpack

ACTIVITY_SCHEMA = "kscope-activity@1"
ACTIVITY_FILE = "activity.json"
IDLE_STOP_S = 15 * 60
# A person's serve holds a KernelBox credential that KernelBox refuses from its date on, a day after the serve started
# (Backend.kbox_until, private_remote.CREDENTIAL_LIFE_S). Each stop of the serve renews it, as the person's next
# request starts a serve with a new one, so an idle stop renews it as it always comes. From FORCED_STOP_MARGIN_S
# before the date the front stops the serve whatever it runs, as an owner's hold does (_stop_for_renewal): the
# lifetime loop's own thread looks first among its lifetime jobs at each turn, and admission at each request.
FORCED_STOP_MARGIN_S = 600
# A visible page's own polls (POLL_HEADER) hold its person's serve off its idle stop only this long after their last
# real action, counted from the front's start for a person who has not acted since it (_idle_since). Past that the
# serve stops as any idle one does, so its upkeep runs and its memory comes back, and an open tab no longer keeps a
# serve forever. The polls still move the expiry clock, so an open tab still keeps its workspace. Four hours
# outlasts a person reading their results, and a run in progress holds the stop off however long it runs.
POLL_KEEPS_S = 4 * 3600
# A person's workspace upkeep (personal_upkeep.py), asked of their serve only while it serves nobody: just before each
# idle stop, and at a quiet start once a stopped person's oldest result comes of age (people_backends.py:_stop_idle,
# _quiet_upkeep). The front waits this long for its answer, and an owner's hold as long for the serve to end a pass
# under way and exit (people_store.py:hold). It asks again at most once in UPKEEP_EVERY_S. A stopped person's is due
# again UPKEEP_RETRY_S later after an upkeep still under way, or a quiet start the box had no room for, and a running
# serve's next idle stop, IDLE_STOP_S after the pass ends, asks again. An idle stop whose stop failed on the upkeep's
# worker, or that found the person's lock taken, and a quiet upkeep that found it taken, are tried again
# UPKEEP_RETRY_S later (Backend.retry_at; people_backends.py:_stop_idle, _quiet_upkeep).
UPKEEP_WAIT_S = 120.0
UPKEEP_EVERY_S = 3600.0
UPKEEP_RETRY_S = 60.0
# the front's record of those due times (people_backends.py:_set_due), in the root's data directory
UPKEEP_FILE = "people-upkeep-due.json"
# how long the queue of new persons waits for one person's starting install (people.py:PersonalFront.prepare)
PREPARE_WAIT_S = 600.0
# the front's record of the homes prepare() made that their persons have not opened yet, one empty file
# per person: their expiry tells them nothing (_remove). It sits in the people directory, which no person's
# serve may write, never in their home, where their serve could plant a link the front would follow.
PREPARED_DIR = ".prepared"
# the owner's holds (PersonalFront.hold), one empty file per person beside it: a held person's serve is
# stopped and never started again, and their workspace is kept, its lifetime clock paused, until the owner's release
HELD_DIR = ".held"
HELD_SENTENCE = "this workspace is held by the studio's owner"
# the people's share links (person_links.py), kept by the front for them all (install.sh --share-links)
LINKS_DIR = ".share-links"
# what a person reads when their workspace was reset, or its serve restarted, while their request waited at the front
RESET_SENTENCE = "Your workspace was reset or restarted while this waited for its turn, so it was not run."
# the front's file of which serve run each id it answered a press with names (queued_presses.py), beside it
PRESSES_FILE = ".presses.json"
# Above the shared cap's mark, a serve unused this long and working on nothing is stopped early (_relieve_shared_cap).
# Three minutes outlasts an agent's usual gap between calls, so a working agent's serve keeps its warm workers.
PRESSED_IDLE_S = 3 * 60
# Design section 4: a person at rest holds nothing when the box needs the memory, but one with a token agent keeps
# PRESSED_IDLE_S, which outlasts the agent's usual gap between calls and keeps its page handles (mcp_pages.py,
# AGENT_KEEP_S); a folder pair's requests come from the person's page, so they are the person's own. Any other
# person's serve may be stopped for room once they did nothing for RESTING_S after their last request ended, which
# outlasts their reading of one result between two clicks. It is no less than IDLE_CHECK_S, so an
# answer _check_idle got before a person's last action has expired before that person may be stopped again.
RESTING_S = 30
# The front's status counts the people who made a request (theirs or their agent's, a page's own poll aside) in the
# last ACTED_LATELY_S (PersonalFront.acted_lately): a release window waits a while for few of them,
# because each release starts every person's serve again
ACTED_LATELY_S = 180
AGENT_KEEP_S = 15 * 60
# The requests a visible page sends by itself (page_poll()): its activity poll, about once a second
# (webui/agentactivity.js), and the reads in POLLED, which mark themselves with POLL_HEADER: its workspace item's
# status read every two minutes (webui/wsdata.js), an imported kernel's follow of its rebuilds, a long poll held up to
# 25 s and sent again at once (webui/importview.js FOLLOW), the GPU chip's open popover's queue and warm reads,
# every 3 and 20 s (webui/boundary.js liveOpen), and an attached agent folder's keep-alive report of the page's
# unchanged settings table, every 5 minutes (webui/pairloop.js reportSettings). They are not the person's activity:
# they move the expiry clock (Backend.last), so a page left open never lets its workspace expire, but not the rest
# clock (Backend.acted), the keep-alive report aside, which moves neither (CLOCKLESS). They hold the serve off its idle
# stop only for POLL_KEEPS_S, and their open requests not at all (_busy_requests), and while the person's serve is
# stopped the front answers them itself, so a poll never starts it.
POLL_HEADER = "X-KScope-Poll"
# All the polls are GETs but POLL_WRITE, the one write that may be a poll: it stores nothing but the in-memory table a
# page last sent (serve/page_settings.py), which an agent reads while the page is open, so it is the page's presence
# and none of the person's work. A changed table goes unmarked, as the person's action. The marked keep-alive moves no
# clock at all, because the page sends it from a hidden tab too: a person who minimised the window and left would
# otherwise keep their serve 4 hours and 15 minutes past their last action rather than 15 minutes, and their workspace
# for as long as the tab stays open. It only refreshes a running serve's table, and an agent that works keeps the
# serve up by its own calls, which are real actions.
POLL_WRITE = "/api/page_settings"
POLLED = ("/api/status", "/api/import_events", "/api/gpu_queue", "/api/gpu_warm", POLL_WRITE)
# A page's say: which kernel it shows, every 5 minutes, hidden tabs too (webui/app_load.js:sayKernelOpen), for the
# workspace rules of the person's own serve (space_rules.note_open). It moves no clock, so an open tab neither keeps a
# person's serve from its idle stop nor their workspace from expiring, and it reaches only a running serve: a stopped
# one runs no rules, and when it starts again the page says so before its first pass (page_poll, admit).
SAYS = ("/api/kernel_open",)
# The page's requests that move no clock and reach only a running serve (admit): its says and its settings keep-alive.
CLOCKLESS = SAYS + (POLL_WRITE,)
# how long a serve asked to give up a warm worker is left alone before it is asked again (_shed_warm), so
# the next person's turn comes while that one's retire runs, and how long its answer, a count, may take: as
# long as the "running" ask's, since a missed answer closes the serve's control pipe and so stops it
SHED_AGAIN_S, SHED_ANSWER_S = 10.0, 10.0
# How long a person's start waits for a public template that is still warming before it falls back to the cold
# one (_template). The warm-up took 26 to 45 s on a loaded host, so this outlasts it; the person's
# page waits as it does for any serve start. TEMPLATE_WAIT_S bounds that wait and the cold template's own
# together: it is what the cold one alone had before, so a start still ends within admission's HOLD_MAX_S.
WARM_WAIT_S, TEMPLATE_WAIT_S = 60.0, 150.0
# How often the front's loop starts a new warm template in place of one that failed while the cold one is in use
# (_loop): a warm-up past its thread join (zygote._THREAD_JOIN_S) on a busy box fails, and a second one finds the
# scheduler's fast-load cache the first one built, but a warm-up that fails every time must not run every second
WARM_RETRY_S = 600.0

# how long a serve has to answer a drain's "held" ask (_ask_held): as long as the others', for the same reason;
# and how often such an ask looks whether the front stops, so the front's close never waits on one
HELD_ANSWER_S, ASK_ABORT_SLICE_S = 10.0, 0.2
# how long such an ask's command may take to go, and its answer to come whole once it has begun (_ask)
ASK_FRAME_S = 1.0
# what a request gets whose serve the release's restart ended under it, and how long its own thread waits
# for that answer to be written before it returns, which closes the connection
CUT_WRITE_S = 5.0
CUT_BY_RESTART = ("CUDA Explorer restarted for an update before this answered, so it may not have finished. After "
                  "the update, which takes about a minute, look for its result, and send it again if it is not "
                  "there.")
# Above this share of the people's shared cap the front asks for idle warm workers (_shed_warm), between the
# busy level's mark (3/4) and the mark where idle serves stop (7/8): every worker given up costs its person a
# fresh one at their next action, so shedding starts only where the room left (6 GiB of 32) is what a few
# compiles at once take. At 3/4, 22 people acting every 20 s lost 0.4 s on their median compile and edit to it.
SHED_MARK = 13 / 16
# Above this share of the people's shared cap the front kills the youngest heavy compiler (_stop_heavy, design
# section 5, step 3). It is past the mark where idle serves stop (7/8) and 2 GiB short of 32 GiB, where the kernel
# kills a whole person's serve: one heavy compile grows by about 0.1 GiB a second (CuTe 79a: 5.14 GiB in 47 s), so
# two of them close that gap in about ten seconds, which leaves the front a few ticks to act.
STOP_HEAVY_MARK = 15 / 16
# At most one such kill per this many seconds: a killed compiler's memory is free at once, and the front reads the
# people's memory each second, so the next kill is decided on two readings taken after the last one, and still
# comes before two growing compiles could close the 2 GiB gap.
STOP_HEAVY_AGAIN_S = 3.0
# How long people.pressed() keeps every serve in its fast 10 s idle-worker reap after _stop_heavy kills a heavy
# compiler, so serves stay lean while the box settles without changing box_level.FALL_AFTER_S (which HEAVY_QUEUE_S
# depends on).
HEAVY_PRESSED_HOLD_S = 60.0
# A compiler is heavy above this resident size. It is over the very busy level's 2 GiB limit on one compile
# (box_level.COMPILE_LIMITS), because that limit is on data size, and a compile under it can still be a little over
# 2 GiB resident (code and shared maps count there too); the heavy build the limits were set against is 5.14 GiB.
STOP_HEAVY_RSS = 3 << 30
HOP_TIMEOUT_S = 3600            # the front door's own wait for a serve (frontdoor.py:BACKEND_TIMEOUT_S)
# Once a person's serve has sent its reply's head, each receive of its body waits at most REPLY_IDLE_S, and all its
# reads together at most REPLY_WAIT_S, but the progress stream of a run on the person's own GPU (NDJSON, a line every
# 15 s while the run lasts), whose reads may take HOP_TIMEOUT_S in all, as long as the front door waits for a serve. The
# head itself has HOP_TIMEOUT_S in all, because a long operation answers only at its end. Every receive ends when its
# reply's time runs out, a chunk's size line and trailers included, so a serve that trickles its reply holds a front
# thread and its client no longer (_HopFile, _ServeReply, _BodyWait).
REPLY_IDLE_S = 60
REPLY_WAIT_S = 600
# The bytes a reply's head may take, any 100 Continue heads before it included, and the bytes one read of its body may
# receive past what it asks for: a chunk's size line, which http.client takes up to 64 KiB long, the line ends around
# a chunk and its reader's 8 KiB refills, and the trailer lines after the last chunk. A real serve's head is a few KiB
# and its framing a few bytes a chunk, so a serve that floods 100 Continue heads or trailer lines as fast as the hop
# carries them is cut within milliseconds rather than when the reply's time runs out (_HopFile).
REPLY_HEAD_BYTES = 64 << 10
REPLY_FRAMING_BYTES = 128 << 10
# The reader's refill over a reply (_ServeReply), set here rather than left to io's default, which a later release may
# raise, because each refill counts toward the two bounds above: a refill as large as REPLY_HEAD_BYTES would refuse a
# healthy reply's head together with the start of its body
REPLY_READ_BUFFER = 8 << 10
# Above this share of the people's shared cap (the busy level's memory mark) the front asks idle serves whether they
# still run anything (_check_idle), and a "nothing" counts for IDLE_CHECK_S toward the memory admission may take
# back from them (_idle_held)
BUSY_MARK = 3 / 4
IDLE_CHECK_S = 30.0
# the check asks a serve again this long before its answer lapses, so each answer it reports as standing
# (idle_answered) still stands at the next round of admission, the loop's next second
IDLE_CHECK_LEAD_S = 2.0
# the most serves one idle check asks, each with a 10 s answer window, which the relief and the shed wait for
IDLE_CHECK_EACH = 4
# the owner's free of old data in every person's workspace (PersonalFront.free_each): how many people
# at once, and how long a person's serve may take to answer a dry run, which each open of the owner's
# popover asks, and a free
FREE_AT_ONCE = 4
FREE_DRY_HOP_S = 15
FREE_HOP_S = 300
# the owner's dry run answers their popover, which waits for it (webui/wsdata.js:DRY_ASK_MS), so the
# people's workspaces are measured within this many seconds after the owner's own (usage.py:
# _op_workspace_free), and a person not measured by then reads as one that did not answer in time
FREE_DRY_BUDGET_S = 10
BOOT_HEADER = "X-KScope-Personal-Backend"
# The door's mark on a request of a temporary account, or of its agent, while the box is busy (studio/cloud
# frontdoor.py BUSY_HEADER, door_load.py): the front refuses such a request when it would build, act or run on the GPU
# (send_box_busy), and passes its reads. The mark only takes away, and the door drops a client's own copy before it marks.
BUSY_HEADER = "X-KScope-Busy"
# The door's mark on every request of a temporary account or of its agent (studio/cloud frontdoor.py
# TEMPORARY_HEADER): the share links they make go in the temporary accounts' part of the store
# (person_links.TEMPORARY_STORE_MAX_BYTES). It too only takes away, and the door drops a client's own copy.
TEMPORARY_HEADER = "X-KScope-Temporary"
POLICY_HEADER = "X-KScope-Personal-Policy"
ACTIVITY_HEADER = "X-KScope-Personal-Activity"
# The front's word on its queue to a person's serve, which /api/status shows (personal_backend.Person.front)
FRONT_HEADER = "X-KScope-Personal-Front"
# The principal the front resolved for a request it hands to a person's serve, as a JSON string,
# which that serve trusts only beside its boot key (person_actor), so the serve needs neither the
# door's actor key nor the agents' tokens (personal_backend.FRONT_SECRETS).
PERSON_ACTOR_HEADER = "X-KScope-Person-Actor"
# The MCP tool the front charged a tools/call whose body it did not parse, by the name its first 8 KiB give
# (person_budget.called_tool), a retired or unknown one's included, for which its serve runs nothing. Those bytes cannot show that no later key names another tool, which the serve's parse
# would take, so the serve's MCP dispatch refuses a call to any other tool, or with more than one stamp
# (mcp_binding.charged_refusal). The front never passes on a client's copy, however it is spelled (_proxy). A large
# MCP message whose first 8 KiB name another method than tools/call is stamped NO_TOOL, which names no tool, so its
# serve runs none for it, however its params go on (person_budget.called_method).
CHARGED_TOOL_HEADER = "X-KScope-Charged-Tool"
NO_TOOL = "-"
# The arguments the front charged a request whose body it did not parse by, as their first 8 KiB set them
# (person_budget.head_arguments): {key: person_budget.charged_value} as JSON, of the HEAD_KEY that made its charge and
# of a build's kernel name, which says whether it waits for a slow turn. A key past those bytes may set another value,
# which the serve's parse would take, so the serve refuses a request whose own parse differs, or with more than one
# stamp (mcp_binding.charged_arguments_refusal), and a scan that a client fooled costs a refusal, never a free run.
# A HEAD_KEY those bytes do not set for certain is stamped RUN_UNSETTLED when the front charged its GPU run: a serve
# whose parse finds it asks for none answers with RUN_UNUSED_HEADER, and the front gives the run back. One the front
# charged no run for, as the hour had none left, is stamped RUN_DROPPED for a build, whose serve drops an early run its
# parse finds, as the front drops a parsed one, and false for any other op, whose serve refuses a run it finds.
CHARGED_ARGUMENTS_HEADER = "X-KScope-Charged-Arguments"
RUN_UNUSED_HEADER = "X-KScope-Charged-Run-Unused"
# A build parked with no phase-B job (a manual build's, and any build's while KSCOPE_EAGER_PHASE_B is off) compiles
# its phase B, the split and the identity proof, inside the collect of its token, which the front lets through as no
# action (admission.COLLECT_OPS), and so does an op that collects a manual build's proof before it runs
# (dispatch._auto_verify_manual). A person's serve compiles that
# proof only in a request whose ADMITTED_BUILD_HEADER names its kernel, which the front sets on its one resend of a
# request let through as a build of that kernel (_admit_as_build) and passes on from no client (_FRONT_HEADERS).
# Any other such request is answered 409 build_unadmitted before the serve takes the build's token
# (recompile_phased.proof_refusal). That 409 is the serve's first answer to the request, unless the serve answered it
# pending or began its stream first. It does so for a run a restart handed over after its submit, and otherwise when,
# as it judged before that answer, the build was not the first one the op waits for, or its own record did not hold
# the build parked, as in the moment after a worker parks a build and before the serve records it
# (dispatch.proof_unadmitted). As a first answer it carries UNADMITTED_BUILD_HEADER naming the kernel, which
# the front reads, as it reads RUN_UNUSED_HEADER. A person's serve names in PARKED_BUILD_HEADER the kernel of the build
# its reply leaves parked, as its own record booked that build with its token, and only while that record still holds
# the build as the headers go (handler.end_headers, worker_pool.parked_kernel): a build's reply names the build it
# parked, and a collect's reply the build of its token while that build stays parked, as after a refusal before the
# take, a put-back for a retry, a cancel before the collect was sent or an answer from a worker that never held the
# build. No reply names a build its request collected itself, as an agent's propose_version does, and no other reply
# names any, as a run's after the collect it ran first left the build parked. The front keeps that kernel on the
# request's action, and on a request it let through once more as a kernel's build it keeps that kernel from the
# request's entry, whatever its reply says, even after the request's own collect ended that proof, while its room
# lingers (admission.Action.parks). The collect of that build's proof takes over the room of only such an action, even
# one the front let through as no kernel's, as a build whose body it did not read (admission.Admission._build_of). So
# in one race, where such a request was let through after a newer build of the kernel was, the collect of the newer
# build's proof takes over the request's room rather than that build's, and waits behind that build's slow turn, or
# for a heavy kernel is refused heavy_build_waiting, while that build's room holds, up to 300 s after its grant. The
# front passes on none of these headers to the client, nor takes any from one (_FRONT_HEADERS, and
# _SERVE_REPLY_HEADERS, which does not list them).
ADMITTED_BUILD_HEADER = "X-KScope-Admitted-Build"
UNADMITTED_BUILD_HEADER = "X-KScope-Unadmitted-Build"
PARKED_BUILD_HEADER = "X-KScope-Parked-Build"
_UNLOADABLE = set()     # people whose failed load the lifetime loop already logged, so it logs each once
# A removed workspace leaves a small note under <people>/.removed, so the person's next request
# says it was removed and why rather than silently opening an empty workspace. The note holds only
# the reason, and it lasts until the person starts again (POST START_PATH) or for REMOVED_NOTE_S,
# the longest a sign-in made before the removal lasts.
REMOVED_DIR = ".removed"
REMOVED_SCHEMA = "kscope-removed@1"
REMOVED_NOTE_S = 14 * 24 * 3600
REMOVED_HEADER = "X-KScope-Workspace-Removed"
# The starting kernels' bake (serve/starting_bake.py): the release's own build of the starting set, which every new
# person's serve imports. It holds no person's bytes, and no person is named by a dot (person_dir_ok).
STARTING_DIR = ".starting"
# Whose page sent this request (webui/kssession.js sends its shell's data-kg-person, handler.py:_storage_owner).
# A tab one person left open keeps running after someone else signs in on that browser, and its requests then
# carry the new person's sign-in: the front refuses them with PAGE_REFUSED, so nothing the old page holds, such
# as its unbuilt source, is written into the new person's workspace. The page reloads when it sees it.
PAGE_PERSON_HEADER = "X-KScope-Page-Person"
PAGE_REFUSED_HEADER = "X-KScope-Page-Refused"
START_PATH = "/start-again"
# The inline SASS reference's script (handler_api._inline_sass_reference_get), which the reference page loads as a
# script: the root answers it for every person (_personal_route), because no person's serve may send a script
INLINE_SASS_REFERENCE_JS = "/api/inline_sass_reference.js"
_HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                "te", "trailer", "transfer-encoding", "upgrade"}
# What the front never passes on to a person's serve: its own hop's headers, which it sets itself,
# the door's signature, which that serve cannot check, an agent's bearer token, which it must never
# hold, the door's likely-person tags, which only the front reads, and the words on a build's admission,
# which pass only between the front and the serve
_FRONT_HEADERS = {BOOT_HEADER.lower(), POLICY_HEADER.lower(), ACTIVITY_HEADER.lower(), FRONT_HEADER.lower(),
                  PERSON_ACTOR_HEADER.lower(), CHARGED_TOOL_HEADER.lower(), CHARGED_ARGUMENTS_HEADER.lower(),
                  ADMITTED_BUILD_HEADER.lower(), UNADMITTED_BUILD_HEADER.lower(), PARKED_BUILD_HEADER.lower(), "host",
                  "x-kscope-actor",
                  "x-kscope-actor-sig", "x-kscope-actor-ts", "authorization", likely.SEEN_HEADER.lower(),
                  likely.SEEN_SIG_HEADER.lower(), "x-kscope-visitor", "x-kscope-visitor-sig", "x-kscope-visitor-ts",
                  BUSY_HEADER.lower(), TEMPORARY_HEADER.lower(), activity_log.ID_HEADER.lower()}
# The headers of a person's serve's reply that the front sends on to the person's browser (_relayed_head): what the
# serve sends and the page reads. The front sends its own nosniff, Cache-Control word, Referrer-Policy, CORP,
# X-Frame-Options and Content-Security-Policy after them (handler.end_headers), and its own framing; what the serve says
# to the front alone (RUN_UNUSED_HEADER and the build words) is read before and never sent on.
_SERVE_REPLY_HEADERS = {"content-length", "content-encoding", "content-range", "accept-ranges", "etag", "last-modified",
                        "cache-control", "expires", "vary", "retry-after", "allow", "server-timing", "x-json-bytes",
                        "x-ks-event", "x-ks-seq", "x-kernelscope-verdict"}     # the last is verdict.VERDICT_HEADER
# The types a person's serve may answer on a path under the app's policy (csp.policy), where no reply of a serve may be a
# page, a script or a stylesheet of the studio's origin: its API's JSON and NDJSON, text, Markdown and downloads.
_SERVE_REPLY_TYPES = {"application/json", "application/x-ndjson", "text/plain", "text/markdown",
                      "application/octet-stream", "application/gzip", "application/x-hdf5"}
PLAIN_TYPE = "text/plain; charset=utf-8"

# Where the front keeps its tally between releases, and how often it writes it (PersonalFront._write_tally).
TALLY_FILE = ".front-tally.json"
TALLY_EVERY_S = 60.0
TALLY_BOUND = 1e15                      # past this no number in a tally file is a front's

# The largest request body the front parses. It runs in one process for every signed-in person, and a body
# built to be costly to parse holds the interpreter lock for 150 ms at 8 MiB (validate._MAX_BODY), so one person
# sending such bodies would stall everyone's requests. A larger body goes on to the person's serve as it came, and the
# front judges a POST of one from its headers, as the costliest request its route allows (_costliest). The page's
# requests stay under it except for a long source or SASS draft, which tests/test_personal_unread_body.py lists with
# what each is charged.
PARSE_MAX_BYTES = 256 << 10
HELD_BYTES_PER_PERSON = 16 << 20
HELD_BYTES = 256 << 20
HELD_SMALL_RESERVE = 32 << 20
LARGE_RECEIVES_PER_PERSON = 4
LARGE_RECEIVES = 16
BUSY_RETRY_AFTER_S = 5
RECEIVE_FLOOR_BYTES_S = 64 << 10
RECEIVE_GRACE_S = 10.0
HELD_REQUESTS_PER_PERSON = 8
HELD_BODYLESS_PER_PERSON = 32
# A person's requests held until their answer, their agent's included: a request's own mark makes it the agent's
# (principal.agent_tagged), so two counts would only double what one person holds. Eight of a person's tabs hold at
# most 184 as their builds end together (about 23 each, 112 with a body and 72 without), which HTTP/2 to the
# edge lets them send at once, and 72 more leave room for an agent's calls beside them, so the agent never pushes its
# person's own page load to the waiting page. Two counts of 192 each held up to 384.
HELD_TO_ANSWER_PER_PERSON = 256

LINGER_S = 2.0
LINGER_BYTES = 1 << 20
LINGER_BUFFER_BYTES = 4 << 10
LINGER_PER_PERSON = LARGE_RECEIVES_PER_PERSON
LINGER_AT_ONCE = 16 * LINGER_PER_PERSON

# How long a browser's page load waits for room before it gets the waiting page, which asks again after
# WAITING_AGAIN_S, and how long a start or page load nobody asks for any more keeps its place.
LOAD_PAGE_WAIT_S = 5.0
WAITING_AGAIN_S = 3
LOAD_STALE_S = 15.0

REFUSED_WHOLE_BYTES = 8 << 10
REFUSED_HEAD_BYTES = 1 << 10
REFUSED_LINGER_S = 1.0
REFUSED_PIECE_BYTES = 64 << 10
REFUSED_DRAINS_PER_PERSON = 2
REFUSED_DRAINS = 8

# The front's log says each person's refusals of one kind, the rate's or the hour's, at most once this often
# (RefusalLog).
REFUSALS_SAID_EVERY_S = 60.0
# The most deleted accounts RefusalLog keeps, so a refusal noted just after its account's delete is never said
FORGOTTEN_MOST = 1024

# A request whose person's activity clock cannot be written goes on with the clock in memory (_keep_clock), and the
# lifetime loop writes it again every CLOCK_RETRY_S until a write goes, so a front that restarts reads it. The front
# says so at most once a CLOCK_NOTE_S, with how many writes failed since and the latest person and error: on a full
# disk every request's write fails, which would otherwise print a line for each.
CLOCK_NOTE_S = 60.0
CLOCK_RETRY_S = 10.0
_unwritten_clocks = {"said": float("-inf"), "since": 0, "latest": ""}
_unwritten_clocks_mu = forksafe.fresh(threading.Lock())
CLOCKS_FILE = ".clock-floor"
PERSON_FLOOR = ".clock-floor-"
_clock_floor_mu = forksafe.fresh(threading.Lock())
# held by the front that serves the people directory (_front_lock); a second front waits this long for it, then
# refuses to start
FRONT_LOCK = ".front.lock"
FRONT_LOCK_WAIT_S = 30.0

from .people_backends import (  # noqa: E402, F401
    Backend,
    PeopleBackendsMixin,
    _is_int,
    _starting_untold,
    listening_port,
    post_to_serve,
    send_pickled,
    start_refusal_code,
    start_reply,
)
from .people_http import (  # noqa: E402, F401
    BOX_BUSY_CODE,
    BUSY_CODES,
    HELD_BUSY,
    LARGE_BUSY,
    REQUESTS_BUSY,
    REQUEST_REFUSAL_CODES,
    Capped,
    HeldBodies,
    RefusalLog,
    RefusedDrains,
    Removed,
    Resting,
    Unavailable,
    _ANSWERED,
    _ANY_GPU_BODY,
    _LoadTurn,
    _PENDING,
    _REMOVED_PAGE,
    _RETRY_PAGE,
    _WriterBy,
    _at_hand,
    _bare,
    _call_id,
    _client_gone,
    _costliest,
    _drain_name,
    _front_held_most,
    _held_busy,
    _linger,
    _named_build,
    _receive,
    _receive_refused,
    _refusals_line,
    _requests_busy,
    _resends,
    _send_at_once,
    _send_retry_page,
    _stale_page,
    _whole_call_id,
    _write_by,
    page_poll,
    refused_release_soon,
    resting_answer,
    send_bodies_busy,
    send_box_busy,
    send_over_budget,
    send_page_refused,
    send_refusal,
    send_refused,
    send_release_soon,
    send_removed,
    send_too_fast,
    send_too_fast_page,
    send_too_fast_unread,
    send_waiting,
)
from .people_store import (  # noqa: E402, F401
    PeopleStoreMixin,
    _FREE_CODE_RE,
    _FREE_COUNT_MAX,
    _FREE_HOP_MAX,
    _FREE_REPLY_MAX,
    _FreeHop,
    _GUEST_RE,
    _a_count,
    _busy_homes,
    _busy_requests,
    _clean_tally,
    _clock_failed,
    _clock_floor,
    _compile_mark,
    _drop_own_floor,
    _expired,
    _expires_at,
    _free_answer,
    _front_lock,
    _hold_people_dir,
    _home_exclusive,
    _home_lock,
    _home_lock_path,
    _idle_since,
    _install_record,
    _keep_clock,
    _keep_held_clock,
    _missing,
    _note_unwritten_clocks,
    _own_floor,
    _own_floor_path,
    _own_home,
    _own_work,
    _person_keys,
    _raise_floor,
    _read_capped,
    _read_tally,
    _removable,
    _restart_clock,
    _set_floor,
    _stoppable_since,
    _write_clock,
    check_people_policy,
    guest_id,
    person_actor,
    person_agents,
    person_dir_ok,
    personal_data_present,
    policy_refusal,
    pressed,
    public_links,
)


@dataclass(slots=True)
class _ProxyPlan:
    """Validated pre-admission request metadata for :meth:`PersonalFront._proxy`."""
    entry: object
    key: str
    actor: object
    path: str
    op: object
    rpc_id: object
    for_agent: bool
    body: bytes
    length: int
    first: int
    unread: bool
    kernel: object
    build_kernel: object
    building: bool
    acting: bool
    forks: bool
    reading: bool
    pends: bool
    takes_pending: bool
    gpu_run: bool
    charge: dict
    stamp: dict
    unsettled: bool
    poll: object
    asked_at: float
    charged_tool: object
    no_tool: bool
    activity_kind: str = "other"        # its kind in the owner's activity log (activity_log.kind_of)
    activity_id: object = None          # its id there, from the front's admission until it goes through (_proxy)
    served: tuple = (None, None)        # (listener, boot key) of the serve it was admitted to (_proxy_admit_backend)


@dataclass(slots=True)
class _ProxyRun:
    """Mutable admission, press, and upstream forwarding state for one request."""
    body: bytes
    out: object
    late: bool
    action: object = None
    press: object = None
    compiled_before: object = None
    connection: object = None
    response: object = None
    whole: object = None
    serve_id: object = None
    parks: object = None
    used: object = None
    sent: bool = False
    activity_id: object = None          # its id in the owner's activity log, when that follows it (_proxy)
    outcome: object = None              # and how it ended there, when the front ended it


class ReplyRefused(http.client.HTTPException):
    """A person's serve's reply the front does not send on (_relayed_head), or whose body took too long (_BodyWait):
    before the reply's head has gone the front answers its own 503 under ``code`` (_proxy), and after it the reply is
    cut."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _relayed_head(response, path, framed):
    """The status and headers of a person's serve's ``response`` to ``path`` (the request's, query and all) that the
    front sends on to the person's browser, as (status, [(name, value), ...]). A person's serve is their own code's to
    change, so only what their page reads goes on: a status of 2xx, 304, 4xx or 5xx, or the serve's own folder redirect
    (a 301 to the path with a slash added, handler.send_head); the headers in _SERVE_REPLY_HEADERS, but Content-Length
    when the front frames the body again (``framed``); Content-Disposition only as a download; and a Content-Type that
    its path's policy keeps from being a page, script or stylesheet of the studio's origin, plain text where the serve
    names none on a path outside the sandbox, so no browser guesses one. Any other status raises ReplyRefused."""
    status = response.status
    parts = urllib.parse.urlsplit(path)
    folder = urllib.parse.urlunsplit(parts._replace(path=parts.path + "/"))
    # a path that names a host ("//host/x", which the stdlib parse collapses only in newer releases) has no folder here
    redirect = (status == 301 and not parts.scheme and not parts.netloc and parts.path.startswith("/")
                and response.getheader("Location") == folder)
    if not (200 <= status < 300 or status == 304 or 400 <= status < 600 or redirect):
        raise ReplyRefused("personal_backend_reply_refused", f"the person's serve answered {status}")
    headers = [("Location", folder)] if redirect else []
    for name, value in response.getheaders():
        lower = name.lower()
        if (lower in _SERVE_REPLY_HEADERS and not (framed and lower == "content-length")
                or lower == "content-disposition" and value.strip().lower().startswith("attachment")):
            headers.append((name, value))
    types = response.headers.get_all("Content-Type") or []
    if types and status != 304:
        # several types, or one with a comma, is read as its last one by a browser
        ctype = types[0] if len(types) == 1 and "," not in types[0] else PLAIN_TYPE
        if csp.sandboxed(path):
            if csp.download_only(path, ctype):
                ctype = "application/octet-stream"
                headers = [(n, v) for n, v in headers if n.lower() != "content-disposition"]
                headers.append(("Content-Disposition", "attachment"))
        elif ctype.split(";", 1)[0].strip().lower() not in _SERVE_REPLY_TYPES:
            ctype = PLAIN_TYPE
        headers.append(("Content-Type", ctype))
    elif status not in (204, 304) and not csp.sandboxed(path):
        headers.append(("Content-Type", PLAIN_TYPE))
    return status, headers


class _HopFile(io.RawIOBase):
    """The bytes of a person's serve's reply as the hop's socket ``sock`` gives them, for a _ServeReply to read. No
    receive waits past ``idle`` seconds, nor past ``until``, a time on the monotonic clock that ends the reply's time in
    all (None for no end), so a serve that trickles any part of its reply is cut when that time is up: its head, or a
    chunk's size line or trailer lines, which http.client reads inside one read of the body, as well as the body.
    ``ran_out`` says whether the last receive's wait was to end at ``until`` rather than after ``idle``. Once the file
    has received more than ``most`` bytes in all (``received``; None for no bound) it refuses the reply, so a serve
    that floods 100 Continue heads or trailer lines, which never wait, is cut by their bytes. The file holds the socket
    open until it is closed, as http.client's own file does."""

    def __init__(self, sock, idle, until, most):
        super().__init__()
        self.sock, self.idle, self.until, self.ran_out = sock, idle, until, False
        self.received, self.most = 0, most
        self.raw = sock.makefile("rb", buffering=0)

    def readable(self):
        return True

    def readinto(self, buffer):
        left = math.inf if self.until is None else self.until - time.monotonic()
        self.ran_out = left < self.idle
        if left <= 0:
            raise TimeoutError("the person's serve's reply took all of its time")
        self.sock.settimeout(min(self.idle, left))
        got = self.raw.readinto(buffer)
        self.received += got or 0
        if self.most is not None and self.received > self.most:
            raise http.client.HTTPException("the person's serve sent more head or framing than a reply takes")
        return got

    def close(self):
        self.raw.close()
        super().close()


class _ServeReply(http.client.HTTPResponse):
    """A person's serve's reply on a hop (_hop), read through a _HopFile (``hop``): its head has HOP_TIMEOUT_S and
    REPLY_HEAD_BYTES in all, because a long operation answers only at its end, and once the head is read each receive
    of its body waits at most REPLY_IDLE_S, within the time and bytes _BodyWait gives each read. The file keeps the
    hop's socket open for the reply where http.client lets go of it, once a head says the connection closes, as the
    front's request always does (_proxy_hand_over), and the reply's close closes it."""

    def __init__(self, sock, *args, **kwargs):
        super().__init__(sock, *args, **kwargs)
        self.hop = _HopFile(sock, HOP_TIMEOUT_S, time.monotonic() + HOP_TIMEOUT_S, REPLY_HEAD_BYTES)
        self.fp.close()                     # http.client's own file over the socket, which the hop's replaces
        self.fp = io.BufferedReader(self.hop, buffer_size=REPLY_READ_BUFFER)

    def begin(self):
        super().begin()
        self.hop.idle, self.hop.until, self.hop.most = REPLY_IDLE_S, None, None


def _hop(port):
    """A connection to the person's serve listening on ``port``, whose replies are _ServeReply's."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=HOP_TIMEOUT_S)
    connection.response_class = _ServeReply
    return connection


def _answer_part(handler, length):
    """Whether ``handler``'s request, its body declaring ``length`` bytes, is a part of an own-GPU answer as the
    person's serve takes one: a POST of own_gpu.ANSWER_PATH, matched by its path as the serve routes it (handler.py
    do_POST), of at most the 4 MiB a part may be."""
    from .own_gpu import ANSWER_PATH, PART_MAX_BYTES
    return handler.command == "POST" and length <= PART_MAX_BYTES and handler.path.split("?", 1)[0] == ANSWER_PATH


def _rate_cost(handler, length):
    """The tokens of its person's request rate that ``handler``'s request takes, its body declaring ``length`` bytes
    (person_rate.request_cost): a part of an own-GPU answer costs one."""
    return person_rate.request_cost(length, _answer_part(handler, length))


def _say(line):
    """Write ``line`` to the front's log. A log on a full disk loses the line, never the stop or the loop that said
    it."""
    try:
        print(line, file=sys.stderr, flush=True)
    except OSError:
        pass


def _renewal_due(entry, now):
    """Whether ``entry``'s serve stops now whatever it runs: its KernelBox credential's date is FORCED_STOP_MARGIN_S
    away, or has passed (PersonalFront._stop_for_renewal)."""
    return entry.proc is not None and 0 < entry.kbox_until <= now + FORCED_STOP_MARGIN_S


class _BodyWait:
    """A person's serve's reply body, read with the time spent in the serve's reads counted, never the time its client
    takes to read: past REPLY_WAIT_S in all the reply is refused (ReplyRefused personal_backend_too_slow), or past
    HOP_TIMEOUT_S for the progress stream of a run on the person's own GPU. That stream is known by the request
    (``stamped``, PersonalFront._own_gpu_run) as well as by the reply's type, because the type is the serve's to choose
    for any reply. Each read of a _ServeReply ends its receives when the time left runs out (_HopFile.until), or once
    they pass what it asks for by REPLY_FRAMING_BYTES (_HopFile.most); a reply of another kind, which only tests'
    stand-ins make, is checked after each read."""

    def __init__(self, response, stamped):
        from .own_gpu import NDJSON
        self.response = response
        self.hop = response.hop if isinstance(response, _ServeReply) else None
        ctype = (response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
        self.left = HOP_TIMEOUT_S if stamped and ctype == NDJSON else REPLY_WAIT_S

    def read1(self, n):
        started = time.monotonic()
        if self.hop is not None:
            self.hop.until, self.hop.most = started + self.left, self.hop.received + n + REPLY_FRAMING_BYTES
        try:
            chunk = self.response.read1(n)
        except TimeoutError as exc:
            if self.hop is None or not self.hop.ran_out:
                raise                                   # REPLY_IDLE_S with no byte from the serve
            raise ReplyRefused("personal_backend_too_slow", "the person's serve took too long to send its reply") \
                from exc
        self.left -= time.monotonic() - started
        if self.left < 0:
            raise ReplyRefused("personal_backend_too_slow", "the person's serve took too long to send its reply")
        return chunk

    def read(self, n):
        """Up to ``n`` bytes, as HTTPResponse.read gives them, each read counted."""
        parts = []
        while n > 0:
            chunk = self.read1(min(n, 16 * 1024))
            if not chunk:
                break
            parts.append(chunk)
            n -= len(chunk)
        return b"".join(parts)


class PersonalFront(PeopleBackendsMixin, PeopleStoreMixin, likely.LikelyPools):
    links = None        # the people's share links (person_links.PersonLinks), on an install that keeps them

    def __init__(self, srv, directory):
        # first, so a bad setting refuses the start before anything starts (startup.py: "refused to start")
        budget_limits = person_budget.limits_from_env()
        isolation = os.environ.get("KSCOPE_REQUIRE_PERSON_ISOLATION", "0")
        if isolation not in ("0", "1"):
            raise ValueError("KSCOPE_REQUIRE_PERSON_ISOLATION must be 0 or 1")
        self.require_person_isolation = isolation == "1"
        self.isolation_said = set()     # each reason the switch refused a serve for, said once in the front's log
        self.srv, self.people_dir = srv, os.path.realpath(directory)
        if self.people_dir != os.path.abspath(directory):
            raise ValueError("personal_home_symlink: the people directory cannot be a symbolic link")
        # the serve made the people directory and took its lock before it opened the root's work and data, so a second
        # front refused there (_hold_people_dir); this front holds the lock from here until it closes
        (self._front_lock, from_main), srv._people_hold = srv._people_hold, None
        self._mu = threading.Lock()
        self._policy_mu = threading.Lock()      # policy_changed's read and publish, whole
        self._warm_mu = threading.Lock()
        self._backends = {}
        # acted_lately counts from here, so for a while after a start its count covers a shorter span (status.py), and
        # so do a page's polls' POLL_KEEPS_S for a person who has not acted since (_idle_since)
        self.counted_since = time.time()
        # wall time, as the clocks are: no clock this front reads from disk runs from before it (_expires_at)
        self.clock_floor = _clock_floor(self.people_dir, time.time(), from_main)
        self._stop = threading.Event()
        # the requests whose person's serve has them whole and has not answered, which a release's restart answers
        # (answer_cut), by their client connection, and the connections it answered, each with when its answer is out
        self._awaiting, self._cut_answered, self._awaiting_mu = {}, {}, threading.Lock()
        self._jobs = {}
        self._relief_found_none = False         # the last relief job stopped nobody (_relieve_shared_cap)
        self._idle_first = True                 # the idle check's turn at the job slot comes first (_take_back_room)
        # held while a pass holds each person's lock for a moment that says nothing of the person (a level
        # note, _tell_level; a dead-listener probe, _shut_dead_listeners), so the shared-cap relief waits
        # that moment out rather than take it for the person's own work and skip them. Taken only
        # around a lock tried without waiting, so it never waits on a serve. The one wait under it is the
        # probe's proc.is_alive(): for a serve the warm parent forked that has just died, the exit status
        # read waits up to 2 s for the parent (ForkedWorker._read_status), never for the serve.
        self._notes_mu = threading.Lock()
        self._heavy_stopped_at = float("-inf")  # when _stop_heavy last killed a compiler (monotonic)
        self._remote_job = None
        self._remote_retry = 0
        self._clock_retry = 0               # when the lifetime loop next writes the clocks it could not (monotonic)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="people")
        # the lifetime loop's idle stops that ask a person's serve's upkeep, and its quiet upkeeps, which wait on that
        # upkeep, one job at a time, so none holds a worker of the shared pool, and the job it has now
        # (_lifetime_jobs, _upkeep_worker_free)
        self._upkeep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="people-upkeep")
        self._upkeep_job = None
        self._thread = None
        self._prepare_queue, self._prepare_thread = [], None     # prepare(): new persons, one at a time
        self.level = box_level.Gauge()      # how busy the box is, read once a second (_tell_level)
        from .personal_backend import settings_snapshot
        self._settings = settings_snapshot(srv)
        self._settings_generation = 0
        from .person_cgroups import PersonCgroups
        builds = getattr(srv, "preview_builds", False)
        self.cgroups = PersonCgroups(guests=builds)
        if self.cgroups.why:
            print(f"[serve] per-person cgroups are off: {self.cgroups.why}", file=sys.stderr, flush=True)
        if self.cgroups.guests is not None:
            print(f"[serve] {self.cgroups.guest_arches_said}", file=sys.stderr, flush=True)
        # A home whose lifetime lock a process from before this start still holds, asked now that this front holds its
        # own lock and has ended the cgroups of fronts that are gone: that person alone waits for it (_busy_homes)
        for key in _busy_homes(self.people_dir):
            print(f"[people] {key}'s workspace still has a process from before this start, so their serve's start and "
                  f"an erase of their workspace wait for it to end", file=sys.stderr, flush=True)
        from .starting_bake import Bake
        # first: the start kernel's own bake before the whole set, which a new person's page opens at once
        self.bake = Bake(os.path.join(self.people_dir, STARTING_DIR), srv.arch, self.cgroups,
                         room=self._bake_room, first=True)                                    # begun by bake_soon
        # {person key: (their serve's control, the offer copied into their home for a "starting" note)}, kept until
        # it is sent, so a serve whose locks are busy is not given a new copy each second (_tell_level)
        self._note_offers = {}
        # which actions may start (proxy), counting what idle people hold as free (_idle_held)
        # each person's actions in flight are capped at the op slots their serve's capacity gate has, shared and kept
        # for the person, from the same KSCOPE_MAX_PARALLEL_OPS and KSCOPE_PERSON_OPS that cross into their serve
        # (zygote.person_environment)
        from .worker_pool import _gate_sizes
        self.admission = admission.Admission(self.cgroups, stop=self._stop, idle_held=self._idle_held,
                                             level=lambda: self.level.level, idle_check=True,
                                             slots=_gate_sizes(True))
        # the presses answered pending while they wait their turn, read by their ids (queued_presses.py)
        self._presses = queued_presses.Presses(os.path.join(self.people_dir, PRESSES_FILE))
        # each person's builds and shared-GPU runs of the last hour, read back from the front before this one
        self.budget = person_budget.HourlyBudget(budget_limits,
                                                 os.path.join(self.people_dir, person_budget.BUDGET_FILE))
        # the owner's access log: each person's builds, GPU runs, GPU seconds and time used (person_usage.py)
        self.usage = person_usage.UsageLog(os.path.join(self.people_dir, person_usage.USAGE_FILE))
        # the owner's activity log: one line per GPU operation, naming nobody (activity_log.py)
        self.activity = activity_log.ActivityLog(self.people_dir)
        # each person's requests a second (_proxy): person_rate.DEFAULT, or None when KSCOPE_PERSON_REQUEST_RATE is 0
        self.rate = person_rate.rate_from_env()
        self.refused_drains = RefusedDrains()   # the refusals of that rate reading a body now (send_too_fast)
        self.refusals = RefusalLog()            # the rate's and the hour's refusals, said in the log (_note_refused)
        self.bodies = HeldBodies()              # the request bodies held now, from their read to their serve (_take_in)
        self._own_gpu_offered = False           # whether people may run on their own Modal GPU (_offers_own_gpu)
        # the tally of the front that ran before this one, which wrote it each minute and at its close (_write_tally)
        self._tally_path = os.path.join(self.people_dir, TALLY_FILE)
        self._tally_before = _read_tally(self._tally_path)
        # written at the loop's first step, so a front that dies within its first minute leaves its own period, not
        # the one before it, for the next front to read as the previous
        self._tally_at = float("-inf")
        # A person's serve's own view of the filesystem (person_view.py). A box that cannot make one
        # says so here once and in its status, and serves people without it unless this front requires
        # person isolation, where it refuses them (people_backends.isolation_refusal).
        from . import person_view
        why = person_view.probe()
        if why:
            print(f"[serve] WARNING: namespace view: off, so a person's serve can still change the mode "
                  f"and times of files it does not open: {why}", file=sys.stderr, flush=True)
        from . import zygote
        self.warm = zygote.Zygote(srv.arch, None, personal=True)
        self._warm_born, self._warm_said = time.monotonic(), None     # _loop says once when each is ready
        self.cold = None
        self._warm_retry_at = 0.0              # when _loop may next replace a failed warm template (monotonic)
        # warm templates with no interpreter copy of their own that a new one replaced, each kept until no serve forked
        # from it is left, and when the next may be replaced (people_backends._renew_copyless_warm)
        self._replaced_warms, self._copy_retry_at = [], 0.0
        from .personal_backend import kernelbox_reach, public_reads
        # refuses, by name, a KernelBox proxy on loopback, from which a person's serve could reach the
        # front, so the front does not start
        kernelbox_reach()
        self.read_roots = public_reads([self.people_dir, srv.data_dir, srv.workdir])
        self._likely_init()
        from .guests import GuestServe
        # the door's visitors' builds (serve/guests.py), on a front started with them on
        self.guests = GuestServe(self) if builds else None
        # the people's share links, which visitors open as guests of that guest serve (install.sh --share-links); a
        # front with links off keeps none, so none outlives an erasure while they were off
        from .person_links import PersonLinks
        if getattr(srv, "share_links", False):
            self.links = PersonLinks(os.path.join(self.people_dir, LINKS_DIR))
        else:
            PersonLinks.remove_all(os.path.join(self.people_dir, LINKS_DIR))

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True, name="people-lifetime")
        self._thread.start()

    def target(self, actor, loopback):
        from .principal import person_of, resolve_role
        from .page_surface import owner_console
        if actor == "human:owner" or (actor == "human:local" and loopback) \
                or resolve_role(actor) == "admin" or owner_console(actor):
            return None
        key = guest_id(person_of(actor))
        if key is None:
            raise Unavailable("principal_required", "this identity names no personal workspace")
        return key

    def _offers_own_gpu(self):
        """Whether this install offers people their own Modal GPU (own_gpu.setup_offered), asked only when a GPU run
        is refused; a yes is kept, as own_gpu.status_block keeps it, since the check hashes the bundle, and a no is
        asked again, in case the bundle arrives after the front started."""
        if not self._own_gpu_offered:
            from .own_gpu import setup_offered
            self._own_gpu_offered = setup_offered()
        return self._own_gpu_offered

    def _own_gpu_run(self, handler, plan):
        """Whether ``handler``'s request is a run on the person's own GPU, as the person's serve takes one
        (handler.py's _gpu_stamped): a POST of an own-GPU op to its /api path carrying own_gpu.JOB_HEADER, on an install
        that offers that GPU. Its progress stream may last longer (_BodyWait), and the header alone is the person's to
        send on any request, so it is not enough."""
        from .own_gpu import JOB_HEADER, OPS
        return handler.command == "POST" and handler.headers.get(JOB_HEADER) is not None \
            and plan.op in OPS and plan.path == f"/api/{plan.op}" and self._offers_own_gpu()

    @property
    def view_off(self):
        """Why people's serves here get no view of their own, or None (person_view.off_reason)."""
        from . import person_view
        return person_view.off_reason()

    def admit(self, key, kernel=None, connection=None, start_again=False, soon=False, tags=(), prepared=False,
              poll=None, begin=True):
        """Open ``key``'s workspace. A removed one refuses with Removed until ``start_again``.

        With ``soon`` (a page's shell, which the root answers itself) admission gives its refusals
        and resets activity before the answer, as always, but starts a stopped serve, or brings it
        the settings, on the front's pool, so the fork overlaps the page's file loads instead of
        delaying its first byte. The page's next workspace request waits for that start on
        ``entry.mu``, or meets the refusal of a start that failed. ``tags`` are the door's signed
        tags for this request (section 10), recorded with the clock. A page's own ``poll`` (page_poll, its
        path) moves the expiry clock but not the rest clock, and raises Resting rather than start a stopped
        serve, so the proxy answers it; a page's say and its settings keep-alive (CLOCKLESS) move neither
        clock. With ``begin`` false it starts no serve (Start again: the page load that follows reserves its
        start)."""
        entry = self.backend(key)
        with entry.mu:
            if self._stop.is_set():
                raise Unavailable("personal_front_stopping", "the personal front is stopping")
            if entry.deleted:
                # a request that passed the door before the delete, or a reset's late build: nothing comes back
                raise Unavailable("principal_required", "this person deleted their account")
            if entry.held:
                # before the clock moves: a held person's requests neither start their serve nor count as use
                raise Unavailable("workspace_held", HELD_SENTENCE)
            now = time.time()
            ttl_hours = self.srv.personal_settings()["ttl_hours"]
            if entry.failure or _expired(entry, ttl_hours * 3600, now, self.clock_floor):
                result = self._remove(entry, "expired")
                if not result["removed"]:
                    why = self._removed_why(key)
                    if why is not None:
                        raise Removed(why, ttl_hours, pending=start_again)
                    raise Unavailable(result.get("reason", "workspace_cleanup"),
                                      result.get("error", "workspace cleanup must finish before admission"))
            why = self._removed_why(key)
            if why is not None:
                if not start_again:
                    raise Removed(why, ttl_hours)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._note_path(key))
            # no turn of the lifetime loop has stopped it yet: stopped here, so this request gets a fresh serve. A stop
            # that fails raises to this request, and neither admission nor the loop tries it again before its retry
            # time (_stop_for_renewal), so the requests meanwhile go to the serve that did not stop. A request that
            # moves the clock moves it first, so one whose stop fails still counts, as before main's own stop below.
            renewing = _renewal_due(entry, time.time()) and entry.renewal_retry_at <= time.monotonic()
            if poll in CLOCKLESS:
                if renewing:
                    self._stop_for_renewal(entry)
                # a page's say or settings keep-alive moves no clock and reaches only a running serve (CLOCKLESS)
                if entry.control is None or entry.proc is None or not entry.proc.is_alive():
                    raise Resting(poll)
                if connection is not None:
                    entry.connections.add(connection)
                    entry.polls.add(connection)
                return entry
            created = not os.path.isdir(entry.home)
            if created:
                os.mkdir(entry.home, mode=0o700)
                if prepared:
                    # a home this call makes before its person comes (prepare); under entry.mu, so a real
                    # admission is either before it (and the home is not new) or after it (and clears it)
                    os.makedirs(os.path.dirname(self._prepared_path(key)), mode=0o700, exist_ok=True)
                    with open(self._prepared_path(key), "w"):
                        pass
            entry.prepared_stamp = max(now, entry.last or 0) if (prepared and created) else None
            stamp = max(now, entry.last or 0)
            opened = kernel or entry.kernel
            entry.seen = likely.record(entry.seen, tags, stamp)
            entry.plan = None
            if _keep_clock(entry, stamp, opened) and created:
                # A home with no readable clock restarts its clock at the next load, so its first one is flushed.
                from .. import items
                items.sync_files([os.path.join(entry.home, ACTIVITY_FILE)], [entry.home, self.people_dir])
            entry.last, entry.kernel = stamp, opened
            if not poll:
                entry.acted = stamp
                if connection is not None or soon:          # a request of theirs, not the front's own start
                    entry.requested = stamp
                    self.usage.seen(key)
            if connection is not None or soon:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._prepared_path(key))      # they came: an ordinary home now
            if renewing:
                self._stop_for_renewal(entry)
            stopped = entry.control is None or entry.proc is None or not entry.proc.is_alive()
            if stopped and not begin:
                return entry
            if soon and (stopped or entry.settings_generation != self._settings_generation):
                if not entry.starting:
                    try:
                        self._pool.submit(self._start_soon, entry)
                    except RuntimeError as exc:         # close() shut the pool after the check above
                        raise Unavailable("personal_front_stopping", "the personal front is stopping") from exc
                    entry.starting = True
                return entry
            if poll is not None and stopped:
                raise Resting(poll)             # under entry.mu, so no stop for room slips between
            if stopped and not renewing:        # the renewal's stop above has stopped it already
                # a serve whose upkeep ask is still open may be in its pass, which its own stop waits for
                self._stop_backend(entry, wait_s=self._upkeep_stop_wait_s(entry))
            if entry.capped and connection is not None:
                # once, to the person's next request: which cap stopped their serve
                (code, text), entry.capped = entry.capped, None
                raise Capped(code, text)
            if stopped:
                self._spawn(entry, asked=not prepared)
                entry.capped = None         # a page shell's restart: the serve is healthy again
            if entry.settings_generation != self._settings_generation:
                with self._mu:
                    settings, generation = self._settings, self._settings_generation
                if self._ask(entry, ("settings", settings), 10) != {"ok": True}:
                    raise Unavailable("personal_settings_unavailable", "server settings did not reach this backend")
                entry.settings_generation = generation
            if connection is not None:
                entry.connections.add(connection)
                if poll:
                    entry.polls.add(connection)
            return entry

    def refuses_before_continue(self, handler):
        """Refuse a request that waits for 100 Continue (Expect: 100-continue, which curl sends for a body over
        1 MiB) when its person's request rate would refuse it now -> True when refused. Answering 100 Continue first
        invited a body the front then refused, and the client, still sending it, saw a broken pipe instead of the 429.
        The rate is only peeked at here, and _proxy takes the token as for any request, so a request is counted once,
        and only when the front goes on with it; the refusal is the plain 429, with none of the body read. A request the
        root answers for anyone, a page script with Expect among them, is never refused here (_personal_route).
        Because it only peeks, two of one person's requests that wait for 100 Continue at once may both pass it with
        tokens for one, and the second then gets its 429 from _proxy after its 100 Continue, as before this check;
        taking the token here instead would count a request the front may not go on with."""
        if self.rate is None or self._personal_route(handler) is None:
            return False
        try:
            key = self.target(handler._request_actor(), handler.client_address[0] in ("127.0.0.1", "::1"))
        except Unavailable:
            return False                            # _proxy gives it its own refusal
        if key is None:
            return False
        try:
            # a stale page's request or a malformed one, which _proxy charges one token before its own refusal
            cost = 1 if _stale_page(handler, key) else _rate_cost(handler, self._declared_length(handler))
        except Unavailable:
            cost = 1
        too_fast = self.rate.peek(key, cost)
        if too_fast is None:
            return False
        self._note_refused(key, person_rate.CODE)
        send_too_fast_unread(handler, too_fast)
        return True

    def proxy(self, handler):
        """Route an authenticated person's workspace request (:meth:`_proxy`). A request that sets the person's
        serve to work is counted in this front's in_flight until its answer has gone (:meth:`_drained`), so a
        release's drain waits for it. A request the person's hourly budget counted that never reached their serve
        (refused by admission, its client gone) gives its count back, as one does whose serve could not fork its
        worker: here, or in :meth:`_proxy` before its answer goes for an admission refusal (_give_back_unreached)
        and for WARM_UNAVAILABLE. One answered with its body left unread on the
        connection lingers before its close (_linger), within the bounds of HeldBodies.start_linger."""
        held, counted = [], []
        handler.body_unread = 0                         # the bytes of its body still on the connection (_proxy)
        handler.body_person = None                      # whose request it is, once _proxy knows
        handler.held_for = handler.held_to_answer = None    # whose held requests count it (_hold)
        answered = False
        try:
            answered = self._proxy(handler, held, counted)
            return answered
        finally:
            self._unhold(handler)
            for person in held:
                self.srv._dispatching.leave(person)
            self._give_back_unreached(counted)
            self.bodies.give_back(handler.connection)   # on every path, its forward's included
            if answered and handler.body_unread > 0 and self.bodies.start_linger(handler.body_person):
                try:
                    _linger(handler)
                finally:
                    self.bodies.end_linger(handler.body_person)

    def _give_back_unreached(self, counted):
        """Give back what the person's hourly budget counted for each request in ``counted`` that never reached their
        serve, and drop it from ``counted``, so that nothing is given back twice. An admission refusal calls this
        before its answer goes, so a person who sends the request again at once is not refused for the hour."""
        for ticket in counted:
            if not ticket.reached:
                self.budget.give_back(ticket)
        counted[:] = [ticket for ticket in counted if ticket.reached]

    def _count_use(self, key, used, pending):
        """Count a request of ``key``'s that their serve answered in the owner's access log (person_usage.py): its
        builds and GPU runs, the time its GPU runs took from when it reached its serve until its reply's end, now,
        and for a run its serve answered ``pending``, the time from now until it ends (_time_runs)."""
        runs = used["gpu_runs"]
        self.usage.used(key, used["builds"], runs, time.monotonic() - used["since"] if runs else 0.0,
                        arms=used["arms"], collects=used["collects"])
        if runs and pending:
            self.usage.wait(key)

    def _time_runs(self):
        """End the access log's time of the pending GPU runs each person's serve no longer has going
        (UsageLog.ended, run_pending.Registry.going). One job per person on the front's pool, as _end_lingering
        asks, and a serve whose lock a request or another job holds is asked next time; a stopped serve has none."""
        for person in self.usage.waiting():
            job = ("going", person)
            if job in self._jobs:
                continue
            with self._mu:
                entry = self._backends.get(person)

            def check(person=person, entry=entry):
                if entry is None or entry.control is None or entry.proc is None or not entry.proc.is_alive():
                    self.usage.ended(person, 0)
                    return
                if not entry.mu.acquire(blocking=False):
                    return
                try:
                    going = self._ask(entry, "going", 10)
                    self.usage.ended(person, going if _is_int(going) else 0)
                finally:
                    entry.mu.release()
            self._jobs[job] = self._pool.submit(check)

    def _take_activity(self):
        """Write the owner's activity log's finished operations, then ask each person's serve the log is waiting on
        (activity_log.ActivityLog.asking: once after a reply, every RUNNING_ASK_S while one runs) for its facts.
        One job per person on the front's pool, as _time_runs asks, and none of them counts against the lifetime jobs'
        room (_lifetime_jobs); a serve whose lock is busy is asked next time, and a stopped one has nothing more to
        say, so its operations go now with what the front saw. A serve too busy to answer loses nothing by it
        (_ask_sparing): the owner's log is worth no one's work."""
        self.activity.tick()
        for person in self.activity.asking():
            job = ("activity", person)
            if job in self._jobs:
                continue
            with self._mu:
                entry = self._backends.get(person)
            if entry is None or entry.control is None:
                self.activity.facts(person, [], self.activity.clock())
                continue

            def take(person=person, entry=entry):
                if self._stop.is_set() or not entry.mu.acquire(blocking=False):
                    return
                try:
                    asked = self.activity.clock()
                    self._ask_sparing(entry, "activity",
                                      lambda answer: self.activity.facts(person, answer, asked))
                finally:
                    entry.mu.release()
            self._jobs[job] = self._pool.submit(take)

    def _take_in(self, handler, key, length, head=b"", whole=None):
        """Receive ``key``'s request's body of ``length`` bytes, of which ``head`` came before, held in self.bodies
        until its serve has it or proxy() ends, and counted as being received until it is whole, within its deadline
        (_receive) -> the body. ``whole``: the length of the whole body when only its first ``length`` bytes come now
        (a large MCP call's head): they are held to the caps as that whole body, a large one in receipt, from their
        first byte until they have come, and then as themselves. Raises Unavailable: HELD_BUSY or
        LARGE_BUSY past a cap of HeldBodies, before any more of it is read; bad_request when it ends early or late."""
        self.bodies.take(handler.connection, key, length if whole is None else whole)
        body = _receive(handler, length, head)
        handler.body_unread -= length - len(head)
        self.bodies.received(handler.connection, length)
        return body

    def _call_at_hand(self, handler, key, length):
        """What has come of an MCP call that the front refused for its person's held requests (REQUESTS_BUSY), for
        their large receives (LARGE_BUSY), or, when it is large, for held bytes (HELD_BUSY), before it read any of it,
        read without waiting for more, so that the refusal
        answers with the call's id -> (those bytes, the id a parse of the whole call read,
        or None): the whole call when it is no
        larger than the front parses (PARSE_MAX_BYTES), else its first TOOL_HEAD_BYTES, which send_bodies_busy scans
        for an id. They are held to the caps of HeldBodies as any body is, and nothing is read when those have no
        room for them."""
        most = length if length <= PARSE_MAX_BYTES else person_budget.TOOL_HEAD_BYTES
        try:
            self.bodies.take(handler.connection, key, most, counted=False)    # its refusal is counted already
        except Unavailable:
            return b"", None
        came = _at_hand(handler, most)
        handler.body_unread -= len(came)
        if len(came) < length:
            return came, None
        try:
            return came, _call_id(json.loads(came))
        except ValueError:
            return came, None                   # the serve would have refused it; no id, as for any call unread

    def _take_rest(self, handler, key, length, head, counted):
        """Receive the body of a large request, of which ``head`` came before, once its checks have let it through
        (_take_in) -> the body. One that does not come whole in time, or whose client leaves or resets its connection
        partway, keeps its charge (``counted``), as its client chose to send it no faster: a client that trickles a
        body and leaves pays as one that sent it. Raises as _take_in does, or as the connection did."""
        try:
            return self._take_in(handler, key, length, head)
        except BaseException as exc:
            if not (isinstance(exc, Unavailable) and exc.code in BUSY_CODES):
                for ticket in counted:
                    ticket.reached = True       # kept, though it never reached its serve
            raise

    def _rewritten(self, handler, document):
        """``document`` as the body the front sends on in place of the one it parsed, counted in self.bodies at its
        new size -> the body. It is compact UTF-8, so non-ASCII text keeps the size it came at, where ASCII escapes
        could triple it, and a lone surrogate goes back to the \\u escape it came as. Raises Unavailable HELD_BUSY when
        a larger body would pass a cap, as any rewrite may be larger: written again, 1e15 is 1000000000000000.0."""
        body = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")
        self.bodies.resize(handler.connection, len(body))
        return body

    def _wait_turn(self, key, entry, action, until, handler=None):
        """Wait until ``until`` (monotonic) for the turn of ``key``'s queued ``action`` -> whether it was let through.
        One held after admit() let its request in and before it entered is ended first: hold() found it nowhere to end,
        so it ends here, holding nobody's back. With the request's ``handler``, one whose
        connection was closed or reset leaves the queue (admission.CLIENT_GONE, _client_gone), and holds its body and
        its charge no longer."""
        with entry.mu:
            if entry.held:
                self.admission.end_waits(key, admission.Refused("workspace_held", HELD_SENTENCE))
        return self.admission.wait(action, until, gone=None if handler is None else lambda: _client_gone(handler))

    def _admit_as_build(self, handler, key, entry, kernel, label, agent, boot_key, watch):
        """Let ``key``'s request through once more, now as a build of ``kernel``: its serve ran nothing of it and
        answered that it compiles that kernel's proof, which only a build may (UNADMITTED_BUILD_HEADER). -> the
        action let through, or None when the cgroups are off; raises admission.Refused.

        It enters as a new build of the kernel would now: it reserves the kernel's learned size or an unseen build's,
        takes a slow turn when the kernel is slow, follows the heavy-build rule and waits up to the admission's wait,
        and is refused as that build would be (heavy_build_waiting, box_full, own_work_full). The person's own request
        that holds the room of that kernel's parked build, while that room still holds, keeps it until this is let
        through, and this then takes its place and its turn in their growth: the build whose reply named it
        (PARKED_BUILD_HEADER), or a request let through once more as that kernel's build before this one, whatever its
        reply said (admission.Action.parks). Meanwhile this waits only for the room it needs beyond that build's, waits
        for their cap only when it needs any, takes that build's slow turn when it held one, and goes first in the
        round of its entry, as that room is its own (Admission.enter's ``again``). So the proof never waits behind its
        own build's room, unless the request that holds that room is still in flight, as another collect of the same
        proof, or the front takes another request to hold the kernel's room. That happens in one race: the
        collect of an older build's proof of the kernel was let through after this proof's build was, so this takes
        over that collect's room rather than its own build's, and for a heavy kernel is refused (Admission._build_of).
        Nothing is charged to their hour again. While it waits it is no open request
        of its person's, as an action waiting in _proxy is, and it stays where answer_cut finds it, so a release's
        restart meanwhile answers it (_proxy). A hold of their workspace meanwhile refuses it, and so does a reset or
        a restart of their serve since ``boot_key``, the key of the serve that its first send reached. ``watch``: its
        client still waits for it (it is no press answered pending), so a client that leaves ends its wait."""
        from .compile_cost import last_s
        with entry.mu:
            entry.connections.discard(handler.connection)
            entry.waiting += 1
        try:
            # entered as a recompile, so it reserves and waits as that kernel's build does; it learns nothing, as no
            # compile mark is read for it (_proxy's compiled_before)
            action = self.admission.enter(key, kernel, entry.cgroup, op="recompile",
                                          compile_s=last_s(entry.workdir, kernel), label=label, slot=True,
                                          agent=agent, again=True)
            if action is not None and not action.granted and not self._wait_turn(
                    key, entry, action, action.enqueued + self.admission.wait_s, handler if watch else None):
                self.admission.give_up(action)
        finally:
            with entry.mu:
                entry.waiting -= 1
        with entry.mu:
            if entry.held:
                refusal = admission.Refused("workspace_held", HELD_SENTENCE)
            elif entry.boot_key != boot_key or entry.deleted:
                refusal = admission.Refused("personal_workspace_reset", RESET_SENTENCE)
            else:
                refusal = None
                entry.connections.add(handler.connection)
        if refusal is not None:
            self.admission.release(action)
            raise refusal
        return action

    def _hold(self, handler, key, agent, bodyless):
        """Count ``handler``'s request as one of those of ``key``'s that the front holds, their agent's when ``agent``,
        and one without a body when ``bodyless``: from now until its forward (_forwarded) and from now until its
        answer (_unhold), or raise Unavailable REQUESTS_BUSY when as many of those are held now as are held at once:
        at the front's first look at it, before it receives any of its body or waits for anything, its person's lock
        among them."""
        handler.held_for = handler.held_to_answer = self.bodies.hold_request(key, agent, bodyless)

    def _forwarded(self, handler):
        """``handler``'s request goes on to its serve: it is no longer held before its forward, and is still held
        until its answer (HELD_TO_ANSWER_PER_PERSON)."""
        held = getattr(handler, "held_for", None)     # None for a handler that proxy() did not see (a test's)
        if held is not None:
            self.bodies.release_request(held)
            handler.held_for = None

    def _unhold(self, handler):
        """``handler``'s request is held no longer, by either count: its answer has gone, it ended without one, or it
        was answered pending and waits on (HELD_TO_ANSWER_PER_PERSON's comment)."""
        self._forwarded(handler)
        held = getattr(handler, "held_to_answer", None)
        if held is not None:
            self.bodies.release_to_answer(held)
            handler.held_to_answer = None

    def _drained(self, handler, held, actor, path, op, arguments, body, unread, no_tool=False) -> bool:
        """A release's drain of this front (serve/drain.py), which no person's own serve sees, because the drain
        file stands in the front's workdir and a restart of the front ends every person's serve: a POST that sets
        their serve to work (what drain.passes does not pass, and the page's own POST routes, as the serve's door
        counts them) is counted in the front's ``_dispatching`` from here until :meth:`proxy` ends, and one the drain
        refuses now never reaches their serve. -> True when it is refused. A GET or HEAD, a page file or a read, is
        neither counted nor refused, as the serve's own door judges only a POST. ``body`` is one the front has not
        tried to parse yet, else None. A body too large to parse (``unread``, PARSE_MAX_BYTES) is judged as work
        unless its route passes whatever its body says. A large MCP call is judged as a call of the tool ``op`` that
        its first 8 KiB name, the only one its serve then runs, as main judged it, or else as any tool
        call, and one whose first 8 KiB name no tool call (``no_tool``, NO_TOOL) not at all, as main did not."""
        counter = self.srv.__dict__.get("_dispatching")
        name = "tools/call" if unread and handler.command == "POST" and path == "/mcp" and op is None and not no_tool \
            else _drain_name(handler.command, path, op)
        if counter is None or name is None:
            return False
        from . import drain
        if unread:
            arguments = drain.UNREAD
        elif arguments is None and body:
            # judged on the body whatever its Content-Type says, since the person's serve may read it anyway
            try:
                arguments = json.loads(body)
            except ValueError:
                pass
        if not isinstance(arguments, dict) and arguments is not drain.UNREAD:
            arguments = {}
        person = drain.is_person(actor)
        if name.startswith("/") or not drain.passes(name, arguments):
            counter.enter(person)            # before the judgement, so a drain that begins now waits for it
            held.append(person)
        return drain.refuses_now(self.srv.workdir, name, arguments, person)

    def work_after_replies(self):
        """-> (runs, builds, serves): the actions whose reply has gone while the person's serve still works on them
        (admission.lingering), a run its serve answered pending (an agent's only for drain.AGENT_GRACE_S, as on a
        serve of its own) and a build whose phase B it has not collected, and what the running serves hold of their
        own, as they last told a drain (_ask_held; one not yet asked counts 1), and 1 for a serve whose channel
        closed while its upkeep ask was open and its pass may still run (_upkeep_runs_on). A restart of this front
        ends them, so a release's drain counts them (status.py _in_flight)."""
        lingering = self.admission.lingering()
        cut = drain.agents_cut(self.srv.workdir)
        runs = sum(1 for action in lingering if action.pending and not (cut and action.agent))
        with self._mu:
            entries = list(self._backends.values())
        serves = sum((1 if e.drain_held is None else e.drain_held) if e.control is not None
                     else int(self._upkeep_runs_on(e)) for e in entries) if drain.draining(self.srv.workdir) else 0
        return runs, sum(1 for action in lingering if action.teaches and not action.pending), serves

    def acted_lately(self, within_s=ACTED_LATELY_S):
        """How many people made a request, or had an agent of theirs make one, that began or ended in the last
        ``within_s`` seconds, a page's own polls and the front's own preparation of a workspace aside
        (Backend.requested and busy; a request still running counts in the status's in_flight). A count only: the
        release window's word on how many people a restart now would interrupt (status.py, kernelgod quiet)."""
        since = time.time() - within_s
        with self._mu:
            entries = list(self._backends.values())
        return sum(1 for e in entries if max(e.requested, e.busy) >= since)

    def answer_cut(self):
        """At the restart that ends a release's drain (server.py's close, before it shuts the clients'
        connections): answer each request whose person's serve has it whole and has not begun its answer, which the
        restart now cuts, with 503 killed_by_restart, so its person learns what happened and how to run it again
       : an MCP tools/call whose id the front read as the tool error under that id (send_refusal), so its
        agent reads it as the tool's answer rather than as a broken connection. Its own thread then writes
        nothing (_take_answer). The serve may still finish it before it is stopped, so the words say it may not have
        finished. What the person's hourly budget counted for it is given back, before the front's
        close saves the budget: the release cut it, and the person, told to send it again, must not pay for it twice
       ."""
        with self._awaiting_mu:
            cut, self._awaiting = list(self._awaiting.values()), {}
            for handler, _counted, _rpc_id in cut:
                self._cut_answered[handler.connection] = threading.Event()
        for handler, counted, rpc_id in cut:
            try:
                with contextlib.suppress(Exception):    # a client gone already is no reason to stop the close
                    handler.close_connection = True
                    send_refusal(handler, 503, {"ok": False, "stage": "restart", "code": "killed_by_restart",
                                                "error": CUT_BY_RESTART}, rpc_id, send_body=handler.command != "HEAD")
            finally:
                self._cut_answered[handler.connection].set()
                for ticket in counted:
                    self.budget.give_back(ticket)   # reached, so the request's own proxy() gives nothing back

    def _gpu_run(self, handler, path, op, arguments, body, unread=False) -> bool:
        """Whether a request starts GPU work that a release's notice holds back (release_notice.refusal_for), judged
        here as the drain is, so its release_soon comes before the person's hourly budget counts the request or
        their serve starts, and a refusal costs them nothing. Their serve judges it again from the
        front's header. A body too large to parse (``unread``, PARSE_MAX_BYTES) is judged by ``arguments``,
        those it is charged by (person_budget.unread_arguments), with its op's run key as its first bytes settle it,
        and as the costliest its route allows for every other key (_ANY_GPU_BODY): GPU work unless no body could make
        it so or its op reads whatever its body says, and an MCP call whose first bytes name no tool as any tool's, so
        it meets the notice before the hour counts it."""
        if unread and handler.command == "POST" and path == "/mcp" and op is None:
            return True
        name = _drain_name(handler.command, path, op)
        if name is None or name.startswith("/"):
            return False
        if unread:
            # an op that reads whatever its body says (kernel_marks._READ_OPS: compileiq_list and the like) runs
            # nothing, as main judges its parsed body
            from . import gpu_ops, kernel_marks
            settled = person_budget.run_key(op)
            judged = {**{key: value for key, value in _ANY_GPU_BODY.items() if key != settled}, **(arguments or {})}
            return gpu_ops.gpu_use(name, judged) is not None and name not in kernel_marks._READ_OPS \
                and not drain.passes(name, drain.UNREAD)
        if arguments is None and body:
            with contextlib.suppress(ValueError):
                arguments = json.loads(body)
        arguments = arguments if isinstance(arguments, dict) else {}
        from . import gpu_ops
        return gpu_ops.gpu_use(name, arguments) is not None and not drain.passes(name, arguments)

    def _keep_if_drained(self, press):
        """Keep in the presses file a press whose kept answer is a release's drain refusal, or its refusal of a GPU
        run that could not finish before the release's restart, the front's own or its serve's (which saw the
        front's note), so its page reads the refusal even after the restart."""
        if press.serve_id is None and press.reply is not None \
                and press.reply.code() in ("serve_draining", "release_soon"):
            press.drained = True
            self._presses.named(press)

    def _take_answer(self, handler) -> bool:
        """The request's own thread takes its answer -> False when answer_cut has answered it, once that answer is
        written, since the thread's return closes the connection."""
        with self._awaiting_mu:
            self._awaiting.pop(handler.connection, None)
        return not self._answered_by_cut(handler)

    def _answered_by_cut(self, handler) -> bool:
        """Whether answer_cut has answered the request, once that answer is written. Unlike _take_answer it leaves the
        request where answer_cut finds it: one whose serve answered that it must first be let through as a build stays
        there while it waits for that (_admit_as_build), as the front still owes it an answer."""
        with self._awaiting_mu:
            written = self._cut_answered.get(handler.connection)
        if written is None:
            return False
        written.wait(CUT_WRITE_S)
        return True

    def _ask_held(self):
        """While a release drains this front: ask each running person's serve, one after another, what its
        restart would cut there (its "held" answer, its status's in_flight less its phased builds' proofs, which
        a release does not wait for), for work_after_replies. Run by the pool, once a second at most, and only while
        a release drains (_tell_level), so the front's loop waits on no serve and nothing runs between releases. It
        ends when the drain or the front does, and its wait for an answer ends with the front. Each
        serve is asked under its entry.mu, taken without waiting, as a stop or a start holds it: one busy so is asked
        the next time, and none is replaced while it is asked. A serve that does not answer in HELD_ANSWER_S has its
        control pipe closed, as every ask does (_ask), and so stops, which the restart would do anyway."""
        with self._mu:
            entries = [e for e in self._backends.values() if e.control is not None]
        for entry in entries:
            if self._stop.is_set() or not drain.draining(self.srv.workdir):
                return
            if not entry.mu.acquire(blocking=False):
                continue
            try:
                answer = self._ask(entry, "held", HELD_ANSWER_S, abort=self._stop) \
                    if entry.control is not None else None
                by = answer.get("in_flight_by") if isinstance(answer, dict) else None
                counts = [by.get(k) for k in ("requests", "pending_replies")] if isinstance(by, dict) else []
                # a person's process sends this, so only two small whole numbers are read from it; set under
                # entry.mu, so a serve started since is never given its predecessor's count
                entry.drain_held = sum(min(n, 1 << 20) for n in counts) \
                    if counts and all(type(n) is int and n >= 0 for n in counts) else None
            finally:
                entry.mu.release()

    def _proxy(self, handler, held, counted):
        """Route an authenticated person's workspace request without retaining its body.

        The page's public files (its scripts, styles and vendor files) are the same for every
        person, so the root answers them itself for anyone, an active, new or removed person
        alike, as a shared serve does (_page_file says which). An HTML page among them, the shell
        or a nested one, is admitted first, which resets activity and starts the person's serve
        (admit's ``soon``), or shows a removed person the removed page. Any other request goes to
        the person's serve, or gets admission's refusal. A person's request past their request
        rate (person_rate.py) or hourly budget (person_budget.py) is refused before either."""
        shell = self._personal_route(handler)
        if shell is None:
            return False
        plan = PersonalFront._proxy_prepare(self, handler, held, counted, shell)
        if isinstance(plan, bool):
            return plan
        # the owner's activity log follows a GPU operation, a compile or any other action from here, its wait at the
        # front's admission included (activity_log.py). A build a budget ticket stripped of its early run sends nothing
        # to a GPU, so it is a compile, and a read that only waits for room is no action.
        on_gpu = person_usage.charged(plan.charge)[1] and not any(ticket.strip for ticket in counted)
        followed = plan.activity_kind if on_gpu else "compile" if plan.building else \
            "work" if plan.acting and not plan.reading else None
        if followed is not None:
            arrived = getattr(handler, "_t_first_byte", None)
            plan.activity_id = self.activity.begin(plan.key, followed,
                                                   arrived if isinstance(arrived, float) else time.monotonic())
        try:
            run = PersonalFront._proxy_admit_action(self, handler, plan, counted)
        except BaseException:
            if plan.activity_id is not None:
                self.activity.replied(plan.activity_id, None, pending=False, outcome="failed")
            raise
        if isinstance(run, bool):
            if plan.activity_id is not None:
                # answered at the front, its serve never asked: a refusal at its admission, a drain or a cut
                self.activity.replied(plan.activity_id, None, pending=False, outcome="refused")
            return run
        self._forwarded(handler)
        entry = plan.entry
        with entry.mu:
            # only to the serve it was admitted to (_ProxyPlan.served): after a stop, and a serve its person's next
            # request started, it has no serve, and is answered as one whose serve went away
            listener = entry.listener if (entry.listener, entry.boot_key) == plan.served else None
        port = listening_port(listener)
        run.connection = _hop(port)
        before = self.cgroups.counts(entry.cgroup)
        try:
            if not PersonalFront._proxy_forward_reply(self, handler, plan, run, listener, port, before, counted):
                return True
        except admission.Refused as refused:
            # It found no room in time as a build (_admit_as_build), or a drain, a stop, a hold or a reset ended its
            # wait, and its serve ran nothing of it, so its hour counts nothing for it, as for any admission refusal.
            run.out.close_connection = True
            run.used = None
            run.outcome = "refused"
            if self._take_answer(handler):
                for ticket in counted:
                    ticket.reached = False
                self._give_back_unreached(counted)
                if refused.code != admission.CLIENT_GONE:
                    send_refused(run.out, refused, plan.rpc_id)
        except (OSError, ValueError, http.client.HTTPException, Unavailable) as exc:
            run.out.close_connection = True
            capped = (exc.code, str(exc)) if isinstance(exc, Capped) \
                else None if run.sent else self.cgroups.hit(entry.cgroup, before)
            if not run.sent and not self._take_answer(handler):
                pass                                    # the release's restart answered it (answer_cut)
            elif capped:
                send_refusal(run.out, 503, {"ok": False, "stage": "request", "code": capped[0], "error": capped[1]},
                             plan.rpc_id, send_body=handler.command != "HEAD")
            elif not run.sent or run.out is not handler:
                send_refusal(run.out, 400 if isinstance(exc, (ValueError, Unavailable)) else 503,
                             {"ok": False, "code": getattr(exc, "code", "personal_backend_unavailable"),
                              "error": "the personal backend request could not complete"},
                             plan.rpc_id, send_body=handler.command != "HEAD")
        finally:
            PersonalFront._proxy_finish(self, handler, plan, run)
        return True

    def _proxy_read_and_parse(self, handler, key, path, op, length):
        """Read up to PARSE_MAX_BYTES/TOOL_HEAD_BYTES for request routing, MCP id extraction, and budgeting."""
        from ..items import views
        unread = length > PARSE_MAX_BYTES
        post = handler.command == "POST"
        scanned = unread and post and op == person_budget.SCANNED_OP
        heads = unread and post and (path == "/mcp" or op in admission.BUILD_OPS or op in person_budget.HEAD_KEY)
        first = length if scanned or not unread else person_budget.TOOL_HEAD_BYTES if heads else 0
        if unread:
            handler.close_connection = True
        body = self._take_in(handler, key, first, whole=length) if first else b""
        mcp = heads and path == "/mcp"
        # One walk for tool and id; falls back for post-params ids on large calls.
        charged_tool, rpc_id = person_budget.called_tool_and_id(body) if mcp else (None, None)
        no_tool = mcp and charged_tool is None and person_budget.called_method(body) not in (None, "tools/call")
        if charged_tool is not None:
            op = charged_tool
        read = person_budget.head_arguments(body, mcp) if heads and (charged_tool or not mcp) else None
        kernel = None if unread and post else handler._query_name()
        named = read[0].get("name") if read is not None else None
        if isinstance(named, str) and named:
            kernel = named.removesuffix(".json")
        else:
            named = None
        if path.startswith("/data/") and path.count("/") == 2 and path.endswith(".json") and not views.catalog_name(path):
            kernel = path[6:-5].removesuffix(".fast")
        arguments = None
        parses = bool(body and not unread and "application/json" in handler.headers.get("Content-Type", ""))
        if parses:
            try:
                document = json.loads(body)
                if path == "/mcp" and isinstance(document, dict):
                    params = document.get("params") or {}
                    called = _call_id(document)
                    rpc_id = person_budget.allowed_id(called)
                    op = params.get("name") if called is not None else None
                    document = params.get("arguments", {})
                arguments = document
                name = document.get("name") if isinstance(document, dict) else None
                if isinstance(name, str) and name:
                    kernel = name.removesuffix(".json")
            except (ValueError, AttributeError):
                pass
        return (body, op, rpc_id, kernel, named, read, arguments, charged_tool, no_tool,
                unread, post, scanned, first, parses)

    def _proxy_admit_backend(self, handler, key, shell, poll, for_agent, agent, kernel, waiting_read):
        """Pin and admit the person's backend entry for this request."""
        pinned = None if poll is not None else self.backend(key)
        load = None if pinned is None else self._await_load(pinned, shell, handler, agent=for_agent)
        if load is _ANSWERED:
            return None
        asked_at = time.monotonic()
        try:
            entry = self.admit(key, kernel, None if shell else handler.connection, soon=shell,
                               tags=likely.signed_tags(handler.headers), poll=poll)
            if poll is None:
                self.activity.seen(key, likely.network_of(handler.headers))
            if load is not None:
                with entry.mu:
                    self._page_loaded(entry, load)
        finally:
            if load is not None:
                with pinned.mu:
                    self._turn_ended(pinned, load)
            if pinned is not None:
                self.unpin(pinned)
        if agent:
            entry.agent_at = time.time()
        with entry.mu:
            if waiting_read:
                entry.reads_waiting.add(handler.connection)
            # the serve it is admitted to, while admission's connection is still that serve's: a stop since then shut
            # and forgot it (_stop_backend), and leaves no serve here, so it never reaches one started after (_proxy)
            served = (entry.listener, entry.boot_key) if handler.connection in entry.connections else (None, None)
        return entry, asked_at, served

    def _proxy_prepare(self, handler, held, counted, shell):
        """Validate rate, budget, drain/release gates, body hold, and admit the person's backend."""
        raw = handler.path
        body = b""
        rpc_id = None
        key = None
        length = 0
        path = raw
        try:
            if self._stop.is_set():
                raise Unavailable("personal_front_stopping", "the personal front is stopping")
            actor = handler._request_actor()
            key = self.target(actor, handler.client_address[0] in ("127.0.0.1", "::1"))
            if _stale_page(handler, key):
                if not self._too_fast_for_one(handler, key):
                    send_page_refused(handler)
                return True
            if key is None:
                return False
            agent = isinstance(actor, str) and actor.startswith("agent:")
            poll = None if agent else page_poll(handler.command, raw, handler.headers)
            try:
                length = self._declared_length(handler)
            except Unavailable:
                if self._too_fast_for_one(handler, key):
                    return True
                lengths = handler.headers.get_all("Content-Length") or []
                with contextlib.suppress(ValueError):
                    if len(lengths) == 1 and handler.headers.get("Transfer-Encoding") is None:
                        handler.body_unread, handler.body_person = max(int(lengths[0]), 0), key
                raise
            too_fast = None if self.rate is None else self.rate.take(key, _rate_cost(handler, length))
            if too_fast is not None:
                self._note_refused(key, person_rate.CODE)
                if shell and "text/html" in (handler.headers.get("Accept") or ""):
                    send_too_fast_page(handler, too_fast)
                else:
                    send_too_fast(handler, too_fast, length, key, self.refused_drains)
                return True
            handler.body_unread, handler.body_person = length, key
            path = handler._decoded_path(handler.path)
            op = path.removeprefix("/api/") if path.startswith("/api/") else None
            if self.links is not None and person_links.handles(handler.command, path):
                person_links.answer_person(self, handler, key, actor, path, length)
                return True
            from .principal import agent_tagged
            for_agent = agent or path == "/mcp" or agent_tagged(handler.headers)
            self._hold(handler, key, for_agent, bodyless=length == 0)
            (body, op, rpc_id, kernel, named, read, arguments, charged_tool, no_tool,
             unread, post, scanned, first, parses) = PersonalFront._proxy_read_and_parse(
                self, handler, key, path, op, length)
            if self._drained(handler, held, actor, path, op, arguments, None if unread or parses else body,
                             unread, no_tool):
                handler.close_connection = True
                handler._extra_headers = {"Retry-After": str(drain.RETRY_AFTER_S)}
                try:
                    send_refusal(handler, 503, drain.refusal(), rpc_id)
                finally:
                    handler._extra_headers = None
                return True
            judged = person_budget.unread_arguments(op, body if scanned else None, read)[0] if unread and post \
                else arguments
            gpu_run = not no_tool and self._gpu_run(handler, path, op, judged, None if unread or parses else body,
                                                    unread)
            soon = release_notice.refusal_for(self.srv, gpu_run)
            if soon is not None:
                send_release_soon(handler, soon, rpc_id)
                return True
            if unread and post and not no_tool:
                acting, building, forks, charge, stamp = _costliest(path, op, handler.headers,
                                                                    body if scanned else None, read)
            else:
                acting = post and admission.acts(op, arguments)
                building = acting and admission.builds(op, arguments)
                forks = post and admission.forks_worker(op, arguments)
                charge = person_budget.charge(op, arguments, handler.headers) if post else {}
                stamp = {}
            if (acting or gpu_run) and handler.headers.get(BUSY_HEADER) == "1":
                # a temporary account's build, action or GPU run while the box is busy, refused before it is counted
                # or starts anything (BUSY_HEADER)
                handler._noted = True
                self._note_refused(key, BOX_BUSY_CODE)
                send_box_busy(handler, rpc_id)
                return True
            from .gpu_ops import MCP_NAMED_OPS
            activity_kind = activity_log.kind_of(MCP_NAMED_OPS.get(op, op) if path == "/mcp" else op, arguments)
            run_key = person_budget.run_key(op)
            unsettled = unread and stamp.get(run_key) == person_budget.RUN_UNSETTLED
            ticket, over = self.budget.take(key, **charge, unsettled=unsettled)
            if over is not None:
                if over.kind == "gpu_run":
                    from .gpu_ops import MCP_NAMED_OPS
                    from .own_gpu import OPS
                    over.own_gpu = MCP_NAMED_OPS.get(op, op) in OPS and self._offers_own_gpu()
                handler._noted = True
                self._note_refused(key, person_budget.CODE)
                send_over_budget(handler, over, rpc_id)
                return True
            if ticket is not None:
                counted.append(ticket)
                if ticket.strip and unread:
                    stamp[run_key] = person_budget.RUN_DROPPED if charge["arms"] else False
                    unsettled = False
                elif ticket.strip:
                    document = json.loads(body)
                    (document["params"]["arguments"] if path == "/mcp" else document).pop("early_run")
                    body, document = self._rewritten(handler, document), None
            if unread and first < length:
                self.bodies.check(handler.connection, key, length)
            reading = not acting and forks and (pressed(self) or self.admission.close_to_mark())
            acting = acting or reading
            from ..items import family, views
            if views.catalog_name(path) or not family.kernel_ok(kernel):
                kernel = None
            build_kernel = admission.subject(kernel, arguments)
            if named is not None and kernel is not None:
                stamp["name"] = named
            document = arguments if isinstance(arguments, dict) else {}
            from .run_pending import WAIT_OPS, parse_wait
            from .own_gpu import JOB_HEADER
            from .gpu_ops import MCP_NAMED_OPS
            takes_pending = acting and path.startswith("/api/") and op in WAIT_OPS and "wait_s" in document \
                and parse_wait(document)[1] is None and handler.headers.get(JOB_HEADER) is None
            pends = (MCP_NAMED_OPS.get(op, op) if path == "/mcp" else op) in WAIT_OPS or (unread and path == "/mcp")
            press_id = document.get("id") if path.startswith("/api/") and op in ("run_result", "run_status") else None
            if handler.command == "POST" and isinstance(press_id, str) and press_id.startswith(queued_presses.PREFIX):
                press = self._presses.get(key, press_id)
                if press is None or press.serve_id is None:
                    self._answer_press(handler, op, press_id, press)
                    return True
                body = self._rewritten(handler, {**document, "id": press.serve_id})
            waiting_read = op in ("run_status", "run_result") and isinstance(arguments, dict) \
                and bool(arguments.get("wait_s"))
            document = arguments = None
            if handler.command == "POST" and path == START_PATH:
                self.admit(key, start_again=True, begin=False)
                handler.close_connection = True
                handler.send_response(303)
                handler.send_header("Location", "/")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return True
            admitted = PersonalFront._proxy_admit_backend(
                self, handler, key, shell, poll, for_agent, agent, kernel, waiting_read)
            if admitted is None:
                return True
            entry, asked_at, served = admitted
        except Resting as exc:
            handler._send_json(200, resting_answer(exc.path, release_notice.field(self.srv)))
            return True
        except admission.Refused as refused:
            self._give_back_unreached(counted)
            send_refused(handler, refused, rpc_id)
            return True
        except Removed as exc:
            send_removed(handler, exc, rpc_id)
            return True
        except Unavailable as exc:
            if exc.code == "principal_required" and shell:
                return False
            handler.close_connection = True
            if exc.code == "box_full":
                self._give_back_unreached(counted)
                send_refused(handler, exc, rpc_id)
                return True
            if exc.code in BUSY_CODES:
                if shell and "text/html" in (handler.headers.get("Accept") or ""):
                    send_waiting(handler, None)
                    return True
                if path == "/mcp" and not body and (exc.code != HELD_BUSY or length > PARSE_MAX_BYTES):
                    body, rpc_id = self._call_at_hand(handler, key, length)
                send_bodies_busy(handler, exc, body, rpc_id)
                return True
            forbidden = exc.code in ("principal_required", "workspace_held")
            send_refusal(handler, 403 if forbidden else 400 if exc.code == "bad_request" else 503,
                         {"ok": False, "stage": "request", "code": exc.code, "error": str(exc)}, rpc_id,
                         send_body=handler.command != "HEAD")
            return True
        if shell:
            handler.admitted_person = key
            return False
        return _ProxyPlan(
            entry=entry, key=key, actor=actor, path=path, op=op, rpc_id=rpc_id, for_agent=for_agent,
            body=body, length=length, first=first, unread=unread, kernel=kernel, build_kernel=build_kernel,
            building=building, acting=acting, forks=forks, reading=reading, pends=pends,
            takes_pending=takes_pending, gpu_run=gpu_run, charge=charge, stamp=stamp, unsettled=unsettled,
            poll=poll, asked_at=asked_at, charged_tool=charged_tool, no_tool=no_tool, activity_kind=activity_kind,
            served=served)

    def _proxy_admit_action(self, handler, plan, counted):
        """Finish receiving deferred body bytes and wait for capacity admission when acting."""
        handler.close_connection = True
        entry = plan.entry
        run = _ProxyRun(body=plan.body, out=handler, late=plan.unread and plan.first < plan.length)
        plan.body = None        # run holds it now, until HeldBodies gives it back after the hand-over
        acting, reading = plan.acting, plan.reading
        refusal = failed = None
        if run.late and not acting:
            try:
                run.body = self._take_rest(handler, plan.key, plan.length, run.body, counted)
            except BaseException as exc:
                with entry.mu:
                    entry.forget(handler.connection)       # a page's poll among them, which _proxy_finish never sees
                if not isinstance(exc, Unavailable):
                    raise
                failed = _bare(exc)
            else:
                run.late = False
                acting = reading = plan.forks and (pressed(self) or self.admission.close_to_mark())
        if acting:
            subject = plan.build_kernel if plan.building else plan.kernel
            boot_key = plan.served[1]                   # the serve it was admitted to, so a restart since is a reset
            from .compile_cost import last_s
            compile_s = last_s(entry.workdir, subject) if plan.building and subject \
                else math.inf if plan.building and plan.unread and plan.op not in admission.STALE_ONLY_OPS else None
            enter = functools.partial(self.admission.enter, plan.key, subject, entry.cgroup,
                                      warm=entry.started_at < plan.asked_at,
                                      op=plan.op if plan.building else None,
                                      compile_s=compile_s,
                                      reserve=admission.READ if reading else None, label=plan.op, brief=reading,
                                      slot=True, agent=plan.for_agent, unread=plan.unread and plan.building)
            with entry.mu:
                entry.connections.discard(handler.connection)
                entry.waiting += 1
            try:
                if run.late:
                    probe = enter(probe=True)
                    try:
                        if probe is not None and not probe.granted and not self._wait_turn(
                                plan.key, entry, probe, probe.enqueued + self.admission.wait_s, handler):
                            self.admission.give_up(probe)
                        run.body = self._take_rest(handler, plan.key, plan.length, run.body, counted)
                    except BaseException:
                        if probe is not None:
                            self.admission.drop(probe)
                        raise
                run.action = enter(probe_of=probe) if run.late else enter()
                if run.action is not None and not run.action.granted:
                    if plan.takes_pending and not self._wait_turn(
                            plan.key, entry, run.action, run.action.enqueued + admission.ACK_S, handler):
                        run.press = self._presses.add(plan.key, run.action)
                        if run.press is not None:
                            try:
                                run.body = self._rewritten(handler, {**json.loads(run.body), "wait_s": 0})
                            except BaseException:
                                self._presses.drop(run.press)
                                raise
                        if run.press is not None and not self._send_pending(handler, run.press):
                            self._presses.drop(run.press)
                            run.press = None
                        elif run.press is not None:
                            run.out = run.press.reply = queued_presses.Reply(handler)
                            self._unhold(handler)
                    if not self._wait_turn(plan.key, entry, run.action, run.action.enqueued + self.admission.wait_s,
                                           handler if run.press is None else None):
                        self.admission.give_up(run.action)
            except admission.Refused as refused_exc:
                refusal = _bare(refused_exc)
            except Unavailable as exc:
                if run.action is not None:
                    self.admission.drop(run.action)
                failed = _bare(exc)
            except BaseException:
                if run.action is not None:
                    self.admission.drop(run.action)
                if run.press is not None:
                    run.press.done_at = time.monotonic()
                raise
            else:
                with entry.mu:
                    if entry.held:
                        refusal = admission.Refused("workspace_held", HELD_SENTENCE)
                    elif entry.boot_key != boot_key or entry.deleted:
                        refusal = admission.Refused("personal_workspace_reset", RESET_SENTENCE)
                    else:
                        entry.connections.add(handler.connection)
                if refusal is not None:
                    self.admission.release(run.action)
                elif plan.building and plan.op in admission.TEACHING_OPS:
                    run.compiled_before = _compile_mark(entry, subject)
            finally:
                with entry.mu:
                    entry.waiting -= 1
        if failed is not None:
            if failed.code in BUSY_CODES:
                send_bodies_busy(handler, failed, run.body, plan.rpc_id)
            else:
                send_refusal(handler, 400, {"ok": False, "stage": "request", "code": failed.code,
                                            "error": str(failed)}, plan.rpc_id)
            return True
        if refusal is not None and refusal.code == admission.CLIENT_GONE:
            return True
        if refusal is not None:
            self._give_back_unreached(counted)
            try:
                send_refused(run.out, refusal, plan.rpc_id)
            finally:
                if run.press is not None:
                    run.press.done_at = time.monotonic()
                    self._keep_if_drained(run.press)
            return True
        return run

    def _proxy_hand_over(self, connection, handler, plan, run, port, body, counted, admitted=None):
        """Send one upstream request over ``connection`` with stripped front-only headers."""
        entry = plan.entry
        connection.putrequest(handler.command, handler.path, skip_host=True, skip_accept_encoding=True)
        for name, value in handler.headers.items():
            lower = name.strip().lower()
            if lower not in _HOP_HEADERS and lower not in _FRONT_HEADERS and lower != "content-length" \
                    and not (run.press is not None and lower == "accept-encoding"):
                connection.putheader(name, value)
        if body or handler.headers.get("Content-Length") is not None:
            connection.putheader("Content-Length", str(len(body)))
        connection.putheader("Host", f"127.0.0.1:{port}")
        connection.putheader("Connection", "close")
        connection.putheader(BOOT_HEADER, entry.boot_key)
        connection.putheader(PERSON_ACTOR_HEADER, json.dumps(plan.actor))
        connection.putheader(POLICY_HEADER, json.dumps(self.srv.personal_settings(), separators=(",", ":")))
        connection.putheader(ACTIVITY_HEADER, json.dumps({"last_activity": entry.last,
                                                          "kernel": entry.kernel}))
        connection.putheader(FRONT_HEADER, self._front_word(plan.key))
        if plan.charged_tool is not None or plan.no_tool:
            connection.putheader(CHARGED_TOOL_HEADER, NO_TOOL if plan.no_tool else plan.charged_tool)
        if plan.stamp:
            connection.putheader(CHARGED_ARGUMENTS_HEADER, json.dumps(plan.stamp, separators=(",", ":")))
        if admitted is not None:
            connection.putheader(ADMITTED_BUILD_HEADER, admitted)
        if run.activity_id is not None:
            connection.putheader(activity_log.ID_HEADER, run.activity_id)
        connection.endheaders()
        if body:
            connection.send(body)
        if run.press is None:
            with self._awaiting_mu:
                self._awaiting[handler.connection] = (handler, counted, plan.rpc_id)

    def _proxy_forward_reply(self, handler, plan, run, listener, port, before, counted) -> bool:
        """Forward the admitted request to the backend, handle build resend, and stream the reply."""
        entry = plan.entry
        post = handler.command == "POST"
        if port is not None:
            run.connection.connect()
        if port is None or listening_port(listener) != port:
            raise ConnectionRefusedError("the person's serve no longer listens on its front's socket")
        from .mcp_binding import _NAMED_FNS
        to_mcp = post and plan.path == "/mcp"
        refundable = bool(counted) and plan.gpu_run and (not to_mcp or plan.op == "run" or plan.op not in _NAMED_FNS) \
            and release_notice.file_at(self.srv.workdir) is not None
        used = dict(zip(("builds", "gpu_runs"), person_usage.charged(plan.charge)), since=time.monotonic(),
                    arms=bool(plan.charge.get("arms")), collects=bool(plan.charge.get("collects")))
        if any(ticket.strip for ticket in counted):
            used["gpu_runs"] = 0
        run.used = used if used["builds"] or used["gpu_runs"] else None
        if run.activity_id is None and plan.activity_id is not None:
            # the owner's activity log's operation, begun at the front's admission (_proxy), goes through now
            run.activity_id, plan.activity_id = plan.activity_id, None
            self.activity.through(run.activity_id, used["since"])
        for ticket in counted:
            ticket.reached = True
            if not plan.unsettled:
                self.budget.publish(ticket)
        sent_to = entry.boot_key
        PersonalFront._proxy_hand_over(self, run.connection, handler, plan, run, port, run.body, counted)
        kept = run.body if _resends(plan.path, plan.op, post, plan.unread) else None
        run.body = None
        if kept is None:
            self.bodies.give_back(handler.connection)
        response = run.response = run.connection.getresponse()
        self.admission.answered(run.action)
        asked = _named_build(response, UNADMITTED_BUILD_HEADER) if kept is not None else None
        if asked is not None:
            status = response.status
            response.close()
            run.connection.close()
            response = run.response = None
            if self._answered_by_cut(handler):
                return False
            self.admission.release(run.action, status)
            run.action = None       # released: a refused build must not release it again
            self.activity.through(run.activity_id, None)        # it waits for room once more
            run.action = self._admit_as_build(handler, plan.key, entry, asked, plan.op, plan.for_agent, sent_to,
                                              watch=run.press is None)
            if self._answered_by_cut(handler):
                return False
            self.activity.through(run.activity_id, time.monotonic())
            run.connection = _hop(port)
            try:
                run.connection.connect()
                if listening_port(listener) != port:
                    raise ConnectionRefusedError("the person's serve no longer listens on its front's socket")
            except OSError:
                run.used = None
                if self._take_answer(handler):
                    for ticket in counted:
                        ticket.reached = False
                    self._give_back_unreached(counted)
                raise
            PersonalFront._proxy_hand_over(
                self, run.connection, handler, plan, run, port, kept, counted, admitted=asked)
            response = run.response = run.connection.getresponse()
            self.admission.answered(run.action)
        if kept is not None:
            kept = None
            self.bodies.give_back(handler.connection)
        run.parks = _named_build(response, PARKED_BUILD_HEADER)
        if plan.unsettled:
            unused = response.getheader(RUN_UNUSED_HEADER) is not None
            if unused and run.used is not None:
                run.used["gpu_runs"] = 0
            for ticket in counted:
                if unused:
                    self.budget.give_back_run(ticket)
                else:
                    self.budget.publish(ticket)
        if not self._take_answer(handler):
            return False
        may_pend = run.action is not None and plan.pends
        length_hdr = response.getheader("Content-Length") or ""
        framed = response.getheader("Transfer-Encoding") is not None
        body = _BodyWait(response, self._own_gpu_run(handler, plan))
        if (may_pend or counted or (plan.forks and (plan.path == "/mcp" or response.status == 429))) \
                and handler.command != "HEAD" and not framed \
                and length_hdr.isdigit() and int(length_hdr) <= queued_presses.PENDING_MAX:
            run.whole = body.read(int(length_hdr))
            if response.length:
                raise http.client.IncompleteRead(run.whole, response.length)
        answer = None if run.whole is None else queued_presses.Answer(
            response.status, response.getheader("Content-Encoding"), run.whole, mcp=plan.path == "/mcp")
        run.serve_id = answer.pending_id() if may_pend and answer is not None else None
        from .lanes import WARM_UNAVAILABLE
        no_worker = answer is not None and answer.refused_with(WARM_UNAVAILABLE)
        if no_worker:
            for ticket in counted:
                self.budget.give_back(ticket)
            counted.clear()
            run.used = None
        capped = self.cgroups.hit(entry.cgroup, before) if response.status >= 500 or no_worker else None
        if capped:
            raise Capped(*capped)
        if run.whole is not None and refundable and refused_release_soon(
                response.status, response.getheader("Content-Encoding"), run.whole, rpc=to_mcp):
            run.used = None
            for ticket in counted:
                ticket.reached = False
        status, headers = _relayed_head(response, handler.path, framed)
        run.sent = True
        rechunk = framed and run.out is handler and handler.request_version != "HTTP/1.0"
        run.out.send_response(status)
        for name, value in headers:
            run.out.send_header(name, value)
        if rechunk:
            run.out.send_header("Transfer-Encoding", "chunked")
        run.out.send_header("Connection", "close")
        run.out.end_headers()
        if run.whole is not None:
            run.out.wfile.write(run.whole)
        if handler.command != "HEAD":
            while True:
                try:
                    chunk = body.read1(16 * 1024)
                except OverflowError as exc:
                    raise http.client.HTTPException(f"a person's serve's chunk size was unreadable: {exc}") from exc
                if not chunk:
                    break
                run.out.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if rechunk else chunk)
            if response.length:
                raise http.client.IncompleteRead(b"", response.length)
            if rechunk:
                run.out.wfile.write(b"0\r\n\r\n")
        return True

    def _proxy_finish(self, handler, plan, run):
        """Finalize presses, usage logs, admission slots, connections, and backend timers."""
        entry = plan.entry
        cut = not self._take_answer(handler)
        if run.press is not None:
            run.press.serve_id = run.serve_id if run.whole is not None else run.press.reply.pending_id()
            if run.press.serve_id is not None:
                run.press.reply = None
                self._presses.named(run.press)
            else:
                self._keep_if_drained(run.press)
            run.press.done_at = time.monotonic()
        if run.used is not None and not cut and run.response is not None:
            self._count_use(plan.key, run.used, pending=run.serve_id is not None)
        if run.activity_id is not None:
            self.activity.replied(run.activity_id, run.response.status if run.response is not None else None,
                                  pending=run.serve_id is not None or (run.press is not None
                                                                       and run.press.serve_id is not None),
                                  outcome=run.outcome)
        elif plan.activity_id is not None:          # admitted, but never sent to its serve
            self.activity.replied(plan.activity_id, None, pending=False, outcome="failed")
        if run.action is not None:
            compiled = run.compiled_before is not None and \
                _compile_mark(entry, run.action.kernel) not in (None, run.compiled_before)
            self.admission.release(run.action, run.response.status if run.response is not None else None,
                                   compiled=compiled, pending=run.serve_id is not None, parks=run.parks)
        if run.response is not None:
            run.response.close()
        # a page's settings report (POLL_WRITE) stores only in the serve's memory: no usage to measure
        wrote = run.response is not None and 200 <= run.response.status < 300 \
            and handler.command not in {"GET", "HEAD", "OPTIONS"} and not plan.poll
        run.response = run.body = None
        if run.connection is not None:
            run.connection.close()
        with entry.mu:
            entry.forget(handler.connection)
            if not plan.poll:
                entry.busy = max(entry.busy, time.time())
            if wrote and entry.control is not None:
                self._note_usage(entry)
            if wrote:
                self._pool_dirty(entry.group)

    def _send_pending(self, handler, press):
        """Answer a press that waits at the front: pending, with an id its client reads the reply by
        (queued_presses.py), its place and an estimated wait. The client's connection is ended here, and the
        request goes on without it. -> False when the client had gone, which nothing then reads."""
        try:
            handler._send_json(200, self._pending_payload(press))
            handler.wfile.flush()
        except OSError:
            return False
        with contextlib.suppress(OSError):
            handler.connection.shutdown(socket.SHUT_WR)
        return True

    def _pending_payload(self, press):
        place = self.admission.place(press.action)
        payload = {"ok": True, "stage": "pending", "pending": True, "id": press.id,
                   "hint": f'run_result {{"id": "{press.id}"}} returns its reply once it is done'}
        if place is None:
            payload["note"] = "Its turn has come, and it is starting."
        else:
            payload["queued"] = {"place": place[0], "wait_s": place[1]}
            ahead = place[0] - 1
            payload["note"] = (f"The machine is busy: {ahead} {'action is' if ahead == 1 else 'actions are'} ahead "
                               f"of yours, about {place[1]:g} s." if ahead else
                               f"The machine is busy: yours is next, in about {place[1]:g} s.")
        return payload

    def _answer_press(self, handler, op, press_id, press):
        """Answer a read (run_result or run_status) of a press the front answered pending and its serve did not:
        pending while it waits or is under way, its kept refusal or reply (run_result), and an unknown id's refusal
        as the serve gives one for a press of nobody's or one that expired."""
        from .run_pending import UNKNOWN_HINT, UNKNOWN_ID
        if press is None:
            handler._send_json(404, {"ok": False, "stage": "request", "code": "unknown_run_id",
                                     "error": UNKNOWN_ID.format(id=press_id), "hint": UNKNOWN_HINT})
        elif press.drained and press.reply is None and op != "run_status":
            # a release's drain refused it before a restart of this front: the refusal, as a kept 503 is (429)
            handler._extra_headers = {"Retry-After": str(admission.RETRY_AFTER_S)}
            try:
                handler._send_json(429, {**drain.refusal(), "id": press.id})
            finally:
                handler._extra_headers = None
        elif press.drained and press.reply is None:
            handler._send_json(200, {"ok": True, "done": True, "stage": "done", "pending": False, "id": press.id,
                                     "hint": f'run_result {{"id": "{press.id}"}} returns its reply'})
        elif press.done_at is None or press.reply is None:
            # waiting, under way, or just answered pending by its serve, whose id the next read goes to
            handler._send_json(200, {**self._pending_payload(press), "done": False})
        elif op == "run_status":
            # in the serve's words for a run that ended (run_pending's state): failed when what is kept is no reply
            # of the op's, as for a reply cut short. When the op's own reply was too
            # large to keep it ended with its reply lost: the serve calls a run finished
            # only when its reply says ok, which went with the reply, so neither word fits
            lost = {"reply_lost": True, "hint": queued_presses.REPLY_LOST} if press.reply.lost \
                else {"hint": f'run_result {{"id": "{press.id}"}} returns its reply'}
            state = "failed" if press.reply.failed else "ended" if press.reply.lost else "finished"
            handler._send_json(200, {"ok": True, "done": True, "stage": "done", "pending": False, "id": press.id,
                                     "state": state, **lost})
        else:
            press.reply.send_to(handler)                # kept for every read until it expires (queued_presses)

    def _personal_route(self, handler):
        """Whether a request is a person's, which _proxy routes, judges and counts on their request rate, or one the
        root answers for anyone -> None for the root's (the KernelBox setup cell and its bundle, and the page's public
        files but its HTML pages), else whether it is a page shell, an HTML page among those files. The one judgement
        _proxy and refuses_before_continue both make, so no request is refused for its rate before 100 Continue that
        its rate would not count after it."""
        from . import kbox_link
        raw = handler.path
        if handler.command == "GET" and (raw.split("?", 1)[0] in (kbox_link.CELL_PATH, INLINE_SASS_REFERENCE_JS)
                                         or kbox_link.is_bundle_path(raw)):
            # The setup cell and its bundle hold no person data, and only the root may read the
            # bundle's path secret, which a person's jail keeps out of reach. The inline SASS
            # reference's script describes the install, and its page loads it as a script, which no
            # person's serve may send (_relayed_head).
            return None
        real = None if handler._declares_body() else self._page_file(handler)
        if real is None:
            return False
        if handler.command in ("GET", "HEAD") and real.endswith((".html", ".htm")):
            return True
        return None

    def _too_fast_for_one(self, handler, key):
        """Take one token of ``key``'s request rate for a request the front refuses itself, unrelayed -> True when the
        rate refused it, with the plain 429, none of its body read, and its connection closed."""
        too_fast = None if key is None or self.rate is None else self.rate.take(key)
        if too_fast is not None:
            self._note_refused(key, person_rate.CODE)
        if too_fast is None:
            return False
        send_too_fast_unread(handler, too_fast)
        return True

    def _note_refused(self, key, code):
        """Count a refusal of ``key``'s request by the rate (person_rate.CODE) or the hour (person_budget.CODE): in
        the front's tally, by code alone (admission.Tally), and in the log, by person, at most once a minute
        (RefusalLog). Neither writes a call-log row, so this is how the owner sees whom the two refuse, and how
        often. The tally keeps them apart from its box_full refusals, so a front's restart keeps them as the
        previous period's too (_clean_tally)."""
        self.admission.tally.refuse_request(code)
        self.refusals.note(key, code)

    @staticmethod
    def _declared_length(handler):
        """The length of a request's body as its one Content-Length declares it, 0 without one -> that length, or
        Unavailable("bad_request") for a request the personal proxy cannot relay: chunked, with several lengths, or
        with one that is no integer, below 0 or over validate._MAX_BODY."""
        from .validate import _MAX_BODY
        lengths = handler.headers.get_all("Content-Length") or []
        if len(lengths) > 1 or handler.headers.get("Transfer-Encoding") is not None:
            raise Unavailable("bad_request", "the personal proxy requires one Content-Length")
        try:
            length = int(lengths[0]) if lengths else 0
        except ValueError as exc:
            raise Unavailable("bad_request", "Content-Length must be an integer") from exc
        if length < 0 or length > _MAX_BODY:
            raise Unavailable("bad_request", "the request body is too large")
        return length

    def _page_file(self, handler):
        """The file the root may answer this request with for a person, by realpath, or None: a
        plain path that names no workspace route (handler.py:LiveHandler._public_page_file) and a
        regular file that the person's own serve could read too, under the read roots its jail
        grants. So no link, directory index or overlay reaches root data, root work or another
        home. A pack of the shell's files (shellpack.py) is the root's when each file it names is,
        and is then its first file."""
        if not handler._public_page_file():
            return None
        packed = shellpack.names(handler.path)
        paths = ["/" + name for name in packed] if packed else [handler._shell_seg(handler.path)
                                                               or handler.path.split("?", 1)[0]]
        reals = [os.path.realpath(handler.translate_path(path)) for path in paths]
        if all(os.path.isfile(real) and any(real == root or real.startswith(root + os.sep) for root in self.read_roots)
               for real in reals):
            return reals[0]
        return None

    def _front_word(self, key) -> str:
        """The FRONT_HEADER this front sends the serve of ``key`` with every request: its queue's level and length,
        the person's place in it, and a release's notice (release_notice.py) from this front's own file, which no
        request can set. Every hop sends it, the owner's free too, because a serve reads a request without it as
        no word, which would take the notice off the person's page for a poll."""
        release_at = release_notice.file_at(self.srv.workdir)
        return json.dumps({"level": self.level.level, "queued": self.admission.queue()[0],
                           "place": self.admission.place_of(key),
                           **({"release_at": release_at} if release_at else {})}, separators=(",", ":"))

    def _loop(self):
        while not self._stop.wait(1):
            if self._warm_said is not self.warm and self.warm.wait_ready(0):
                # how long a visitor's first inline-SASS build after a restart waits (guests.GuestServe._await_warm)
                self._warm_said = self.warm
                _say(f"[people] the warm template is ready, {time.monotonic() - self._warm_born:.0f} s after it "
                     "started")
            if self.cold is not None and self._warm_mu.acquire(blocking=False):
                try:
                    if self.warm.wait_ready(0):
                        self._retire_cold()
                    elif self.warm.state == 'failed' and time.monotonic() >= self._warm_retry_at:
                        # serves forked from the cold template, as the guest serve's inline SASS, stay so until a
                        # warm one is ready (guests.GuestServe._serve), so a failed one is not left for the next
                        # person's start to replace
                        # the wait starts at a try, never at a tick whose failed template still stops
                        try:
                            tried = self._replace_failed_warm()
                        except Exception as exc:    # noqa: BLE001 - it must never stop everyone's expiry
                            tried = True
                            _say(f"[people] a new warm template did not start: {type(exc).__name__}: {exc}")
                        if tried:
                            self._warm_retry_at = time.monotonic() + WARM_RETRY_S
                finally:
                    self._warm_mu.release()
            # a warm template with no interpreter copy of its own is replaced without waiting for a start to find it,
            # and one replaced stops once its last serve has ended (people_backends._renew_copyless_warm)
            if self._warm_mu.acquire(blocking=False):
                try:
                    self._renew_copyless_warm()
                    self._stop_replaced_warms()
                except Exception as exc:            # noqa: BLE001 - it must never stop everyone's expiry
                    _say(f"[people] the warm template's renewal failed: {type(exc).__name__}: {exc}")
                finally:
                    self._warm_mu.release()
            self._shut_dead_listeners()
            try:
                self._stop_heavy()
            except Exception as exc:                # noqa: BLE001 - it must never stop everyone's expiry
                _say(f"[people] the heavy compile stop failed: {type(exc).__name__}: {exc}")
            # each step looked up and run inside its own try, so none can stop everyone's expiry
            for what, step in (("the admission sample", lambda: self.admission.sample()),
                               ("the stale page loads", lambda: self._drop_stale_loads()),
                               ("the tally", lambda: self._write_tally()),
                               ("the budget's file", lambda: self.budget.save()),
                               ("the access log's file", lambda: self.usage.save()),
                               ("the end of lingering builds", lambda: self._end_lingering()),
                               ("the access log's pending runs", lambda: self._time_runs()),
                               ("the activity log", lambda: self._take_activity())):
                try:
                    step()
                except Exception as exc:            # noqa: BLE001 - it must never stop everyone's expiry
                    _say(f"[people] {what} failed: {type(exc).__name__}: {exc}")
            self._take_back_room()
            if time.monotonic() >= self._remote_retry and (self._remote_job is None or self._remote_job.done()):
                self._remote_retry = time.monotonic() + 10

                def retry_remote():
                    self._remote_job = self._pool.submit(self._retry_remote)
                for what, step in (("the remote sessions' retry", retry_remote),
                                   ("the removal notes' sweep", self._sweep_notes),
                                   ("the cgroups' sweep", self.cgroups.sweep)):
                    try:
                        step()
                    except Exception as exc:        # noqa: BLE001 - it must never stop everyone's expiry
                        _say(f"[people] {what} failed: {type(exc).__name__}: {exc}")
            if time.monotonic() >= self._clock_retry:
                self._clock_retry = time.monotonic() + CLOCK_RETRY_S
                try:
                    self._rewrite_clocks()
                except Exception as exc:            # noqa: BLE001 - it must never stop everyone's expiry
                    _say(f"[people] the clocks were not written again: {type(exc).__name__}: {exc}")
            for key, task in list(self._jobs.items()):
                if task.done():
                    self._jobs.pop(key)
            try:
                self._tell_level()
            except Exception as exc:                # noqa: BLE001 - it must never stop everyone's expiry
                _say(f"[people] the busy level was not read: {type(exc).__name__}: {exc}")
            try:
                self._likely_tick()
            except Exception:                       # noqa: BLE001 - the next second tries again
                pass
            try:
                self._lifetime_jobs()
            except Exception as exc:                # noqa: BLE001 - it must never stop everyone's expiry
                _say(f"[people] the lifetime turn failed: {type(exc).__name__}: {exc}")

    def _lifetime_room(self) -> int:
        """How many more lifetime jobs the pool takes now: four at once, the activity log's asks (_take_activity),
        which a pending run makes for hours, not counted, so they never hold back an idle stop or an expiry."""
        return 4 - sum(1 for job in self._jobs if not (isinstance(job, tuple) and job[0] == "activity"))

    def _renewal_stops(self):
        """Stop, in the lifetime loop's own thread, every serve whose KernelBox credential's date is near
        (_renewal_due), so no job, pool or expiry of the loop holds one back. They run one after another, each up to
        its stop's wait, and the rest of the loop waits for them. Each person's lock is taken without waiting, so one
        person's start, removal or hold never holds back another's stop: a lock that is busy is tried again at the next
        turn. A stop that failed waits for its retry time (_stop_for_renewal)."""
        now, mono = time.time(), time.monotonic()
        with self._mu:
            due = [entry for entry in self._backends.values() if _renewal_due(entry, now)]
        for entry in due:
            if entry.renewal_retry_at > mono or not entry.mu.acquire(blocking=False):
                continue
            try:
                # again under the lock: admission may have tried a stop that failed meanwhile
                if entry.renewal_retry_at <= time.monotonic() and _renewal_due(entry, time.time()):
                    self._stop_for_renewal(entry)
            except Exception:                       # noqa: BLE001 - said, and timed (_stop_for_renewal)
                pass
            finally:
                entry.mu.release()

    def _stop_for_renewal(self, entry):
        """Stop ``entry``'s serve whatever it runs, as an owner's hold does (_stop_backend, which waits for an upkeep
        pass that may be under way), because its KernelBox credential's date is near (_renewal_due): its open requests
        are cut off, and its runs end with it and read as a restart of the serve. The front's log says the stop, or
        its failure, in one line. A stop that fails is raised, and neither the loop (this stop and the idle stop) nor
        admission's renewal tries it again before UPKEEP_RETRY_S later (Backend.renewal_retry_at).

        Before the stop is tried it forgets the person's upkeep due time, as a start of their serve does (_spawn). A
        running serve keeps one only from an idle stop that left it running: its ask found a pass running (a minute
        on) or had no answer (an hour on), or the stop after it failed, once the ask was answered (the time it gave,
        or none) or found no channel to ask on (an hour on). Such a time comes from before the person's latest
        requests. Their upkeep then comes when an idle stop would have asked (_upkeep_due with no known time, which
        reads their idle window live, a visible tab's polls included), whether this stop succeeds or fails and
        whether the start of their next serve succeeds or not, because admission moves a request's clock before it
        calls this, and a page's say or settings keep-alive (CLOCKLESS) moves none. A forgotten time that the due
        file could not take reaches it at the next write or the lifetime loop's next turn (_flush_dues). The caller
        holds entry.mu."""
        self._set_due(entry.key, None)
        try:
            self._stop_backend(entry, wait_s=self._upkeep_stop_wait_s(entry))
        except Exception as exc:
            entry.renewal_retry_at = time.monotonic() + UPKEEP_RETRY_S
            _say(f"[people] {entry.key}'s serve did not stop for its credential's renewal, and is tried again in a "
                 f"minute: {type(exc).__name__}: {exc}")
            raise
        left = entry.kbox_until - time.time()
        _say(f"[people] {entry.key}'s serve was stopped for its credential's renewal, "
             + (f"{left:.0f} s before" if left >= 0 else f"{-left:.0f} s after") + " the credential's date")

    def _lifetime_jobs(self):
        """One turn of the lifetime loop's jobs for each person: first, in this thread, the stops of serves whose
        KernelBox credential's date is near (_renewal_stops), then an expired workspace's removal, an idle serve's
        stop (_stop_idle) and a stopped person's quiet upkeep (_quiet_upkeep), at most four at a time. An idle stop
        that asks the upkeep, and a quiet upkeep, each wait up to UPKEEP_WAIT_S for a person's serve's upkeep, so
        they go to a worker of their own (_upkeep_pool), one job at a time, and other people's starts, the
        shared-memory relief, the drain's questions and the expiries never wait behind them. Whether
        an idle stop asks is decided here, by the policy now, so one on the shared pool never asks."""
        try:
            self._renewal_stops()
        except Exception as exc:            # noqa: BLE001 - it must never stop everyone's expiry
            _say(f"[people] the renewal stops failed: {type(exc).__name__}: {exc}")
        settings = self.srv.personal_settings()
        ttl, upkeep = settings["ttl_hours"] * 3600, personal_upkeep.on(settings)
        try:
            self._forget_dues()             # the due times of an older policy
            self._flush_dues()              # and the file again, when its last write failed
        except Exception as exc:            # noqa: BLE001 - it must never stop everyone's expiry
            _say(f"[people] the upkeep due times were not read: {type(exc).__name__}: {exc}")
        for key in self.keys():
            if not person_dir_ok(key) or key in self._jobs or self._lifetime_room() <= 0:
                continue
            try:
                entry = self.backend(key)
            except Unavailable:
                continue
            except Exception as exc:                # noqa: BLE001 - one home must never stop everyone's expiry
                if key not in _UNLOADABLE:
                    _UNLOADABLE.add(key)
                    _say(f"[people] {key}'s workspace could not be loaded: {type(exc).__name__}: {exc}")
                continue
            if entry.retry_at > time.monotonic() or entry.last is None:
                continue
            if entry.held and entry.last + ttl / 2 <= time.time():
                # taken without waiting, as a hold keeps it while it waits up to UPKEEP_WAIT_S for a pass: the
                # loop never waits on one person, and the next turn writes the clock
                if not entry.mu.acquire(blocking=False):
                    continue
                try:
                    _keep_held_clock(entry, ttl)
                except OSError:                    # a full disk: the hold still stops its expiry here, and the
                    pass                           # next pass writes again; it must never stop everyone's loop
                finally:
                    entry.mu.release()
            expired = _removable(entry, ttl, time.time(), self.clock_floor)
            # an open tab's polls count only for POLL_KEEPS_S after the person's last real action (_idle_since), and
            # their open requests not at all, as an imported kernel's follow always holds one (_busy_requests). A serve
            # whose forced stop failed waits for that stop's retry time (_stop_for_renewal).
            idle = _idle_since(entry, self.counted_since) + IDLE_STOP_S <= time.time() \
                and not _busy_requests(entry) \
                and entry.proc is not None and entry.pool_hold <= time.monotonic() \
                and entry.renewal_retry_at <= time.monotonic()
            # decided now: only a stop that is due, its busy grace over (Backend.busy), asks, on the upkeep's worker.
            # One in its grace is checked on the shared pool each turn, as with the upkeep off, and leaves the stop
            # to a later turn's ask. A held person is never asked: the hold stops their serve itself, and one whose
            # hold failed to stop it gets main's stop on the shared pool, without an ask, every turn until it stops.
            ask = upkeep and idle and not expired and not entry.held and entry.busy + IDLE_STOP_S <= time.time()
            if ask and not self._upkeep_worker_free():
                continue                                # its turn comes once the upkeep's worker is free
            if expired or idle:
                def work(entry=entry, ask=ask, stops=ask or not upkeep or entry.held):
                    # the upkeep's worker never waits for a person's lock (a start, a hold): this person's turn comes
                    # again UPKEEP_RETRY_S later, so one whose lock is often busy never keeps the worker from others
                    if not entry.mu.acquire(blocking=not ask):
                        entry.retry_at = time.monotonic() + UPKEEP_RETRY_S
                        return
                    try:
                        # Admission may have reset the clock since this background job was selected.
                        now = time.time()
                        ttl_s = self.srv.personal_settings()["ttl_hours"] * 3600
                        if _removable(entry, ttl_s, now, self.clock_floor):
                            return self._remove(entry, "expired")
                        # A stop since then (a hold, the credential's renewal) left no serve to stop, and a forced stop
                        # that failed since waits for its retry time.
                        if entry.proc is not None and not _busy_requests(entry) and entry.last is not None \
                                and _idle_since(entry, self.counted_since) + IDLE_STOP_S <= now \
                                and entry.pool_hold <= time.monotonic() and entry.renewal_retry_at <= time.monotonic():
                            # A run's end restarts the idle window, so its reply can still be collected.
                            if self._running(entry):
                                entry.busy = now
                            elif entry.busy + IDLE_STOP_S <= now and stops:
                                self._stop_idle(entry, ask_upkeep=ask)
                    finally:
                        entry.mu.release()
                if ask:
                    self._jobs[key] = self._upkeep_job = self._upkeep_pool.submit(work)
                else:
                    self._jobs[key] = self._pool.submit(work)
            elif upkeep and not self._running_now(entry) and self._upkeep_due(entry, time.time()) \
                    and self._may_start_quietly():
                # a running serve is never asked here: its idle stop asks (_stop_idle)
                self._jobs[key] = self._upkeep_job = self._upkeep_pool.submit(self._quiet_upkeep, entry, entry.last)

    def bake_soon(self):
        """Make the starting kernels' bake stand for the people's settings and the serve's arch now
        (serve/starting_bake.py): at the serve's start (startup.py), at each change of the settings once a bake began,
        and at a new person's start when none began, the arch changed or the last bake failed for good (_spawn_held)."""
        if self.srv.allow_run and getattr(self.srv, "offer_tutorials", True):
            from .personal_backend import person_settings
            with self._mu:
                self.bake.begin(person_settings(self._settings), self.srv.arch)

    @contextlib.contextmanager
    def _bake_room(self, cgroup):
        """The starting kernels' bake's room in the people's shared memory, which it runs in (starting_bake.Bake):
        what one person's install reserved when each person built their own (admission.INSTALL), let through by
        admission as any action and held until the bake ends, so the bake never takes the people past what admission
        let through. Under a people's cap too small for that, it reserves all admission ever
        lets through (their cap's SHARED_MARK), so it still runs once the people's memory allows. It
        waits as long as admission keeps it waiting; a front that stops refuses it."""
        from .person_cgroups import SHARED_MARK
        reserve = admission.INSTALL
        if self.cgroups.shared:
            reserve = min(reserve, int(self.cgroups.shared * SHARED_MARK))
        action = self.admission.enter(STARTING_DIR, None, cgroup, warm=True, reserve=reserve,
                                      label="starting bake", hold_max_s=math.inf, tally=False)
        try:
            while action is not None and not self.admission.wait(action, time.monotonic() + 60.0,
                                                                 drain_refuses=False):
                pass
            yield
        finally:
            if action is not None:
                self.admission.drop(action)

    def policy_changed(self):
        """A save of the root's settings: read them again and publish them to the homes. Callers run after their save
        let go of its lock, so two saves can call this together. ``_policy_mu`` serializes the read and the publish
        whole, so each publish reads a file at least as new as the one before it read, and an older snapshot, such
        as an "on" read before another save stored "preview", is never published
        last. It is apart from ``_mu`` so a slow read never holds up requests."""
        from .personal_backend import person_settings, settings_snapshot
        with self._policy_mu:
            snapshot = settings_snapshot(self.srv)
            with self._mu:
                # the bake for the new settings and arch begins before a start can read them, so no start takes the
                # bake of the old ones for them; a save that changed neither
                # begins nothing
                if self.bake.begun and (person_settings(snapshot), self.srv.arch) != \
                        (person_settings(self._settings), self.bake.arch):
                    self.bake.begin(person_settings(snapshot), self.srv.arch)
                self._settings = snapshot
                self._settings_generation += 1
        self._forget_dues()                     # a changed retention.personal: every due time is reckoned again
        for group in {entry.group for entry in list(self._backends.values()) if entry.group}:
            self._pool_dirty(group)

    def _write_tally(self, now=False):
        """Each TALLY_EVERY_S, and at close: sample the people's memory against its mark, then write the tally
        (admission.Tally), counts and times only, where the next front reads it and the owner's `kernelgod activity`
        and `kernelgod people --load` do (studio/cloud/selfhost/_kg_activity.py). ``previous`` is the tally of the
        front before this one, which ran from the release before this one to this one. The refusals the log has not
        said yet are said too, the ones that waited a minute or, at close, all (RefusalLog.say_waiting)."""
        if not now and time.monotonic() - self._tally_at < TALLY_EVERY_S:
            return
        self._tally_at = time.monotonic()
        self.admission.note_mark()
        self.refusals.say_waiting(everything=now)
        from rsi_core.io import atomic_write_json
        atomic_write_json(self._tally_path, {**self.admission.tally.report(), "previous": self._tally_before})

    def close(self):
        with contextlib.suppress(Exception):    # the tally only says what happened: never a reason not to close
            self._write_tally(now=True)
        self.budget.save(now=True)              # the counts' last seconds, for the next front (it never raises)
        self.usage.save(now=True)               # nor does the access log's
        if self.links is not None:
            self.links.save()                   # the link guests' last renewals, for the next front (nor does it)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        self._pool.shutdown(wait=True)
        self.activity.close()                   # the operations still followed, with what the front saw (never raises)
        # a job not yet begun is dropped, and one under way asks no upkeep it has not asked yet (_ask_upkeep), so
        # this waits for one pass at most
        self._upkeep_pool.shutdown(wait=True, cancel_futures=True)
        for entry in list(self._backends.values()):
            # a home a process still holds (_stop_backend's personal_processes_alive) never keeps the others running
            with entry.mu, contextlib.suppress(Unavailable):
                self._stop_backend(entry)
        if self.guests is not None:
            self.guests.close()
        with self._warm_mu:
            for template in (self.cold, self.warm, *self._replaced_warms):
                if template is not None:
                    template.stop()
            self.cold, self._replaced_warms = None, []
        if self._front_lock is not None:            # the next front may start (_front_lock)
            os.close(self._front_lock)
            self._front_lock = None
