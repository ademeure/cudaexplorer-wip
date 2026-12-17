# The page link

A browser page can call a KernelBox directly, with no bearer token anywhere in the browser. The
page holds an ECDSA P-256 key that WebCrypto made with `extractable: false`, links it once with a
one-time code, and then signs every request. This is how a KernelScope page uses a person's own
KernelBox in their own Modal workspace: the server that serves the page never holds anything that
can use that workspace. The code is `python/kernelbox/mcp/page_link.py`, the page's GPU controls
are `python/kernelbox/mcp/page_gpu.py`, and the spend cap it runs under is
`python/kernelbox/mcp/spend.py`. KernelScope's side of the same link is
[OWN_GPU.md](../../kernelscope/docs/OWN_GPU.md).

## Turning it on

| Setting | What it does |
|---|---|
| `KBOX_PAGE_ORIGINS` | the page origins that may link and call, comma-separated, each `https://host[:port]` (or `http://` on loopback), exactly as a browser sends it: lowercase, no path, a port from 1 to 65535 with no leading zero and never the scheme's own; unset means no page routes |
| `KBOX_PAGE_ONLY=1` | serve only `/page/v1/*`: `/mcp` is not mounted at all, and no tokens or `kbox-mcp-tokens` Secret are needed |
| `KBOX_PAGE_POOL_ADMIN=1` | allow `/page/v1/gpu` on a mixed-owner server (serving both `/mcp` and `/page/v1/*`) to change shared pool windows, daily limits, or force-stop pools; implied by `KBOX_PAGE_ONLY=1` |
| `KBOX_GPU_USD_PER_DAY` | the daily GPU spend cap in USD, on any server, page link or not |
| `KBOX_GPU_USD_CEILING` | the highest daily cap a page may set through `/page/v1/gpu`, at least `KBOX_GPU_USD_PER_DAY`; unset means `KBOX_GPU_USD_PER_DAY`, so a page may lower the cap but never raise it |
| `KBOX_BUNDLE_SHA256` | the bundle this deployment came from; `/page/v1/status` reports it so the page can say when KernelBox is out of date |

The Modal router bakes these from the deploy shell. The deploy checks only the settings; the
router checks at its start that its image has `cryptography`, and refuses to start without it. A
local `kbox mcp --transport streamable-http` serves the page routes too, with its state under
`<task store>/page/`, and `python -m kernelbox.mcp.page_link code` writes it a cell code.

## Two classes of key

The install cell runs in the person's own Modal workspace, so a code it wrote proves Modal access.
That makes the cell the one root of trust, and every key has one of two classes:

| | A cell key | A browser key |
|---|---|---|
| linked with | a code the install cell wrote | a code a cell key minted (`/page/v1/code`) |
| may call, read the status and the key list | yes | yes |
| may mint a code for another browser | yes, except on a page-only KernelBox | no |
| may revoke | any key | only itself |

So a browser key can never add anyone or keep anyone out. A page-only KernelBox (`KBOX_PAGE_ONLY=1`, which the
install script deploys) mints no browser codes at all, and refuses `/page/v1/code` with 403 `forbidden`, because a
key a page mints for another browser could outlive that page: each browser links with the install command's code
instead. Revoking a key also removes the browser
keys it added (a browser key is valid only while the cell key that added it is not revoked) and the
browser code it minted, if that code is still pending. A key id that is linked, or was, cannot be
linked again: a link with it is refused with 409 `already_linked` or `retired_key`, so a code can
never change another key's class, and a browser whose key was unlinked makes a new key.

**Taking it back.** Linking with a cell code removes every browser key and the pending browser
code, while other cell keys stay. So after a page was taken over, running the install cell again
and opening its link removes anything that page added. A cell key that was itself the taken-over
page's can be revoked from any other cell key.

## Protocol

**One-time codes.** A code is 32 random bytes in base64url (43 characters), valid for 5 minutes
and once. The Modal Dict `kbox-page-link` keeps `{"sha256": hex(sha256(code)), "expires": now +
300}` in one of two slots: `code/cell`, which only the install cell writes, and `code/browser`,
which only a cell key's `/page/v1/code` writes (its record also names that key, `minted_by`). Each
slot holds one pending code, so a browser code never replaces the cell's. The router compares a
presented code with reads first, so a wrong code never touches the store, then takes the record
with an atomic `pop` and compares again, so a code works once even when two requests race. When
linking fails after the code was taken, the code goes back to its slot.

**Link.** `POST /page/v1/link` with `{"v": 1, "code", "jwk": {"kty": "EC", "crv": "P-256", "x",
"y"}, "label"}`, from an allowed Origin. The key id is the first 22 characters of
`base64url(sha256(x || y))`. The router stores the public key under that id with its `label`,
`class`, `added_by` (the minting cell key, for a browser key), `created` and `last_used`, and
answers `{"ok": true, "key_id", "server_time", "class", "usd_per_day", "boot_id"}`. At 32 keys that would stay
linked, a cell link drops the key used least recently to make room, because its code proves Modal access, while a
browser link is refused with 409 `keys_full`, and its code is not used up. A browser code
whose cell key was revoked is refused as `bad_code`. Codes are 256-bit, so no rate limit guards
the link.

**Where keys live.** The keys are files that only ever grow, so no writer can undo another's
change, on a Modal Volume of their own, `kbox-page-keys`, that only the router mounts (never a GPU
class: the GPU classes mount the task store). A Dict entry would expire after 7 days without use,
and a key must last 30.

| File | Written |
|---|---|
| `keys/<key id>.json` | once, at its link |
| `revoked/<key id>` | at its revoke, and never removed |
| `epochs/<ms>` | at a take-back (a cell link), its time; the newest one counts |
| `used/<key id>` | its last use, at most once a minute, beside the call rather than before it (its Volume commit takes a second or more); losing it only shortens the key's life |

A key is valid while its file exists, it has no revocation, it is a cell key or was linked after
the newest take-back by a cell key that is not revoked, and it was used within 30 days. Each rule
is a fact that only grows, so a router that is behind (during a deploy overlap) can add facts but
never bring a revoked key back or undo a take-back. The router reloads the Volume at most every
5 s, and when a reload fails it refuses page requests with 503 `unavailable` rather than answer
from an older copy. A revoke or a take-back answers ok only once its commit succeeded. The Volume's
commits and reloads run on a thread of their own. Locally the same files live under
`<task store>/page/keys/`.

The two code slots stay in the Dict `kbox-page-link`, for its atomic `pop`. A TrustedGpu container
could reach that Dict only if code escaped the C worker, which was already true before the page
link.

**What a link costs.** `/page/v1/link` has no rate limit: codes are 256-bit, so guessing one is
hopeless, and one unauthenticated link costs the router two Dict reads (the two slots) and a check
that the key is a point on P-256.

**Signed requests.** Every other route takes four headers: `X-Kbox-Key` (the key id),
`X-Kbox-Time` (whole Unix seconds), `X-Kbox-Nonce` (16 random bytes in base64url) and
`X-Kbox-Signature` (base64url of the 64-byte `r || s` that WebCrypto's ECDSA P-256 SHA-256
returns), and no query string. A fifth, `X-Kbox-Boot`, names the router process the request is
signed for, once the page knows it. The signed text, in UTF-8, is

```text
kbox-page-v1\n<METHOD>\n<KernelBox origin, lowercase>\n<path>\n<key id>\n<time>\n<nonce>\n<base64url(sha256(body))>
```

and, with `X-Kbox-Boot`, that text followed by `\n<boot id>`.

**The boot id.** Each router process draws 16 random bytes at its start (in `PageLink.__init__`,
never at import, so two restores of one memory snapshot differ) and names them, in base64url, as
`boot_id` in the link's answer, in every answer of a verified request (HTTP 200), and in a `stale`
refusal. The page signs each request for the boot id it heard last, and keeps that boot id and its
clock offset with its link in IndexedDB (written beside the request, never awaited), so a page
load signs its first request for the process it last heard from, at that process's clock. A
router's nonce memory is its process's own, so a request signed for another boot id is refused,
and the page's one retry after a `stale` mends both its clock and its boot id: after a restart,
that is the one retry a cold start costs anyway. A router from before boot ids names none, so the
page signs for it exactly as before and sends no `X-Kbox-Boot`, which that router's preflight
would not allow. A request without `X-Kbox-Boot` is checked as before, with the time floor its
only guard across a restart (see "Threat model"). A page signs so only for a link that has never
heard a boot id: every request of a page from before boot ids, and a newer page's first request
on a link made before boot ids. A new link starts from what its router names, and a stored link
for another KernelBox brings no boot id.

**Put back to a router from before boot ids.** When a person's KernelBox is installed again from
a bundle from before boot ids while a browser's link holds a boot id, that router's preflight
refuses `X-Kbox-Boot`, and the browser cannot tell that from a router that does not answer. The
page shows "Your KernelBox didn't answer. Modal may have stopped or removed it. If it keeps not
answering, set it up again.", with **Try again** and **Get the script to set it up again**. For
up to 600 s the browser may still hold the newer router's preflight answer and send the request,
which the older router refuses as `bad_signature` ("Your KernelBox refused this step
(bad_signature)."). A reload does not mend it, because the boot id is reloaded with the link. Linking again does: the
new link holds what the router names, which is nothing, and the install script that put the old
bundle back prints that link. The page never falls back to signing without a boot id on its own,
because an attacker who can make a request fail could then make the page sign requests that stay
replayable.

All base64url is unpadded. The router reads its own origin as `https://` plus the Host header
its proxy forwards, and logs it at the first signed request, which is how a first deploy confirms
it matches the URL the page uses. The router checks, in this order and before any tool runs:

| Check | Refusal |
|---|---|
| the Origin is in `KBOX_PAGE_ORIGINS` | 403 `origin` |
| the body is within its cap | 413 `too_large` |
| the key is valid (see "Where keys live") | 401 `unknown_key` |
| the time is within 60 s of the router's clock and after the router started | 401 `stale`, with `server_time` and `boot_id` |
| `X-Kbox-Boot`, when sent, is this process's boot id | 401 `stale`, with `server_time` and `boot_id` |
| the nonce is new for this key, and no other request with it is in flight | 401 `replayed` |
| the bodies all requests hold together stay within four times the body cap | 503 `busy`, with `retry_after_s` |
| the signature verifies | 401 `bad_signature` |

The nonce is taken at its check, before the body is read, so of two copies of one request in flight
the second is refused at once. A request that fails after that check (its body, or its signature)
gives the nonce back, because nothing ran. Only a request whose signature verifies counts toward
the key's bound on calls in a window (4096 in two minutes, refused 429 `busy` past it), so
requests that name the key but are never verified cannot use up its calls. A `busy` with
`retry_after_s` means the KernelBox holds as many request bodies as it takes at once; send the
request again after that wait. A page that gets `stale` sets its clock offset from `server_time`
and its boot id from `boot_id`, and signs once more. It signs a second time only when the second
refusal names yet another boot id (two routers answering in turns during a deploy), so it tries at
most three times, and a status read that still ends `stale` is asked again 15 s later, as a `busy`
one is. A request the router cannot finish because a store failed gets 503 `unavailable`, with its
CORS headers.

**Routes.**

| Route | Body | Answer |
|---|---|---|
| `/page/v1/call` | `{"tool", "args", "timeout_s"}` | `{"ok": true, "result"}`, or `{"ok": false, "code", "error", "hint"}` with HTTP 200 for a tool's refusal |
| `/page/v1/status` | `{}` | `key_id`, `class`, `server_time`, `bundle_sha256`, `usd_per_day` (the limit in force), `usd_today`, `resets_at`, `usd_ceiling`, `gpu_catalog` |
| `/page/v1/gpu` | `{"action", ...}`, one of the actions in "The GPU route" | that action's answer, or `{"ok": false, "code", "error", "hint"}` with HTTP 200 for its refusal |
| `/page/v1/code` | `{}` | `{"ok": true, "code", "expires"}`, a code for another browser; a cell key only (else 403 `forbidden`) |
| `/page/v1/keys` | `{}` | `{"ok": true, "keys": [{key_id, label, class, added_by, created, last_used, this}]}` |
| `/page/v1/revoke` | `{"key_id"}` (none: the caller's own) | `{"ok": true, "key_id", "revoked": [every key removed]}`; another key's only from a cell key (else 403 `forbidden`) |
| `GET /page/v1/health` | | `{"status": "ok"}`, unsigned and without CORS, for the install cell |

**Tools.** A call runs only `PAGE_TOOLS` within `PAGE_TOOL_ARGS`: the run and batch tools,
`profile_cubin`, `server_status`, `gpu_queue`, `gpu_catalog`, and `gpu_warm` boot or status.
The call runs as the synthetic agent `page:<key id>`, at standard tier (so no admin tool), in the
human class and the trusted posture, through the same argument checks, validation, rate limit and
GPU queue an MCP `tools/call` takes. The person's GPU controls are not tools: they are
`/page/v1/gpu` (see "The GPU route").

**CORS.** Only `/page/v1/*` sends CORS headers: `Access-Control-Allow-Origin` with the exact
origin when it is allowed, `Vary: Origin`, POST only, the content type, the four signed
headers and `X-Kbox-Boot`, no credentials, and a 600 s preflight cache. A disallowed origin gets a 403 with no CORS
header. `/mcp` and every other path never send one.

## The GPU route

`/page/v1/gpu` holds the person's own GPU controls: the warm pools and their keep-warm windows,
the queued work of every page, the daily limit, and a stop of everything that could still cost
money. It is signed and checked exactly as every other route is (the origin, the small-body cap
of 64 KiB, the key, the 60 s window and the boot id, the nonce and the signature, in that order), and it runs as
the page's agent `page:<key id>`.

**Why a route and not a page tool.** A KernelScope serve relays to the page whatever tool calls
its page worker streams (KernelScope's `kbox_policy.RELAYED_TOOLS` mirrors `PAGE_TOOLS`), so any
tool in `PAGE_TOOLS` can also be called by code that runs in that worker, not only by the page's
own UI. These controls change what the person's GPU costs, so they stay out of `PAGE_TOOLS` and
out of `PAGE_TOOL_ARGS`, and only the page's own UI signs requests to this route. That keeps the
relayed list as narrow as it was.

**Whose work it acts on.** Every page key of a KernelBox belongs to the same person, because each
browser links with the install command's code. So `status` and `cancel` cover the work of
every `page:*` agent, not only this browser's. On a mixed-owner KernelBox (serving both `/mcp`
and `/page/v1/*` with `KBOX_PAGE_ONLY=0` and `KBOX_PAGE_POOL_ADMIN=0`), shared pool-admin
actions (`keep_warm`, `limit`, `stop`, `stop_warm`) are refused with HTTP 200 `pool_admin_disabled`
and omitted from `status.actions` so linked browser keys cannot cut or force-stop `/mcp` tenants'
shared pools unless the operator explicitly grants `KBOX_PAGE_POOL_ADMIN=1` (or `KBOX_PAGE_ONLY=1`).

The body is `{"action": ...}` with only the keys that action takes; any other key, or an unknown
action, is refused with 400 `bad_request`. A refusal of the action itself answers HTTP 200 with
`{"ok": false, "code", "error", "hint"}`, as a tool's refusal on `/page/v1/call` does. A KernelBox
from before this route answers 404 `not_found`, with its CORS headers.

| Action | Body | Answer |
|---|---|---|
| `status` | `{"action": "status"}` | `{"ok": true, "warm": [...], "queue": [...], "spend": {...}, "actions": [...]}` |
| `keep_warm` | `{"action": "keep_warm", "gpu_type": "H100", "keep_warm_s": 300}` | gpu_warm set's answer (or reset's, for null), with `"ok": true` |
| `cancel` | `{"action": "cancel", "id": 1793491200123}` | gpu_queue_cancel's answer, with `"ok": true` |
| `limit` | `{"action": "limit", "usd_per_day": 20}` | the `spend` block of `status`, with `"ok": true` |
| `stop` | `{"action": "stop"}` | what it stopped, below |
| `stop_warm` | `{"action": "stop_warm", "gpu_type": "H100", "force": false}` | gpu_warm stop's answer, below |

**status.** `warm` lists every trusted pool it read, cold ones included, with the fields
`gpu_warm status` returns for it (`gpu_type`, `warm`, `runners`, `running_inputs`, `backlog`,
`keep_warm_s`, `window_s`, `applied_window_s`, `window_source`, `default_window_s`,
`modal_window_s`, `idle_tail_usd`, `idle_tail_text`, ...). The pools read are the GPU types the
catalog offers a page and the server's default, and a pool whose read failed or took more than
10 s is left out (the router logs why), so the page can tell a cold pool from one it knows nothing
about. `queue` holds the GPU queue rows of every page, in `gpu_queue`'s shape
(`id`, `actor`, `tool`, `state`, `items`, `waiting_ms`, `running_ms`, `age_ms`, `agent`,
`submission_id`, ...), where `mine` marks this browser's rows and `cancellable` every row a cancel
would stop now. `spend` is `{"usd_per_day", "usd_today", "resets_at", "usd_ceiling"}`, where
`usd_per_day` is the limit in force; on a KernelBox with no cap every value but `resets_at` is null.
`actions` names every action this KernelBox serves, so a page can show a control that an older
KernelBox lacks (`stop_warm`, say) as disabled. A pool stopped in the last 120 s carries
`stop_at`, the router's epoch of the stop, so the page can show it as stopping. It is the time of
the last stop, not a state: a container that warmed since for a run sent after the stop is up and
the pool still carries it.

**keep_warm.** It sets one pool's window through `gpu_warm set`'s own path
(`_modal_gpu_warm.py:gpu_warm_set`), so the window lasts until the next deploy of the GPU app.
`keep_warm_s` is a whole number of seconds from 0 to 600, the range a serve's `gpu_keep_warm_s`
takes, where 0 or 1 apply as Modal's 2 s floor. Null (or no `keep_warm_s`) puts the pool back on
the deploy's own window through `gpu_warm reset` (`_modal_gpu_warm.py:gpu_warm_reset`), which is
what the page's "default" choice sends, so the answer is reset's: `keep_warm_s` null, `window_s`
and `default_window_s` the deploy's window, and `window_source` "deploy default". Refusals: `gpu_type_not_offered` for a GPU
type this KernelBox's catalog does not offer a page, `keep_warm_out_of_range`, `budget` when the
longer window would keep a container up past what is left of the day's limit (see "The spend
cap"), and `unsupported` on a KernelBox whose GPU is not Modal's.

**cancel.** `id` is a row id from `status`'s `queue`. It cancels that row as its own page's
`gpu_queue_cancel` would, through the same code (`mcp/tools/gpu.py:cancel_row`): a waiting row leaves the
queue, a running one has its Modal call cancelled, and its caller or its `batch_result` gets
"Cancelled by its owner with gpu_queue_cancel before it finished", which KernelScope shows as
cancelled. A row that is not a page's, or that has gone, is refused as `unknown_id`.

**limit.** It sets the daily limit in force, from just above 0 up to the ceiling
(`KBOX_GPU_USD_CEILING`, or the installed `KBOX_GPU_USD_PER_DAY` when the install set no ceiling). The
install script's ceiling is 100 USD a day, and it refuses a higher one. The limit may be changed at any
time, including after it was reached.
It is kept in the Dict `kbox-gpu-spend` first, in the page controls record (the key `controls`,
beside the day's counts), and holds at once: the next GPU call that may pass it is refused.
Refusals: `limit_out_of_range` for 0, a negative number or one that is not finite, `above_ceiling`
past the ceiling, whose hint says a run of the install script sets the ceiling, at most 100 USD a day, `no_cap` on a
KernelBox with no cap, and `unavailable` when the Dict could not keep it (the limit before stays).

**Why the ceiling.** A key that outlives a compromised page can sign this route
from anywhere until it is revoked. Without a ceiling it could raise the limit as far as it liked
and spend that every day. With one, the most it can make the GPU cost is the ceiling the person
chose when they ran the install command, in their own terminal, which no page can touch. An
install from before the ceiling has none in its environment, so its ceiling is its installed
limit: a page there may lower the limit and raise it back, but never past what was installed.

**stop.** It stops everything of this KernelBox's that could still cost money, and answers within
about 40 s, well inside the 120 s Modal gives a request:

1. every page's queued and running GPU request is cancelled as `cancel` cancels one, through the
   same code (`mcp/tools/gpu.py:stop_row`), then every page's batch that has not finished (one
   between two GPU calls, or not yet in the queue);
2. every trusted pool the catalog offers a page, the server's default and any pool with a window
   in the page controls record has its window cut to Modal's 2 s floor (`gpu_warm set` 0, never a
   reset, whose deploy window may be long), each under that pool's window lock, so a window change
   already under way lands first and the cut after it;
3. step 1 runs again, for any request that finished preparing and entered the queue meanwhile;
4. it waits up to 5 s for everything it cancelled to leave.

Its answer says what it stopped, for example:

```json
{"ok": true, "keep_warm": [{"gpu_type": "H100", "was_s": 300}], "cancelled": 2,
 "not_stopped": [], "failed": [],
 "note": "Any GPU still up stops within about 40 s. One that was still waiting to start may still start later, and it then stops within about 40 s."}
```

`keep_warm` names each window it cut that the page controls record held above the floor, and how
long it was. `cancelled` counts the requests and batches it cancelled that have left. `not_stopped`
lists the rest by row id or batch `submission_id`: the rows whose running work cannot be stopped
part way, which end by themselves, and anything it cancelled that had not left after 5 s, such as
a run whose Modal call refused its cancel. `failed` names each pool whose window it could not cut,
or whose new window the Dict could not keep, as `{"gpu_type", "error"}`. `note` is a fixed
sentence the page can show. A container still up stops by itself once it has been idle for the
2 s floor and Modal's stop lag of about 35 s has passed. An input still waiting for a container,
such as a `gpu_warm boot`'s, is not taken back by Modal's cancel (a cancelled, queued L4 boot was seen
to run 8 to 31 minutes later), so a GPU may still start after the stop, and it then stops the same
way, because it reads the floor too. `status` shows such a pool with its `backlog` and `runners`,
so the page can say that it is waiting for Modal to find a free GPU. The windows stay at the floor
until a later `keep_warm` or `gpu_warm` sets or resets them. Each change the route makes (all but
`status`) runs to its end in its own task, even when the page leaves before the answer.

**stop_warm.** It ends one trusted pool's warm containers now, because each bills every second,
through `gpu_warm stop`'s own work (`mcp/pool_stop.py`), with no rate limit. `gpu_type` is one the
catalog offers a page, and `force` is true or false (absent: false). It writes the pool's stop time
beside its window record (`_modal_gpu_warm.py:gpu_warm_stop`). Each container of the pool reads it
within about 2 s and ends itself at once (a non-graceful `ContainerStop`, where an idle stop is
graceful and takes about 13 s), unless it took work sent after the stop. A container that takes an
input sent before the stop refuses it on its first line, in `cancel`'s words. The window and the
spend cap's records do not change.

- Without `force`, a busy pool changes nothing and answers `{"ok": false, "code": "pool_busy",
  "error", "hint", "running", "waiting"}`, so the page can ask for one confirm. A pool is busy
  while any call is on it: a GPU queue row of any caller (pages, and the trusted agents of a
  KernelBox that also serves `/mcp`), an unfinished trusted batch or CompileIQ campaign for that
  GPU, or an input Modal's counters show running on it or waiting for it. The pool's own warm-up
  (the empty input `gpu_warm boot` sent with its send time, which Modal still holds) is not
  counted, whichever caller's Start or capture sent it: every stop takes it back, so a Stop
  pressed right after a Start is not refused for the Start's own input. Such a stop pressed
  within 2 s of the Start first waits until 2 s have passed, then checks the pool and writes its
  stop time, so a container Modal still boots for the input refuses it and ends at once. It
  waits even when a warm container took the input already, because that container judges its own
  stop by the input's send time: it would count an input sent within 2 s of the stop as work
  sent after it and stay up for its window. A warm-up with no send time, which `gpu_warm boot`
  sends when this router has not confirmed the GPU app is of its own deploy (a KernelBox with no
  build of its own, or one whose build record Modal dropped), counts as waiting: the container
  it boots reads no stop time and stays up for its window. A Start pressed after the stop sends
  a new warm-up even while Modal still holds the one the stop took back, since that one warms
  nothing, but only while the KernelBox process that sent the old one still holds it and its read
  of the stop time and its poll of the old warm-up succeed. After a restart or a scale to zero of
  KernelBox, for a warm-up another KernelBox process sent, or when the read or the poll fails,
  the old one still counts as waiting, so the Start sends nothing.
- With `force`, which this KernelBox's own person may always send, it first cancels every call on
  the pool as `stop` cancels a page's, the person's own run in flight and the trusted agents'
  included, writes the stop time, sweeps again for what entered
  meanwhile, and waits up to 5 s for what it cancelled to leave. A cancelled call ends with
  "Cancelled before it finished: its GPU pool was stopped".

Its answer, for example:

```json
{"ok": true, "supported": true, "action": "stop", "gpu_type": "H100", "pool": "TrustedGpu",
 "stop_at": 1793491200.5, "was": {"runners": 1, "running_inputs": 0, "backlog": 0},
 "cancelled": 0, "not_stopped": [],
 "note": "Stopped. A run that Modal still held may start a GPU later, but it runs nothing and stops within seconds."}
```

`was` is the pool's state just before the stop, and `cancelled` and `not_stopped` mean what they
mean for `stop`. `note` is one short sentence, because KernelScope's GPU menu shows it under the warm
row. When `not_stopped` is not empty it says instead how many runs had not ended, for example
"Stopped, but 2 runs had not ended, and a GPU may stay up until they finish." A stop also cancels
each warm-up with no send time that this KernelBox process holds, as it cancels every call, but it
cannot refuse one: the container that took or takes it reads no stop time and stays up for its
keep-warm window. The answer then carries `undated_boots`, how many there were, and the note says
instead "Stopped, but an earlier warm-up may keep a GPU up for its keep-warm window." A warm
container ends within a few seconds. What a stop cannot do: Modal's cancel does not take back an
input still waiting for a container, so one may boot a container later, which refuses it and exits
within seconds, and bills those seconds. On an L4, a call spawned on a cold pool and cancelled
half a second later still answered `get(timeout=0)` with Modal's TimeoutError, which is how
KernelBox reads a warm-up as still queued, and Modal then ran it anyway about 4.5 s after the
cancel. In a test of the stop itself, Modal's stats showed no container 4.9 s after a stop of a
warm pool, and a container that Modal placed long after a stop, for an input sent 2.5 s before
it, refused the input 0.15 s after it started and exited at 2.3 s.
One case can run work twice: if Modal takes a container's hard stop but the reply is lost, the
container lets a run sent after the stop start, Modal ends the container, and Modal starts that run
again on another one. Only the trusted pool reads the stop time: the single-use containers read no
Modal Dict, and a call sent to a GPU app of an older deploy carries no send time to judge, so a
stop covers neither. A plain stop can also cut a run sent before it that neither this router's
rows nor Modal's stats showed yet, for example one sent by another router process during a deploy.
Other refusals: `gpu_type_not_offered`, `unsupported` on a KernelBox whose
GPU is not Modal's, and `stop_failed` when the stop time could not be written. An agent's
`gpu_warm` with `action: "stop"` is the same stop. There only a call of an admin's token that
names none of the token's sub-clients may send `force` (a token that does not keep sub-clients
apart ignores the `X-Kbox-Client` header, so every call of it may), and no limit holds such a
call. Any other caller's stops without `force` are limited to 3 per caller in 10 minutes.

Known limits of the warm-ups a KernelBox process holds:

- Capture renewals that warm containers took at once can hide an older warm-up Modal still holds
  from a plain stop's polls, which then answer `pool_busy`, and from a Start's polls after
  another KernelBox process's stop time, which then answer `check_failed`.
- Many warm-ups that stops took back and Modal still holds can keep every Start at
  `check_failed`.
- The page's confirm "Stop it and cut N runs?" can count warm-ups as runs.
- An exception that lands in one of three short windows of a Start can leave the pool's mark, so
  that every later Start of the pool answers `recent_boot` until KernelBox restarts, or a warm-up
  that no stop takes back.

## Threat model

A page that is taken over can use the person's GPU while it is open, up to the daily spend cap.
Through `/page/v1/gpu` it can also keep a GPU warm, cancel the person's runs and move the limit,
but never past the ceiling the install command set (see "Why the ceiling"), and every second a
window keeps a GPU warm counts toward that limit. There is no bearer token to steal, the private
key cannot be exported, and every request is signed for one KernelBox origin, one path and one
body. If the page holds a browser key, that is all it can do. If it holds a cell key, it can also add browser keys and revoke others while it is open;
the key list shows each key's class and who added it, and running the install cell again removes
every browser key (see "Taking it back").

A captured request signed for a boot id can run only once, on the one router process it was
signed for, whose nonce memory remembers it for as long as its time is accepted, whatever becomes
of its key. Every other process refuses it: a router restarted after scaling to zero, one
restarted again, one restarted on a wall clock that stepped back, and the other router of a
deploy overlap (about 60 s with two routers up). The boot id is inside the signed text, so it cannot be taken off a request to make it
pass as one from before boot ids. A key change made on one router of an overlap reaches the other
only at its next reload (within 5 s), and it can never be undone by the other (see "Where keys
live").

What stays open, each only within the request's 60 s window:

- A request signed without a boot id is checked as before: every request of a page from before
  boot ids, until it is reloaded, and the first request of a newer page on a link that has never
  heard a boot id (once per key). Such a request, signed for a time ahead of the router's clock,
  can be replayed once to each router that starts after it was accepted, and once to the other
  router of a deploy overlap. Refusing it would break every open tab from before boot ids until it
  is reloaded, and an installed router from before boot ids cannot refuse it at all.
- Within one router process, the nonce memory forgets a request 61 s after its signed time. A wall
  clock that then steps back by more than that brings the request back inside its window, and it
  is accepted again.

## The spend cap

`KBOX_GPU_USD_PER_DAY` caps the GPU spend of a UTC day at the catalog's prices
(`price_per_hour_usd`), until a page sets another limit (`/page/v1/gpu` limit, up to
`KBOX_GPU_USD_CEILING`). Each dispatch reserves its worst case before it starts, which is its
deadline plus its container's idle tail (the pool's window in force plus Modal's stop lag of
35 s), and when it ends the day takes what it really used, with the window in force then, past the
reservation too, so dispatches admitted together cannot pass the cap and an overrun refuses the
next one. It counts Modal's GPU only; a local GPU costs nothing per call. A dispatch that starts
inside its warm pool's tail already counted pays only past it. A trusted `gpu_warm` boot is
counted as a tail from when its input goes out.

A keep-warm window counts toward the cap, because the idle time it keeps a container up is billed
GPU time, so a person may keep a GPU warm and stay under their cap. Each trusted pool's window in
force is kept in the page controls record beside the limit, and a router reads that record with
the day's counts, every 2 s at most, so a restarted router counts a window an earlier one set.
Each window is stamped with when it was set, and one set before the GPU app's last deploy counts
no longer, because that deploy put the pool back on the deploy's window, the rule `gpu_warm
status` follows too (`_modal_gpu_warm.py:gpu_app_ready_at`). A pool with no window in the record
counts the deploy's.

Lengthening a window takes the idle cost it adds from the day at once, refused with `budget` when
it does not fit: the added seconds, times the pool's price, times the pool's idle containers (up,
with no input running), because each of them stays up that much longer (`spend.py:charged_window`).
The record is written first and the window applied after, and a change that fails gives its charge
back and puts the record back. A dispatch admitted or running when the window grows pays the
longer tail when it ends, past its reservation, so the cap can be passed by at most one window per
dispatch in flight, which is the same bound as a run that overruns its deadline. A shorter window
gives nothing back, which can only count too much. Under a cap, every window change of a pool (from
the page, `gpu_warm set` or `reset`, or a run's `keep_warm_s`) and a stop's cut runs under one lock
per pool and to its end, even when its caller leaves, so two changes never interleave inside one
router.

During a deploy's overlap of about 60 s, when two routers are up, a second router may count up to
one window per pool too little until it reads the record, and a stop reaches only the runs of the
router that took it. Past the cap a GPU call is refused with code `budget`: "Today's GPU spend limit (5 USD) is
reached. It resets at 00:00 UTC". The day's count lives in the Dict `kbox-gpu-spend` on Modal, and
in `<task store>/gpu-spend/` on a local server, which keeps its own key across restarts: after a
restart it goes on from what it spent, and what it held in reservations, which ended with it,
holds nothing. It counts the GPU only, not the router's CPU or memory.
