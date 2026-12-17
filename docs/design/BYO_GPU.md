# Your own Modal GPU: a page's GPU work on the person's own KernelBox

Status: built. A person on a personal backend, or an admin of any other serve, can run a page's GPU work on a
KernelBox deployed in their own Modal account instead of on the serve's GPU. Modal bills them directly, the serve's
GPU limits and queue never apply, and the serve never holds the person's Modal token, a bearer token for their
KernelBox, or even their KernelBox's address. The person's browser tab is the only thing that can call that
KernelBox, and the serve hands the tab each KernelBox call that the tab's GPU ops make. The install script that
deploys the KernelBox is missing from this tree (section 4), so setup answers `no_cell` until it is restored. An
install turns the whole feature off with `KSCOPE_OWN_GPU=off`.

The code is in four places. The serve's side is `studio/kernelscope/src/lineinfo_split/serve/own_gpu.py` (the
stamp, the stream, the answer route and the page worker's relay), `serve/kbox_link.py` (the install script and
bundle routes), `serve/lanes.py` (the `#page` side lane) and `serve/people.py` (the personal front's longer wait
for a stamped stream). The page worker's transport is `core/rsi_core/_mcp_relay.py`, and the relayed tool list
is `studio/kernelscope/src/lineinfo_split/kbox_policy.py:RELAYED_TOOLS`. The page's side is
`studio/kernelscope/webui/kboxlink.js` (setup, signing, relayed calls, the person's GPU controls), `kssession.js`
(the GPU choice) and `boundary.js` (the GPU chip). KernelBox's side is
`studio/kernelbox/python/kernelbox/mcp/page_link.py` (the signed `/page/v1/*` routes), `mcp/spend.py` (the daily
spend limit and its ceiling) and `studio/kernelbox/python/kernelbox/page_bundle.py` (the bundle the script
deploys). [OWN_GPU.md](../../studio/kernelscope/docs/OWN_GPU.md) describes the serve's side in more detail.

## 1. Why setup needs one local command

Every path to a deployed KernelBox runs Modal's Python client somewhere the person controls, so nothing that runs
only in the browser can set one up. Modal deploys with `modal deploy` or `app.deploy()`
([Managing deployments](https://modal.com/docs/guide/managing-deployments)), its JavaScript SDK runs only on a
server and cannot define Functions ([JS and Go SDKs](https://modal.com/docs/guide/sdk-javascript-go)), and its
Notebooks are gone ([Sunsetting Modal Notebooks](https://modal.com/changelog/sunsetting-modal-notebooks)). So the
page offers one script that the person runs with `uv run kbox_install.py`, which brings its own Python and Modal
client and logs in through Modal's own browser page.

## 2. Trust model

**The Modal token never touches the serve.** It stays in the Modal client's config on the person's computer. The
script deploys from there into the person's own workspace, and the KernelBox it deploys is page-only
(`KBOX_PAGE_ONLY=1`), which answers only `/page/v1/*`, so it has no MCP route a token could open.

**No bearer token in the browser.** The tab makes an ECDSA P-256 key with WebCrypto (`extractable: false`) and
keeps it, with the KernelBox's origin, only in IndexedDB, never in a cookie. It swaps a one-time code for a place
on the KernelBox's key list (`POST /page/v1/link`) and then signs every request over the method, the KernelBox
origin, the path, the key id, the time, a nonce, the body's digest and the boot id of the router process it signs
for. KernelBox checks the page's Origin against `KBOX_PAGE_ORIGINS`, the time against a 60 s window
(`page_link.py:WINDOW_S`), the nonce against those that router process remembers, and the signature, before any
tool runs. A `stale` refusal carries KernelBox's clock and boot id, and the tab signs again at most twice
(`kboxlink.js:MAX_RESIGNS`).

**The code never reaches the serve.** The script prints a code, `<host>/<code>`, and a link,
`<page>#kbox-link=<host>/<code>/<setup id>`. The code lives in the link's `#` part, which browsers never send, and
the page wipes it with `history.replaceState` before it sends anything. A code works once, within 300 s
(`page_link.py:CODE_TTL_S`). The door's sign-in page reads a sign-in code only from a fragment that is exactly
`#code=…` (`studio/cloud/_frontdoor_pages.py`), and carries any other fragment through sign-in to the page, so a
KernelBox link opened in a browser that is not signed in is never read as a sign-in code.

**Only the browser where setup started takes the link.** The page fills the script with this browser's waiting
setup id (`FILLED_FOR`), and the script returns it in the link. A tab takes a link only when it holds that id, so a
link opened elsewhere uses up no code and says "This link is for the browser where you started setup".

**Keys.** A key linked with the install script's code is a cell key, and a key linked with a code a cell key minted
(`/page/v1/code`) is a browser key that can revoke only itself. A page-only KernelBox mints no browser codes
(403 `forbidden`, "This KernelBox adds browsers only through the install command"), because a key a page mints
could outlive the page. So each browser runs the script once. A KernelBox holds at most 32 keys
(`MAX_KEYS`), and a cell code at that limit drops the keys used least recently instead of refusing. A key unused
for 30 days lapses (`KEY_IDLE_S`).

**What a stamped op can reach.** It runs in a page worker whose every KernelBox call goes through the relay, so it
never falls back to the serve's KernelBox or the people's. A call rides the stream of the request that made it,
the tab runs a call only when the line's rid is that request's own, and each answer part is checked against the
waiting call and the answering person.

**What a compromised page can do.** While it is open it can use the person's GPU up to their daily limit, keep it
warm, cancel their runs, move the limit up to the ceiling the install script set (`KBOX_GPU_USD_CEILING`, never
past it, `spend.py`), revoke keys, and see what the person's kernels compute. It cannot read the private key, and
it can reach only KernelBox's page tools (`page_link.py:PAGE_TOOLS`, within `PAGE_TOOL_ARGS`) and the
`/page/v1/gpu` controls. If a one-time code passes through a page while it is compromised, at setup or at a faked
"Connect again", that page can link a key of its own that outlives it, because KernelBox accepts any public key at
link time. Such a key shows in the dialog's list of connected browsers, and **Disconnect every other browser**
removes it. The ceiling is what keeps such a key from raising the limit without bound.

**What a hostile serve can do with the script.** The script is as trustworthy as the page that offers it, so a
hostile serve could offer one that runs anything with the person's Modal credentials. The script cannot defend
against being replaced.

## 3. The relay

**Where it is offered.** `own_gpu.py:relays` decides. A person's own backend behind the personal front relays
every request, because each one is that person's and lives in that person's own processes. Any other serve relays
only a signed human admin's (`KSCOPE_ADMINS`), and a page worker serves the person of its first op for its whole
life (`PageRelay.serves`). Anyone else is refused with 400 `page_gpu_unsupported`, and their status carries no
`serve_mode.own_gpu` block. That block (`status_block`) names the header, the answer route, the stampable ops,
`setup` (whether the install cell has a bundle to offer) and, on a serve pinned to one GPU type, `pinned`.

**The stamp and the stream.** The stampable ops are `own_gpu.py:OPS`: sassrun, project_run, bench_pair, profile,
ktime, trace and sass_trace. The tab sends such an op with `X-KScope-GPU-Job: <rid>` (16 random bytes in unpadded
base64url) and `Accept: application/x-ndjson`. A malformed rid is 400 `bad_gpu_job`, another op (CompileIQ
included, which is not in KernelBox's page tools) is 400 `page_gpu_op`, and a stamp without the stream is 400
`page_gpu_needs_stream`. Otherwise the reply is a 200 NDJSON stream of `{"running": true}`, `kbox_call` lines
(`{"id", "tool", "args", "timeout_s", "rid"}`), `{}` whenever nothing was written for 15 s (`HEARTBEAT_S`), the
result line and `{"end": true}`. A stamped op never becomes a pending run, because its stream stays open until the
result. The door streams `application/x-ndjson` as it arrives (`studio/cloud/_frontdoor_proxy.py`), and the
personal front gives a stamped stream up to 3,600 s in all (`people.py:HOP_TIMEOUT_S`, applied by `_BodyWait`)
rather than the 600 s of an ordinary reply. The stamp is recognised before the cpu-only refusal, so a cpu-only
serve, or one with no KernelBox configured, still runs a person's GPU work on their own GPU.

**The page worker.** A stamped op runs in the worker of its kernel's `#page` side lane
(`lanes.py:_PAGE_LANE_SUFFIX`, `_with_page_lane`) and also holds the lanes an unstamped op of its kind holds, so its
writes stay ordered with the kernel's edits and runs. That worker inherits one end of a socketpair as
`KBOX_MCP_RELAY_FD` (the value is `<fd>:<pid>`, so a child process reaches no KernelBox at all), and
`_mcp_relay.py:relay_call` sends every KernelBox call of the process over it, from helper threads too. The serve's
end, `own_gpu.py:PageRelay`, hands each call to the stamped op bound to that worker, or fails it at once with
`page_gpu_ended` when none is. Under the relay the worker's tool list is `RELAYED_TOOLS`, so runs take the
submit-and-poll path (`submit_cubin_batch`, `batch_status`, `batch_result`) rather than one blocking call.

**The 120 s cap.** Modal ends a web request after 150 s with a redirect
([Request timeouts](https://modal.com/docs/guide/webhook-timeouts)), which a CORS fetch cannot follow, and each
relayed call is one such request from the tab. So every relayed call waits at most 120 s
(`_mcp_relay.py:RELAY_MAX_CALL_S`, `own_gpu.py:MAX_CALL_TIMEOUT_S`, `kboxlink.js:CALL_MAX_S`). `PageJob.call_tool`
gives the tab a little less than that (the call's timeout less the smaller of 2 s and a fifth of it), so a
missing answer ends with a named code. `profile_cubin` is a single blocking call, so a
profile must finish within the cap.

**The answer route.** The tab posts each answer to `POST /api/gpu_relay/answer` in parts, with the call id in
`X-KScope-Call` and `X-KScope-Part: <k>/<n>` (n at most 24), and the body is part k of the answer text as raw
bytes. A part is at most 4 MiB, because the personal front refuses a body over 8 MiB (`validate.py:_MAX_BODY`), and
headers rather than a JSON body let the serve refuse an unknown or foreign call before it reads a byte.
`PageCalls.answer` keeps the parts in order and parses the text once when the last one arrives. The limits are
96 MiB for a whole answer, 64 KiB for an error answer and 1 MiB for a `submit_cubin_batch` answer. A second answer
is `already_answered`, an answer to another person's or an unknown call is `unknown_call`, an answer past the
limit is 413 `answer_too_large`, and a call that ended leaves a tombstone for 60 s past its deadline so a late
answer is `call_ended`. A part the person's request rate refused is sent again after its Retry-After, at most five
times (`kboxlink.js:TOO_FAST_TRIES`).

**Endings and cancels.** A call with no answer in time ends with `page_gpu_no_answer`. While a call waits, the
serve peeks the request's socket every second, and once the tab has gone that call and every later one of the op
end with `page_gpu_gone`, so a closed tab frees the op's lanes. Just before the result line, the serve sends a
`batch_cancel` for every run the op submitted and never collected. A stream that ends without its result line
leaves runs only the tab can reach, so the tab cancels the submissions it relayed and saw no result for, and on
`pagehide` it sends those cancels with `keepalive`, best effort. A relayed call is never made inside an item-store
write (`kbox_policy.py:_check_at_relay_send`, code `page_gpu_in_store_write`), because the person's other tabs would
wait on the store for as long as the call waits on the page.

## 4. Setup and the install script

`GET /api/kbox_link/cell` answers the install script's exact bytes, its sha256, and the script's and bundle's
paths on this serve, only to a signed-in person (otherwise 403 `sign_in_required`). It answers 503 `no_bundle`
without both `KSCOPE_KBOX_BUNDLE_DIR` and `KSCOPE_KBOX_BUNDLE_TOKEN_FILE`, and 503 `no_cell` when the script is not
readable. `GET /kbox/script/<token>/<sha256>/kbox_install.py` and `GET /kbox/bundle/<token>/<sha256>.tar.gz` serve
the script and the bundle with no login, under the serve's 64-hex-digit path secret (read from a mode-600 file and
compared in constant time), only while the bytes hash to the sha256 in the path. Bundles are at most 64 MiB, and
nothing under `/kbox/` is logged. `python -m kernelbox.page_bundle build --out DIR` writes the bundle directory: a
reproducible, content-addressed tar.gz of what KernelBox's deploy needs, with nothing of KernelScope and no
sass-isa, plus `current.json` naming the latest.

The serve reads the script from `studio/kernelbox/page_install/install_cell.py`
(`kbox_link.py:_cell_source`), and that file is not in this tree. What the rest of the code requires of it is this.
The page fills four settings lines, `FILLED_PAGE`, `FILLED_BUNDLE`, `FILLED_FOR` and `FILLED_USD_PER_DAY` (default
5 USD), so `uv run kbox_install.py` needs no arguments (`kboxlink.js:fillScript`). The script deploys a page-only
router (`KBOX_PAGE_ONLY=1`, with `KBOX_PAGE_ORIGINS` naming the page) and records the deploy under `deployed` in the
Modal Dict `kbox-page-link` (`kernelbox/modal_shared.py:page_only_record`). It mints the cell code and prints the
code and the link described in section 2. The daily limit and its ceiling become `KBOX_GPU_USD_PER_DAY` and
`KBOX_GPU_USD_CEILING`, and `page_link.py:check` refuses a limit above the ceiling.

## 5. The page

The GPU choice, "Included GPU" or "Your Modal GPU", is kept in localStorage (`kssession.js`, key `lps:run_on`), so
a reload with Your Modal GPU chosen holds the chip's "probing…" face until the link is read rather than showing the
Included GPU first. With Your Modal GPU on, `kssession.js` hands each op the serve relays to
`KboxLink.runStamped`, and a GPU op the serve does not relay is refused in the page, never sent to the Included GPU.
The chip reads "<GPU> · yours" (`boundary.js:ownFace`).

Choosing Your Modal GPU in a browser with no link opens the setup dialog, "Use your own Modal GPU", with three
steps: get the script (copy or download it, with the daily limit it carries), paste the code it printed, and
**Start a GPU**, which boots one GPU container (`gpu_warm` boot) and reports "is ready (started in N s)". Other tabs
of the page hear of a new link over a BroadcastChannel.

The popover's warm pools, keep-warm, queue, spend and daily limit come from KernelBox's signed `/page/v1/gpu`
route (`page_link.py:GPU_ACTIONS`: status, keep_warm, cancel, limit, stop, stop_warm), which only the page's own UI
calls, never a relayed call. **Limit and disconnect…** sets the limit (KernelBox refuses one past its ceiling with
"Your KernelBox allows at most N USD a day"), lists the linked browsers with **Revoke** and
**Disconnect every other browser**, and offers **Stop everything and disconnect**. That first stops everything on
the KernelBox that could still cost money, then cancels this tab's open runs, revokes this browser's key and
forgets it. It says only what the stop's reply says it did, with fixed time bounds ("Any GPU still up, or one
Modal starts late, stops within about 40 s", and up to 10 min for a keep-warm it could not turn off).

## 6. Errors

`kboxlink.js:errorRow` maps each failure code to plain words and buttons. The page never shows KernelBox's own
error text except a spend-limit refusal's, and drops even that when it names a `KBOX_` setting.

| Code | The page says | Buttons |
|---|---|---|
| `bad_code` | "This link was used already or is more than 5 minutes old." | Get the script again |
| `unreachable` | "Your KernelBox didn't answer. Modal may have stopped or removed it. If it keeps not answering, set it up again." | Try again, Get the script to set it up again |
| `bundle` | "Your KernelBox runs a different version from this page." | Get the script to update it |
| `unknown_key` | "This browser isn't connected any more." | Connect again, Use the Included GPU |
| `budget` | KernelBox's own words, or "Today's GPU spend limit (N USD) is reached. It resets at 00:00 UTC." | Change the limit, Get the script with a new limit |
| `storage` | "This browser can't keep the connection, for example in a private window." | Try again, Use the Included GPU |
| `answer_too_large` | "This run's results are larger than your GPU can send through this page (N MiB)." | Use the Included GPU |
| `wrong_browser` | "This link is for the browser where you started setup. Open it there, or paste it into that browser's dialog." | Copy the link |
| `busy`, `unavailable` | "Your KernelBox is busy for a moment." | Try again |
| `timeout` | "This step took longer than your KernelBox can answer in one request." | Use the Included GPU |
| `server_only` | "CompileIQ runs only on the Included GPU." (or "This step …") | Use the Included GPU |
| anything else | "Your KernelBox refused this step (code)." | none |

A KernelBox that refuses the page's origin sends no CORS headers, so that reads as `unreachable`. A `stale`
refusal that signing again does not cure also maps to `unreachable`.
