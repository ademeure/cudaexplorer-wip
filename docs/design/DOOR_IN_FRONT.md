# The front door: how it signs people in and fronts a serve

Status: built and in use. The door runs inside the Modal app, which starts it beside its serve, and it also runs
alone (`python3 frontdoor.py serve --config FILE`) in front of a KernelScope serve and an ISA viewer that something
else supervises, such as systemd units behind a TLS proxy. Either way it decides who each request is from, signs that
name in headers the serve trusts, and relays the request to the serve or the viewer on loopback.

The code is in `studio/cloud/`. `frontdoor.py` is the module's face: it defines the `Door` request handler and
re-exports every name of the `_frontdoor_*` modules beside it, so callers and tests use `frontdoor.NAME`. The parts
live in `_frontdoor_consts.py` (paths, limits, header lists, the config schema), `_frontdoor_auth.py` (routing,
sessions, sign-in, the gate), `_frontdoor_tokens.py` (`Tokens`, which mints and checks every signed value),
`_frontdoor_proxy.py` (the relay and its memory rooms), `_frontdoor_http.py` (the backend connection and `Hooks`,
what a supervisor plugs in) and `_frontdoor_server.py` (`make_server`, `standalone_server`, `load_config` and the
standalone CLI, `main`). The person registry is `door_people.py`, and `door_peer.py` says which user owns the other
end of a loopback socket. The serve's side of the contract is
`studio/kernelscope/src/lineinfo_split/serve/principal.py:resolve_actor`.

## 1. Why a door

A KernelScope serve names its caller from the transport, never from the body, and every per-person thing it keeps
hangs off that name: the fair key at the capacity slots, the KernelBox sub-client, stars and undo lists
(`marks.py:position` is per actor), the admin role, and under personal retention the workspace. A proxy that checks
one shared login and signs everyone as the same user makes all of its users one principal. The door instead keeps a
registry of people (`door_people.py`), gives each an id of `p` and 12 base-32 letters (`PERSON_ID_RE`), and signs each
person as `guest-<id>`, which the serve reads as `human:guest-<id>`. Putting people in the door, and not in a gateway
or the serve, keeps one person registry for the whole install.

Sign-up invites are covered in [INVITE_LINKS.md](INVITE_LINKS.md), and the seats that bound how many people work at
once (`door_room.py`) in [DOOR_SEATS.md](DOOR_SEATS.md). What a person's own serve may do under personal retention is
in [PERSONAL_JAIL.md](PERSONAL_JAIL.md), and public share links, which the serve and its people front answer, in
[SHARE_LINKS.md](SHARE_LINKS.md).

## 2. Who a request is from

`Door._who` decides, from headers alone, in this order:

| Caller | How the door knows | What the serve receives |
|---|---|---|
| the owner | the owner token as `Authorization: Bearer`, or a valid owner `kg_session` cookie | a signed `X-KScope-Actor: <owner_actor>` |
| a person | a `kg_session` person cookie whose person is still in the registry and not suspended | a signed `X-KScope-Actor: guest-<id>` |
| an agent | a Bearer token listed under `agents` in the door's tokens | the `Authorization` header as sent, for the serve to resolve |
| a visitor | no sign-in, on a door that shows this browser its preview | a signed `X-KScope-Visitor` network tag on the few guest requests it relays |
| a KernelBox bundle fetch | `GET /lineinfo/kbox/bundle/<token>/<sha256>.tar.gz` (or the install script's path) with the right 64-hex bundle token | nothing, the request goes unsigned |

Anyone else is refused before the door reads a body. A page load goes to `/` when the door shows a public preview
and the path is not one of the protected ones (`_frontdoor_auth.py:_protected_page`), and otherwise to
`/_kg/login?next=<path>`. Any other request gets a 401 with `WWW-Authenticate: Bearer`.

The owner gets a cookie by signing in at `/_kg/login` with the owner token, with a one-time owner code (the
`owner-link` command prints one, good once within `CODE_MAX_S`, 600 s), or with a username and password set on the
account page. A person gets theirs from an invite's join page or a sign-in code. Cookie values are
`<exp>.<subject>.<mac>`, and a person's subject is `<pid>-<signed_in>` (`Tokens.mint_person`). The owner's cookie is
`SameSite=Strict`. A person's is `SameSite=Lax`, so a link to the studio from a chat or a mail opens it signed in,
while a cross-site POST still carries no cookie. Both are `HttpOnly; Secure; Path=/`.

A session lasts `SESSION_S` (14 days) and slides: once past half its life, any request re-issues it. A person's
sliding stops at `PERSON_MAX_S` (14 days) after the sign-in their cookie carries, and the owner then sends a new link.
The owner's has no such cap. Signing out records the session's digest in `signed_out.json` beside the registry, kept
for as long as any cookie of that session could still be valid and `SIGNED_OUT_MARGIN_S` (1 hour) more, because the
door keeps no table of live sessions.

Three keys sign these values (`Tokens`). Sessions use a key derived from both the owner token and the door's own
`session.key` (32 random bytes, mode 600, beside the registry, `door_people.SESSION_KEY_FILE`), so whoever holds the
owner token alone cannot forge a person's cookie, and a new owner token still ends every session. Sign-up invites are
signed with a key derived from the owner token alone (`Tokens.signup_key`), so links already sent survive a restart.
One-time sign-in codes and sign-up claims use `code_key`, drawn at each start, so an unused code dies with the
process and can never be replayed after a restart.

A request that changes something with a cookie must come from the door's own origin: `Sec-Fetch-Site` of `cross-site`
or `same-site` is refused, and so is an `Origin` other than `https://<Host>` (or `http://` for a loopback host name)
(`_foreign_origin`). The owner's API under `/_kg/api/` also wants the console's CSRF token in `X-KG-CSRF` when it is
called with a cookie. CORS headers go only on answers of `/_kg/api/`, which a caller on another origin can use only
with the Bearer token. A request that repeats `Host`, `Origin`,
`X-KG-CSRF`, `Authorization` or `Cookie` is answered 400, because a proxy in front and the door could read two copies
differently. A wrong owner token is counted per network (`_token_try`), and too many get a 429 with
`Retry-After: 600`.

## 3. The headers the door signs and the serve trusts

Before relaying, the door drops every client copy of the headers in `_frontdoor_consts.py:_DROP`: the hop-by-hop
headers, `Host`, `Authorization`, `Cookie`, `Expect`, the `X-Forwarded-*` headers, every `X-KScope-Actor*`,
`X-KScope-Seen*` and `X-KScope-Visitor*`, `X-KScope-Busy`, `X-KScope-Temporary`, and the door's own words to a gateway
(`X-KG-Account`, `X-KG-Close`, `X-KG-Edge-Relay`). So nothing a client writes can name it to the serve. Dropping
`Upgrade` also means the door carries no websockets.

It then adds, for a request to the KernelScope serve (`_frontdoor_proxy.py:_relay`):

- `X-KScope-Actor`, `X-KScope-Actor-Ts` and `X-KScope-Actor-Sig`, the HMAC-SHA256 of `"<ts>\n<user>"` under the
  door's `actor_key`. The user is `owner_actor` for the owner and `guest-<id>` for a person. The serve checks it with
  `KSCOPE_ACTOR_KEY` and takes it only within `_ACTOR_SIG_WINDOW_S` (300 s), long enough for one hop and clock skew
  and short enough that a leaked header set expires. A valid signature makes `human:<user>`, except that a signed
  `local` becomes `human:gateway:local`, never the loopback human. A bad or missing signature beside an
  `X-KScope-Actor` makes `unknown`.
- For a person on a door with a registry, `X-KScope-Seen` and `X-KScope-Seen-Sig`: tags of the person's network and
  browser, each an HMAC under `seen.key`, which only the door holds, so the serve can link likely accounts
  (`serve/likely.py`) without ever learning an address (`door_seen.py`). The signature covers the timestamp, the user
  and the tags.
- For a visitor's guest request, `X-KScope-Visitor` with its timestamp and an HMAC of `"visitor\n<ts>\n<tag>"`.
  `resolve_actor` never reads these, so they make nobody a person. The serve's guest relay reads them.
- For a temporary account, `X-KScope-Temporary: 1`, and `X-KScope-Busy: 1` while the box is busy (`door_load.py`).
  Both only take rights away, which is why a client's own copies are dropped but a client gains nothing by sending
  them.
- `X-Forwarded-Proto` (the config's `forwarded_proto`, `https` by default, because TLS ends in front of the door),
  `X-Forwarded-Prefix` (`/lineinfo` or `/isa`), `Host` set to the backend, and `Connection: close`. One request per
  backend connection means a backend that answers before reading a body never reads that body as a second request
  that the door did not check or sign.

The ISA viewer gets none of the identity headers, because it keys nothing by person. On the way back the door drops
the backend's `Set-Cookie`, among the headers in `_DROP_RESPONSE`, so no backend can set a cookie on the door's origin.

The actor key is a signing key for every name the serve accepts, so give each door a key no other signer holds. A
gateway that also signs `X-KScope-Actor` with the same key could sign any person.

## 4. Routes

| Path | What answers |
|---|---|
| `/_kg/...` | the door itself: sign-in (`/_kg/login`), join (`/_kg/join`), account (`/_kg/account`), sign-out, the owner's console (`/_kg/console`) and API (`/_kg/api/`), the gate, the seats' line |
| `/lineinfo/...` | the KernelScope serve, with the prefix taken off |
| `/isa/...` | the ISA viewer, with the prefix taken off |
| `/mcp` | the KernelScope serve's `/mcp`, signed like any other request |
| `/viewer/...` | a 308 to the same place under `/isa/`, the viewer's old path, before any sign-in |
| `/`, `/lineinfo`, `/isa` | a redirect to `/lineinfo/`, `/lineinfo/` and `/isa/` |
| anything else | 404 `NOT_HERE` |

A relayed HTML page that sends no `Content-Security-Policy` of its own gets a small script, `_frontdoor_tokens._shim`,
which prefixes the page's absolute `fetch` and `XMLHttpRequest` URLs with the mount, because the viewer calls `/api/`
from the root. A page with its own policy runs no inline script, so it gets none, and such pages use relative URLs.

`GET /_kg/gate` exists for a proxy in front that has its own login. It answers 204 with `X-KG-Account` (`guest-<id>`
or `owner`) when the request's cookie signs someone in, and 401 otherwise, with `X-KG-Preview: 1` when the door would
show that request its preview. A gateway can then let a person's cookie stand in for its own login on the door's
paths. `X-KG-Close` on a door answer asks such a gateway to end the client's connection too.

## 5. How the door relays

The door reads a request body whole before it sends it on, and only in one framing: a single `Content-Length` of
plain digits, at most `MAX_BODY` (64 MiB). A `Transfer-Encoding` is refused 400 ("chunked request bodies are not
accepted"), and a larger or malformed length 413 or 400, each closing the connection. A client that sent
`Expect: 100-continue` is told to go on only when the door means to read the body.

For the answer, the door waits up to `BACKEND_TIMEOUT_S` (3,600 s) per read, because a ktime or a trace can run for
many minutes. A backend that is still starting gets `BACKEND_START_WAIT_S` (60 s), after which the client gets a 503
that says to retry. A backend that fails before the client has had a head gets a 502 naming the failure.

While it waits for the answer, the door also watches its own client (`_BackendConnection`, `_BackendSocket`). When the
client closes its connection, or only its sending half, the door closes the backend connection at once, writes
nothing more and frees the thread. The backend sees its client leave, so the serve's checks for a client that left
now apply to the door's clients: a request still waiting for its turn may be dropped and never run. A request the
backend is already running runs on. Only the wait for the answer is watched, not the wait for a starting backend or
the sending of a large body.

Two kinds of answer are relayed as they arrive: event streams and NDJSON (by `Content-Type`), and the serve's file
routes (`/data/`, `/api/store_export`, `/api/h5_raw`). Such an answer keeps the backend's `Content-Length` when it had
one, and otherwise goes to an HTTP/1.1 client in chunks, each written whole as it arrives, so the client has every
event the backend has sent while the backend pauses. The last chunk goes only once the backend's answer ended whole,
so a client sees a cut answer as cut. An HTTP/1.0 client gets it ended by the close.

Every other answer is read to its end before its first byte goes out, so the backend is done with it however slowly
the client reads. A textual answer (`text/*`, JSON or JavaScript) of at least 1,024 bytes that the backend did not
encode is gzipped at level 5 for a client whose `Accept-Encoding` fields, read together, take gzip, and sent plain to
any other client, never with a 406. An answer the door would gzip says `Vary: Accept-Encoding` in either coding. One
over `_GZIP_WHOLE_MAX` (1 MiB) is compressed as it is read, so the door never holds a long answer whole beside its
copy. The backend receives all of the client's `Accept-Encoding` fields joined into one, so a backend that encodes
its own answer reads the same codings the door does.

A door alone checks, before it sends anything, that the program at the other end of its loopback connection belongs
to `backend_uid` (`_UidCheckedHooks`, `door_peer.peer_uid`, which reads `/proc/net/tcp` and `tcp6`). The default is the
door's own user. This matters because the serve and viewer run apart from the door on fixed ports, so while one is
down another user's program could take its port and would be sent signed requests. When the check fails the request
is not sent, and the client gets a 502 saying the program on the port is not the backend's. On a system whose socket
tables the door cannot read, every request fails that way, so the standalone door needs Linux's `/proc`.

## 6. Limits

Connections. The door holds at most `DOOR_MAX_CONNECTIONS` (512) connections in all. One more is closed at accept,
before any answer, and a log line says so at most once a minute (`_Server._closed_at_accept`). An idle connection keeps
its place until the handler's timeout of 300 s. There is no cap per address, because behind a proxy every client
comes from loopback. So put a proxy with per-address caps in front of a public door, and keep its own total below
512 so that its cap is reached first and the door keeps room for loopback callers such as its own CLI.

Request bodies. Bodies over `BODY_ROOM_FREE` (256 KiB) count in a room of `BODY_ROOM` (256 MiB) by the bytes of them
that have arrived, so a body that is only declared, or that comes slowly, holds no more than it has sent
(`_frontdoor_proxy.py:BodyRoom`, `Door._read_counted`). Each sender also has a share: a person's requests to KernelScope
get `BODY_ROOM_PER_PERSON` (16 MiB), which matches what the people front behind the door holds per person
(`serve/people.py:HELD_BYTES_PER_PERSON`), and any other sender, such as a person's upload to the ISA viewer or a
guest of a door with no registry, gets `BODY_ROOM_PER_SENDER` (64 MiB). The owner and the owner's agents have no share
of their own, only the room. A body larger than its sender's share gets a 413. One whose length does not fit beside
what has arrived of the others gets a 503 `bodies_busy` with `Retry-After: 5`, at once and unread, or partway when a
later piece finds no room. A counted body from anyone but the owner and the owner's agents must also arrive whole
within `BODY_GRACE_S` (60 s) plus a second for each `BODY_MIN_RATE` (256 KiB) of it, about 1.7 Mbit/s, or it gets a
408 `body_too_slow`, so a sender who stalls holds its room for a bounded time.

After any answer to a request whose body it left unread, the door takes in and drops what the client still sends of
that body before it closes (`Door.finish`), for at most `UNREAD_DRAIN_S` (10 s) and never waiting longer than
`UNREAD_IDLE_S` (1 s) for bytes. A connection closed over unread bytes is reset, and the client, or a proxy in front,
then often loses the answer.

Answers. What the door holds of answers counts in a second room with the same numbers and shares (`Door.answer_room`),
so a door busy sending answers never refuses an upload. An answer whose next piece finds no room is not refused: it
goes out at once from what the door holds and then as it comes, with `Connection: close`, like a stream. The one
exception is a page the door must rewrite whole (one that gets the shim), which gets a 503 `answers_busy`. No page of
ours comes near 256 KiB, so in practice none is counted.

## 7. Running the door alone

`python3 frontdoor.py serve --config FILE` binds the IPv4 loopback address only
(`standalone_server` hard-codes it), so TLS, any public address and the per-address caps belong to a proxy in front.
FILE is one JSON object whose `schema` is the constant `DOOR_SCHEMA`, with the keys in `DOOR_KEYS`. These are required (`DOOR_NEEDS`):

| Key | Meaning |
|---|---|
| `port`, `serve_port`, `viewer_port` | the door's port and its two backends' loopback ports, three different ports |
| `state_dir` | the person registry's private directory, with `session.key`, `seen.key` and the door's other files |
| `owner` | the owner token, at least 24 printable ASCII characters |
| `actor_key` | the key the serve checks as `KSCOPE_ACTOR_KEY`, at least 16 printable ASCII characters |

The optional keys are `owner_actor`, `backend_uid`, `bundle_token_file` (a private file of 64 lowercase hex digits),
`forwarded_proto`, `forwarded_for` (true only when a proxy on the same machine writes `X-Forwarded-For`, which the
door then reads for a person's network tag), the sign-up limits, `signup_free_gib`, `max_people`,
`max_people_per_day`, `seats` and the seat times. `load_config` refuses the start, naming what is wrong and never
echoing a secret, for an unknown key, a wrong type, a shared port, a short token or key, one with a space or line
break, or a config file that is not a regular file of this user's or that anyone else may read (mode 600 is
expected). A standalone door lists no agent tokens,
so agents reach its serve by other means (section 8).

The CLI's other commands talk to the running door with the owner token (`_call`), and send nothing until
`peer_uid` shows that the door's port belongs to the command's own user, so a program that took the port while the
door was stopped gets no credential (`PortNotOurs`):

- `invite` prints a sign-up link (`--uses`, `--days` from 1 to 7, `--label`, and `--base` for the door's public
  address), and `owner-link` prints a one-time owner sign-in link.
- `check` invites two people, labelled `door check <nonce> <n>`, signs them in, and proves that the serve takes the
  door's signatures and keeps the two apart. On a shared serve each person stars the newest state of a kernel and
  must see their own star and not the other's, and the owner neither. With `--personal`, for a serve with personal
  retention, the serve's own status must name each person's workspace and the owner as the root, and neither person
  may list or read the owner's kernel, waiting up to `PERSONAL_WAIT_S` (120 s) for the starting kernels. Every read
  that is not a well-formed 200 fails it. It cleans up its stars and people, prints one JSON line and exits 0 only
  when everything held. A wrong actor key shows at once, because the serve's activity feed then answers
  `for_you: false`.
- `forget --made FILE` forgets the people of checks that were stopped before their cleanup, each only when both the
  id in FILE and the check's exact label match, so a stale file never forgets anyone else. `people` lists the
  registry's ids with only whether a check made each, and never prints a label, because a label is the owner's note
  of who someone is.

Restarting the door keeps every session, because `session.key` and the owner token are unchanged. Unused one-time
sign-in codes do not survive a restart.

## 8. Decisions that explain the code

- **The owner is signed as `owner_actor`.** It defaults to `owner` (`OWNER_SUBJECT`). The serve keeps bookmarks and
  undo lists per principal, so an install whose owner already used the serve under another signed name sets
  `owner_actor` to that name and keeps them. `owner_actor_problem` refuses a name that is not 1 to 64 plain
  characters, or that begins with `guest-`, which names a person, or is `local`, `public` or `session`, which the
  serve reads as someone other than the owner.
- **People are never admins.** `KSCOPE_ADMINS` should name the owner alone. On a shared serve the admin role decides
  the fair weight and whether the own-GPU relay runs for a caller (`serve/own_gpu.py:relays`), so invited people do
  not get the relay there. Under personal retention every admin lands in the root workspace with the owner's kernels
  (`serve/people.py:target`), so making a person an admin would show them everything.
- **The door works under either retention policy.** On a shared serve every person sees every kernel, and what the
  serve keeps per person is the principal (fair key, KernelBox sub-client) and their own stars and undo lists. Under
  personal retention each person has a workspace of their own, and the serve refuses a caller it cannot name, so every
  agent needs a token with an owner before a serve switches.
- **Agents go round the door, or come with a token.** An agent on the serve's own machine calls the serve's `/mcp` on
  loopback and is named by its own bearer token (`KSCOPE_ACTOR_TOKENS_JSON`), so the door does not need to know it.
  The Modal app gives its agents' tokens to both the door (`KG_STUDIO_TOKENS_JSON`) and the serve. A remote agent
  should reach the door's `/mcp` with a listed token, not with a person's cookie.
- **Bodies are read whole and bounded, not streamed.** Reading a body whole lets the door refuse it unread, check its
  length once, and send the backend exactly what it checked. The rooms in section 6 are the price, and their numbers
  match the people front's so a person meets the same limits at the door as behind it.
- **One request per backend connection.** It costs a loopback connect per request, and in exchange no backend can
  read leftover bytes as an unsigned second request.
