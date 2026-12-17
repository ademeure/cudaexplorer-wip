# gateway — authenticated TLS access to the local web UIs

The repo's web UIs (`sass-isa` viewer, kernelscope `lineinfo-split serve`) bind to
`127.0.0.1` by design. This gateway is a small reverse proxy, kg-edge in Rust
launched by `proxy.py` (below), that puts
them behind HTTP Basic authentication and TLS. Four layers apply. The last
two reduce scanner noise; they do not replace authentication:

1. **HTTP Basic auth** — a generated user/password, constant-time compared, with an address's wrong tries held
   past a few (after the connection caps below).
2. **TLS** — credentials and traffic are encrypted.
3. **Non-default port** — random high port, reducing routine scan noise.
4. **Unlisted path prefix** — everything outside `/<prefix>/` is an empty `404`,
   indistinguishable from a bare host. The bare root `/` is blank.

The backends stay bound to loopback, so the proxy is the *only* public surface. The gateway holds to its half of
that: it sends a backend, or the door's gate, nothing unless the connection ends on this machine, at a loopback
address or at the address the connection leaves from, as a connection to one of the machine's own addresses does.
The hop to a backend is plain HTTP and carries sign-in bodies, session cookies and the operator's signed identity, so
a backend on another machine gets the gateway's 502 ("it is not on this machine, so nothing was sent"), or for a
person's cookie the 503 of a door that did not answer, and the gateway's log says so once. Reach a backend that must
run elsewhere through an authenticated, encrypted tunnel that ends on 127.0.0.1, such as `ssh -L`, and name that
port. The check sees only where the gateway's own connection ends, so any forwarder listening on this machine passes
it, and whatever it forwards to is that forwarder's care. A backend in a container on this machine is reached the same way, published on 127.0.0.1.

> ⚠️ Some proxied endpoints execute code (`lineinfo /api/recompile` compiles
> CUDA, `/api/sassrun` runs kernels). Anyone with **both** the prefix and the
> credentials can run code on this machine — treat `gateway.env` like an SSH key.

## Use it

```bash
cd studio/gateway
./setup.sh            # once: generates gateway.env (secrets) + a self-signed cert
./start.sh            # starts the loopback backends + the public gateway
                      # prints your private https URL + login
./stop.sh             # stop the gateway   (./stop.sh --all also stops backends)
```

`setup.sh` autodetects the public IP; override with `./setup.sh <IP>`.
Regenerate secrets/URL any time with `./setup.sh --force`.

`gateway.env.example` only shows the file's shape, and its secret values are empty, so a copy of it does not
start and `setup.sh` over such a copy says to run `./setup.sh --force`. Older releases shipped that file with the
values filled in. If your `gateway.env` began as a copy of it, `proxy.py` (so `start.sh` and an installed gateway
too), `setup.sh` and `funnel.sh` print a warning that names the fields still holding those published values. The
gateway keeps starting meanwhile. Replace each named value with a new random one as `setup.sh` makes them, keeping
`GW_USER` unless it is named, then restart with `./stop.sh --all && ./start.sh`. `./setup.sh --force` also makes new values, but it
rewrites the whole file, your other settings and the login included.

`gateway.env` and `key.pem` should be files no other user can read or change. Each should be a regular file, not a
link, that is the gateway's own user's with no access for its group or others (mode 600, as `setup.sh` writes them),
or root's with read for its group alone (mode 640, the layout of a service install whose gateway runs in that group).
For any other, the gateway, and `proxy.py --check`, prints one `WARNING` line that names the file and the fixes
(`chmod 600`, or `chown root:<that group>` and `chmod 640`) and reads it anyway, so a running gateway keeps serving
after an update. `setup.sh` refuses to keep such a file, so a new install starts right. Fix the file, or run
`./setup.sh --force` for a new `gateway.env`, or remove `key.pem` and `cert.pem` and run `./setup.sh` again for a new
certificate. `setup.sh` takes the user who runs it for the gateway's own user, so run it as that user. A key kept
elsewhere and linked in, as certbot's `live/` folder does, gets the `WARNING` at every start, so copy it in at mode 600
when it renews. `cert.pem` is public and has no such rule.

For direct-IP use, the generated certificate is self-signed. Verify its
fingerprint out of band before accepting the browser warning; encryption without
certificate verification does not authenticate the server. Tailscale Funnel is
the preferred off-tailnet route because it supplies a publicly trusted
certificate. To see your URL/creds again: `grep GW_ gateway.env`.

`start.sh` validates the config/certificate before launching and records the
exact gateway PID under `logs/`; it fails if the TLS listener does not come up.
You can run the same non-binding validation directly with
`python3 proxy.py --check`.

## Configure which apps are exposed

Edit `GW_APPS` in `gateway.env` — a comma-separated `name[:host]:port` list
(host defaults to `127.0.0.1`, and must be this machine, as the top of this page says):

```
GW_APPS=viewer:8765,lineinfo:8321,myapp:5000
```

Each app is mounted at `/<prefix>/<name>/`. `viewer` and `lineinfo` also get
auto-started by `start.sh`; any other app you must start yourself on its
loopback port. Apps whose assets use **relative** paths work as-is; the proxy
injects a small shim so their absolute `/api/...` calls stay inside the mount.
A page whose own Content-Security-Policy forbids inline scripts (KernelScope's)
gets no shim, because the browser would refuse it, and a page whose policy
allows them, such as the door's login page, gets it
(`proxy.py:_csp_forbids_inline_scripts`). Backend root-relative redirects are also rewritten into the mount. App names
are limited to letters, digits, `_` and `-`; ports must be in `1..65535`.

The one app served under another name is the ISA viewer: the app named `viewer` is served at `/<prefix>/isa/`
(`proxy.py:_MOUNTS`), so a `gateway.env` that names it needs no change, and no app may be named `isa`. Its
old path, `/<prefix>/viewer/...`, answers with a `308 Permanent Redirect` to the same path and query under
`/<prefix>/isa/`, after the same login as the viewer, and no backend sees it. A 308 keeps the method and the body,
so a bookmark, or a KernelScope page that kept an old `.../viewer/` base, keeps working, its POSTs (`decode_batch`,
`decode`) included, at the cost of one more round trip for each request. A body that the gateway would pass on (one
plain-digit `Content-Length` of at most `MAX_REQUEST_BODY`, and no `Transfer-Encoding`) is read before the 308, so
that connection stays open. Any other body (a `Transfer-Encoding`, two lengths, a length that is not plain digits or
one over `MAX_REQUEST_BODY`) stays unread, and that 308 closes the connection. The redirect says `Cache-Control:
no-store`, so no browser keeps it: a gateway put back to an older one answers `/viewer/` again at once, but a page
opened at `/isa/` in the meantime gets the 404 of an unknown path until it is opened at `/viewer/` again. The
`Location` is the prefix, `isa/` and the request's own path and query, so it always starts `/<prefix>/isa/` on the same
origin and never names another host or scheme (a browser resolves any dot segments in it, which keeps it on the same
origin). The gateway sends the 308 only when the path and query it parsed are printable ASCII, and answers any other
with the 404 of an unknown path. The landing page's card links to `isa/`.

The gateway holds at most `GW_MAX_CONNECTIONS` connections (64 by default) and at most
`GW_MAX_PER_ADDRESS` (16, or half of a smaller `GW_MAX_CONNECTIONS`) from one client address, so a client that never signs in cannot take
them all. Both are read from the environment. Loopback addresses have no per-address cap, because behind Tailscale
Funnel every client arrives from `127.0.0.1`, but the requests of a person a door signed in are counted by account
there too (see the door's section below). A new connection past either cap waits up to 2 seconds for a place,
before TLS. A connection that has waited a second or more for its client, in its TLS handshake or for its
next request, may be closed to make that place: one that has not served a request yet goes first, so silent sockets
and unused preconnects never outlast a signed-in person's idle connection, then the one idle longest. It is one of
the new connection's own address, or of an address that holds at least two more connections. A connection that is
sending a request or receiving an answer is never closed this way. At most `GW_MAX_CONNECTIONS` new connections wait
at once, and one past them is not kept waiting. A new connection that finds no place in time is closed at accept,
before TLS and with no HTTP answer, so a request that needs a new connection then gets no answer from the gateway at
all. The gateway counts those closes by the cap that made them
and prints a line to its log with the counts and the caps, never an address: at once for the
first close after a quiet minute, then at most one a minute while closes go on, and the last
counts when it stops (SIGTERM, as from systemd or `stop.sh`). At its start it prints the caps in force and its bind
to the same log, and a warning when `GW_MAX_CONNECTIONS` is under 8, because behind Funnel all accounts share that
one cap.

The gateway holds back wrong Basic logins by client address, in the shape and with the numbers of the door's count of
wrong passwords (`studio/cloud/door_logins.py` `NameTries`; `proxy.py:_BasicTries`, kg-edge's `state.rs`
`BasicTries`). From one address for one username the first three wrong passwords cost nothing. After the fourth, the
next try, right or wrong, waits 1 second, and each wrong try after a wait doubles it, up to 10 minutes. A right
password, or an hour with no wrong try, starts that over. One address gets at most 10 wrong tries in 10 minutes over
all usernames, the failed join's numbers below, so a new username does not start it over. A username takes at most 30
wrong tries in 10 minutes from the addresses that already had a wrong try on it in the last hour, since their last
right login on it. An address's first wrong try on a username is not among them, so that count holds back only the
addresses that keep failing on the name, and a new address still gets its first try (the door also counts first
tries, in a count of their own, which here would let other addresses hold the owner's new one). So an address with no
wrong try of its own is never held by other addresses' tries. kg-edge counts an IPv6 client here by its /48, as the
door does, so on IPv6 an address means a /48 here, and a /64 in kg-edge's other limits (below). A wrong password
that repeats the one its address last got wrong on the username, in the hour after that wrong try, gets its 401 but
counts in none of these, right logins in between included. So a tab still sending the password from before a change
counts once and does not hold the owner's new one, beside a tab that has it. Only a 128-bit tag of that last wrong
password is kept, an HMAC under a key each gateway makes at its start, in memory and in a table of its own. It is
never used an hour after the wrong try that set it, and it is deleted at the next Basic try from any address the
gateway counts, or sooner when its table drops it. Clients behind one address share its tag, as they share its counts. A right login is never tagged, and the
tag is never logged or written.
Each try is decided whole under one lock: its holds, then its password's compare, then a wrong try counted or a right
one starting its address over on the username. So tries sent at the same moment are held exactly as tries sent one after another, and
only wrong tries are counted. A right login is held only because of its own address's wrong tries: inside that
address's wait on the username, once the address has 10 wrong tries in 10 minutes, or when the address has failed on
the username in the last hour, since its last right login there, and the username has its 30. That last hold ends
when the address's own wrong try is forgotten, if that comes first. Both gateways do this arithmetic in integer
nanoseconds, but proxy.py's timestamps are floats from its monotonic clock. Once that clock passes about 2^22 s,
about 48 days of uptime, a difference of an hour or less, which every boundary here is, can be off by a nanosecond,
and by a few more as the clock grows, so a try within those nanoseconds of an exact tie or the exact hour can get a
Retry-After 1 s apart from kg-edge's, or be held by one gateway and not the other. A held try gets a 429 with
`Retry-After` (the seconds left, rounded to whole milliseconds, half up, and then up to whole seconds, at least 1),
`Cache-Control: no-store`, `Connection: close`, a line of plain text (a `HEAD` request gets the status and headers
without the body) and no challenge, so no browser prompt loops on it. It is answered before the password is
compared, and a held try is never compared, so the 429 says nothing about the password. It takes the place of the
answer its login would have got: a 401 or the door's sign-in redirect for a wrong login, and the signed-in answer
for a right one held by its own address's wrong tries. Where the gateway lets a request through without Basic, a
held try still goes that way: on a person's cookie, as a preview visitor on the door's paths, or for a public
KernelBox bundle, which gets the 429 only when the bundle can't be served.
No header a client sends names the address, because the gateway reads no `X-Forwarded-For` or other forwarding
header, and only a proxy that `GW_TRUSTED_PROXY` names may give its visitor's, in `X-KG-Client-IP` (below). The counts
live in memory, so a restart forgets them, and each of their two tables keeps at most 4096 keys, dropping the one used
longest ago, so tries spread in turn over more than 4096 addresses are never held. The log gets one line for the wrong
and the held tries, never with an address or a username, on the terms of the line about closes at accept above.

Behind Funnel or another forwarder on this box, every client reaches the gateway from 127.0.0.1 or ::1, which it
never counts (below), so the gateway applies no retry limit to Basic logins there. The limit then belongs in the
forwarder. A forwarder whose connections come from another address, such as the machine's public address, or
127.0.0.2 when `GW_BIND` is not a 127.x address, is counted as one address that all its clients share (below).
A proxy that `GW_TRUSTED_PROXY` names is the exception: kg-edge counts each of its wrong logins at the visitor's
address the proxy names, a loopback one included ("Behind a proxy that names each visitor" below).

The gateway holds a backend's answer whole only when it is 1 MiB or less, which is all it needs to give a page its
shim or to compress an answer. An answer that is longer, or that has no length and passes 1 MiB, or that is
NDJSON or an event stream, goes on to the client as it arrives and as the backend sent it, whatever its status and
type: chunked to an HTTP/1.1 client, with no shim and no compression. An answer with no length that the gateway
would neither rewrite nor compress (one that is encoded, or of a type that does not compress, and is not a page)
goes on at once. So no download or export can make the gateway hold it whole. A backend's 401 to a client that
signed in with Basic is still the marked 403 described below, streamed or not.

A request whose client closes its connection while the gateway waits for the backend's answer ends at once. So a tab
closed or reloaded on a long poll, an event stream or a slow operation gives its connection back then, though the
backend's next bytes may not come for as long as the hop's timeout of at least 30 minutes. The gateway closes
its connection to the backend and writes nothing more to the client. A client that shuts down only the sending half
of its TCP connection after its request is taken as gone too.

Authenticated request bodies are capped at 8 MiB (matching kernelscope's API
cap), ambiguous/chunked request framing is rejected, and gateway credentials,
cookies, and client-supplied forwarding headers are never sent to a backend
(the one exception is a self-host door, which gets its own cookie; see below).
Each request to a backend goes on a connection of its own and says
`Connection: close`, so a backend that answers without reading a body closes
the connection rather than read that body as a next request, one that none of
the gateway's rules checked and that carries the client's own `X-Forwarded-For`. The door does the same on its own hop to the serve, and closes a
client's connection whenever it answers without reading a declared body.

A backend's 401 reaches a client that signed in with Basic as a 403, with the
same body, no `WWW-Authenticate` and `X-Gw-Backend-Status: 401`. Chromium
forgets a saved Basic login as soon as a request that carried it gets any 401,
so passing a door's own 401 for a lapsed sign-in through would also cost the
owner the gateway's password, and the next page load would ask for both. A person's request, which carries no Basic login, gets the 401 as it
was.

The gateway tells KernelScope who is calling with a signed `X-KScope-Actor`
header (HMAC over the actor and a timestamp; the serve rejects it after 5
minutes, `serve/principal.py`). It signs only requests to the `lineinfo` app
from a client signed in with Basic. No other app gets the header, because one
that is not the operator's own could keep it and replay it to KernelScope
within those 5 minutes. The key is `GW_ACTOR_KEY` (else `GW_PASS`);
`start.sh` hands the same value to the KernelScope backend it launches as
`KSCOPE_ACTOR_KEY`. A backend started by hand without that key sees every
gateway caller as "unknown" (the gateway signs every Basic request it forwards
to lineinfo; a caller that bypasses it, on loopback or with a Bearer token,
follows `principal.py`'s other rules). Such a backend answers a page's POST,
or any request but a GET or a HEAD that carries an `Origin`, with 403
`origin_not_allowed`, because the gateway passes the browser's `Origin` on and
a serve with no key takes one only from its own names. On Linux, when the
gateway runs as another Unix account than that backend, the backend answers the
other forwarded requests 401 `not_this_account`, which the gateway shows as a
403 with `X-Gw-Backend-Status: 401`. Only a request with a token the backend
lists in `KSCOPE_ACTOR_TOKENS_JSON` and the KernelBox bundle's and install
script's GETs still pass. Giving the backend the key fixes both refusals;
listing the gateway's public name in its `KSCOPE_ALLOWED_HOSTS`
(`studio/kernelscope/docs/SETTINGS.md`) fixes only the `Origin` one.

The backend that `start.sh` launches (unless `GW_LINEINFO_PUBLIC=1`, as "A public KernelScope" below says) names no
local owner, and answers a request that the gateway did not sign
and no listed agent token names with a 401 (`KSCOPE_REQUIRE_PRINCIPAL=1`), because every account and process on
the machine, and any page a browser there opens, can reach loopback. The gateway's KernelBox bundle GET still
passes, and `start.sh` signs its own read of the serve's status. The serve's tools run sandboxed
(`KSCOPE_TOOL_SANDBOX=1`), so a compiler reads only the CUDA toolkit, the system's compiler folders and the
kernel's own tree (`studio/kernelscope/src/lineinfo_split/toolbox.py`); on a Linux kernel
without Landlock (before 5.13, or with Landlock turned off), or where the sandbox's launcher cannot be built or
proved (no `cc` or `gcc`, or a container that blocks its system calls), the serve then refuses to start and says
why in `logs/lineinfo.log`, and `export KSCOPE_TOOL_SANDBOX=0` before `start.sh` runs it without. Its one administrator is the gateway login. To make tokenless loopback requests the
box owner's, as releases before this one did, export `KSCOPE_LOCAL_ACTOR=human:local` and
`KSCOPE_ADMINS=<gateway login>,human:local` before running `start.sh`, and only on a machine where no untrusted
process of the serve's own account runs; `start.sh` then does not turn `KSCOPE_REQUIRE_PRINCIPAL` on, though a
`KSCOPE_REQUIRE_PRINCIPAL=1` exported in its environment still wins and answers even the owner's tokenless
requests with the 401. On Linux the serve
gives that name only to a program of its own Unix account, which it finds in `/proc/self/net/tcp` or `tcp6`, so a
request from another account stays "unknown". Off Linux (macOS) the serve reads no socket's owner, so any account's
request gets the name, and the serve warns at its start. A forwarder that runs as the serve's own account (`ssh -L`,
`socat`, an IDE's port forwarding) passes that name to whoever can reach the forwarded port, and so does a browser of
that account started with `--remote-debugging-port`, which any account on the computer can drive. A serve run as root
takes every root program for its own, root's relays included (WSL2's localhost relay and `docker-proxy`). The serve
then answers
such a request only
when it is made for `127.0.0.1`, `localhost`, `[::1]` or a name listed in `KSCOPE_ALLOWED_HOSTS`, and refuses one
other than a GET or a HEAD that a page at another name sends (`studio/kernelscope/docs/SETTINGS.md`); a script that
sends no `Origin` is answered. A serve that is already running keeps the settings it started with, and `./stop.sh`
alone leaves it up, so run `./stop.sh --all && ./start.sh` after a change. A local agent can instead send a Bearer
agent token, which the serve knows only when `KSCOPE_ACTOR_TOKENS_JSON` is exported before `start.sh`. An agent
never passes the gates kept for a human, such as Python launch plans.

A KernelScope serve started without the gateway (no `KSCOPE_ACTOR_KEY`) answers 401 `not_this_account` on Linux to
a caller on a loopback address that is not a program of its own Unix account, such as a browser started with
`sudo -u`, a proxy that a service account runs, or WSL2's localhost relay for a Windows browser, unless it sends a
listed agent token or asks for the KernelBox bundle or install script. The first way in for such an owner is to
start the serve as their own account. A browser cannot send a token, so for a browser that must stay another
account's, the gateway is the way in. Stop that serve first, because `start.sh` reuses a serve that this checkout
runs on the lineinfo port, key or not. Then run `./setup.sh` once and `./start.sh`, which in the default setup starts
a serve of its own with the key (with `GW_LINEINFO_DOOR=1` it starts none, as "A public KernelScope" below says). The
gateway listens on every address of the machine unless `GW_BIND` says otherwise, and `setup.sh` with no argument asks
a public service (`ifconfig.me`) for the machine's address. A `GW_BIND` exported in the environment that runs
`start.sh` wins over `gateway.env` (`proxy.py` and kg-edge read it first), so unset it or set it to 127.0.0.1 there
too. To keep it on this computer on a first run, with no
`gateway.env` yet, run `./setup.sh 127.0.0.1`, which names that address and asks no outside service, and add
`GW_BIND=127.0.0.1` to the `gateway.env` it writes. With a `gateway.env` already there, `setup.sh` keeps it and
ignores an address: add `GW_BIND=127.0.0.1` to it, which alone keeps the listener local, and for a local URL and a
certificate that names 127.0.0.1 also set `GW_PUBLIC_IP=127.0.0.1`, remove `cert.pem` and run `./setup.sh` again,
which then makes only a new certificate and key. A gateway that already runs takes the change at its next start
(`./stop.sh`, then `./start.sh`). A browser through the gateway is the signed user, never the local
owner, so Python launch plans, plan trust grants and `trust.local_python` stay closed to it; those need a browser of
the serve's own account (`studio/kernelscope/docs/SETTINGS.md`, "Who a tokenless loopback request is"). The serve
that `start.sh` starts requires a principal unless `KSCOPE_LOCAL_ACTOR` is exported or `GW_LINEINFO_PUBLIC=1`, so
on this route an agent,
of whatever account, needs a token listed in `KSCOPE_ACTOR_TOKENS_JSON` too, while the browser signs in through the
gateway.

### Behind a proxy that names each visitor: `GW_TRUSTED_PROXY`

`GW_TRUSTED_PROXY` in `gateway.env` names the reverse proxies in front of kg-edge that tell it each request's
visitor, such as an nginx on this machine that holds the public address and its certificate. It holds one or more
exact IP addresses, comma-separated, such as `127.0.0.2` or `127.0.0.2,::1`, and an IPv4 address written as IPv6
(`::ffff:127.0.0.2`) is taken as the IPv4 one. A hostname, a network such as `192.0.2.0/24`, a port, brackets, a
zone id, an empty item or anything else that is not an address makes kg-edge refuse to start, with one line that
names the setting, so `proxy.py --check` refuses it too. Unset or empty, kg-edge reads no visitor's address from any
header, as before. When it is set, the gateway's start lines say so.

A request whose connection comes from a listed address must carry exactly one `X-KG-Client-IP` field, holding one
IPv4 or IPv6 address with no port, brackets, zone id or list, as nginx sends it with
`proxy_set_header X-KG-Client-IP $remote_addr;`. kg-edge then counts the request at that address in every count by
address, wrong Basic logins and their retry limit included (above), and sends that address to the backend in
`X-Forwarded-For`. It always counts the address, a loopback one too, because the proxy is the forwarder here, and an
IPv6 address counts by its /48 or /64 as any client's does (below). kg-edge reads the field for each request, not
once for each connection, because a proxy sends many visitors' requests over one kept-alive connection. A request
from a listed address that the gateway has parsed, with no such field, with two of them, or with a value that is not
one address, gets a `400` that closes the connection before its login is looked at, so nothing is counted for it and
no backend sees it. Before that, a request head the gateway cannot parse gets the answer any client's would, such as
the `431` for one over the limits (below), and a head that never ends is closed with no answer. Neither is counted.

nginx passes a block's `proxy_set_header` lines down only to blocks that set none of their own. So a `location` with
any `proxy_set_header` line of its own drops the outer `X-KG-Client-IP` line and passes a client's own
`X-KG-Client-IP` on unchanged, which kg-edge would take as the visitor's address. Put that line in every `location`
that proxies to the gateway.

The connection caps (above) still count the proxy's own address, never its visitors': a 127.x or `::1` proxy has no
per-address cap, and a proxy at any other address shares one `GW_MAX_PER_ADDRESS` among all its visitors. From any
other address kg-edge ignores `X-KG-Client-IP` and counts the connection's own address, as without the setting. Both
gateways remove the field from every request before it reaches a backend, whoever sent it. Only kg-edge reads it,
so the Python gateway (`GW_EDGE=0`, LEGACY) refuses to start while `GW_TRUSTED_PROXY` is set.

Give the proxy an address of its own and name that address alone, for nginx `proxy_bind 127.0.0.2;` with
`GW_TRUSTED_PROXY=127.0.0.2`, rather than 127.0.0.1. Every request from a listed address must name a visitor, so with
127.0.0.1 listed, every request that reaches the gateway from this machine but not through the proxy gets the `400`.
That includes a release's check of the live gateway (which then fails and puts the
previous gateway back), an `ssh -L` tunnel and Funnel's front. With the proxy on 127.0.0.2 they still come from
127.0.0.1 and work as before. An address of its own also narrows what another program can do. Any program on this
machine can open a connection from a loopback address, so with the proxy on 127.0.0.1 any local program can name an
address and spend all of that address's counts: its wrong-login tries, failed joins, visitor requests, gate and
preview calls, seats and body budget. With the proxy on 127.0.0.2 only a program that binds 127.0.0.2 on purpose can,
and kg-edge cannot tell such a program from the proxy.

### The KernelBox bundle path: `GW_KBOX_BUNDLE_TOKEN_FILE`

A KernelScope page's "Use my Modal GPU" command downloads a KernelBox bundle from the user's own
computer, with no gateway credentials, at the KernelScope server's secret path
`/<prefix>/lineinfo/kbox/bundle/<token>/<sha256>.tar.gz` (under `lineinfo/lineinfo/` when
`GW_LINEINFO_DOOR=1`). `GW_KBOX_BUNDLE_TOKEN_FILE` in `gateway.env` names the file that holds the
token, the serve's own `KSCOPE_KBOX_BUNDLE_TOKEN_FILE` (a self-host install's is
`~/.config/cudaexplorer/kbox-bundle-token`). It must be a regular file of the gateway's user that
nobody else may read, holding 64 lowercase hex digits. Make one with
`umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > FILE`. A file that is
missing or wrong closes only this path: the gateway prints one line naming the setting and serves
its apps as usual. Only a GET of exactly that path, carrying no query, body or Basic credentials,
skips the Basic check, and it reaches the backend unsigned. A wrong token, the sha256 alone and
every other spelling need the credentials like any other path. So does the right token with a
digest the serve does not offer: any answer but a 200, a dead backend's included, reaches the
client as the same 401 an unknown path gets. Unset, no path passes. `start.sh` hands the same file
to the lineinfo serve it starts.

The gateway's start line names its host and port, never its prefix, because the line lands in the
journal and the prefix is the address.

### A public KernelScope: `GW_LINEINFO_DOOR`, `GW_LINEINFO_PREVIEW` and `GW_LINEINFO_PUBLIC`

These three settings live in `gateway.env`, take `0` or `1`, and are off when unset.
Any other value makes `proxy.py --check`, and so `start.sh`, refuse to start.

`GW_LINEINFO_DOOR=1` says that the `lineinfo` app in `GW_APPS` is the door of a
KernelScope installed with the self-host installer (`studio/cloud/selfhost/`).
The door (`studio/cloud/frontdoor.py`) signs in its own users and supervises its
own serve, so `start.sh` never starts it, checks its nvcc policy or refuses it.
It prints one line saying that it proxies the door at that host and port as is,
and when nothing answers there it says so and carries on with the other apps.
The gateway forwards the browser's `Cookie` and `Host` headers to the door,
because the door keeps its sign-in in a cookie and checks a cookie request's
`Origin` against `https://<Host>`. The door serves KernelScope under its own
`/lineinfo/` path, so the app appears at `/<prefix>/lineinfo/lineinfo/` after
the door's first redirect. The door's sign-in page sends the browser back under
the gateway's prefix once it succeeds. Nobody on the way to the door sees the
browser's own password prompt: the door's join page (`lineinfo/_kg/join`) and
sign-in page (`lineinfo/_kg/login`) pass without the gateway's login, a failed
POST to either counts toward one limit of 10 per 10 minutes for its address
(except at an address the gateway never counts, below, and except one the
gateway answers with its own 502 because it could not connect to the door at
all, which the door never saw), a
POST to its sign-out (`lineinfo/_kg/logout`, exactly that path, no query, a
body of at most 4 KiB and at most one `Cookie` field) goes to the door's `/_kg/logout`
without the login or the gate, so a sign-out always reaches the door even when
the gate could not ask it or the person is suspended, on a gateway that
shows visitors the preview (`GW_LINEINFO_PREVIEW=1`) a POST to its
temporary account (`lineinfo/_kg/temporary`, on the same terms) goes to the door's
`/_kg/temporary` the same way, because a visitor has no session to show the gate,
and the door makes such an account only for its own page, on a door whose preview
is public, within the sign-ups the visitor's network has left, and
the door's cookie, a person's or the owner's, then stands in for the gateway's
login on the door's paths. When the preview is
enabled and the gate admits visitors without a cookie, a refused page load
returns to the guest IDE at `/<prefix>/lineinfo/`. Protected pages and doors
without a public preview still send the browser to sign in, and other refused
requests get a 401 with no challenge. A door that does not answer the gateway's question
about a cookie (down or restarting, slower than 5 seconds, or failing with a 5xx)
has said neither yes nor no, so that request gets a 503 with `Retry-After: 2` and
a line of plain text, and nobody working at that moment looks signed out.
The captcha for a temporary account or another password try also passes without a session.
At `lineinfo/_kg/challenge`, GET serves the script and POST hands out a picture or checks a click on it.
Solving it spends no join or sign-in attempt. The door checks the resulting `X-KG-Pass` on the account or sign-in request.
Both gateways refund a login POST when the door answers 403 with `code` equal to `challenge_required`, since it
has yet to check the password. Other 403 replies still count. Deploy the gateway before a door that requires
the captcha. If the captcha is unreachable, the page tries the request once without a pass and the door decides.

A script that sends the gateway's login still
gets through, and every other app keeps the Basic prompt. The door also serves the ISA viewer at
`lineinfo/isa/`, which is where KernelScope's viewer links and ISA Atlas pane
point, and answers its old path, `lineinfo/viewer/`, with a 308 to the same place under `lineinfo/isa/`.
The door gzips those pages after giving them its own shim, so the gateway
decodes a gzip HTML page, puts its own shim in front of the door's and compresses
it again. Without that, the viewer's `/api/` calls would leave the gateway's prefix.
kg-edge saves that round trip: on a GET whose client takes gzip it sends the door
`X-KG-Edge-Relay: 1`, the door then leaves a page it gave its shim plain, and kg-edge
compresses it once. Everything else the door compresses as before and kg-edge passes
on, a page kg-edge does not rewrite (a 206, or `Cache-Control: no-transform`) included. Both gateways drop a browser's own copy of that header, and the door takes
it only from a peer on its own box. An older door ignores the header and gzips, and
an older kg-edge sends none, and either pair works as the paragraph above says.
A page the gateway rewrites gets a weak ETag carrying its mark
(`proxy.py:_PAGE_ETAG_MARK`, made from the shim, so a new shim gets a new mark),
which comes off again before a request reaches the backend. A browser navigation
whose tags are all unmarked can hold a page cached before the mark, without today's
shim, so the gateway asks the backend for the whole page rather than letting a 304
keep that copy. That costs a full download each time someone reopens, in its own
tab, a tagged resource the gateway never rewrites (a JSON file, say); fetches by
pages keep their 304s. Bump `proxy.py:_PAGE_REWRITE` when what gets the shim, or
how a page is decoded, changes.

`GW_LINEINFO_PREVIEW=1` lets a visitor, who has neither the gateway's login nor a door session, reach
the door's pages, so that a door given a preview snapshot (`frontdoor.show_preview`,
`studio/cloud/door_preview.py`) can show it to them. It needs `GW_LINEINFO_DOOR=1`, and the gateway refuses to
start without it. The door decides what a visitor may read and refuses other API requests with a 401 whose code is
`preview_sign_in`; the gateway sends a visitor's request to the door unsigned, so the door never takes a visitor
for the owner.

It asks the door's gate, `GET /_kg/gate` with only the visitor's `kg_preview` cookie or no cookie at all, and the
door's 401 says `X-KG-Preview: 1` when it would show that request the preview: any request on a door whose preview
is public, and on a door whose preview is for invite links only, a cookie the door gave a browser that opened a
valid invite link (`frontdoor.py` `Door._previewing`). The gateway keeps the answers, a no as well as a yes, in a
table of at most 1024 entries keyed by the cookie's sha256, and uses each for at most 25 seconds, or a yes for at
most 30 while the gate is busy (below). A no other than the one for no cookie never pushes out a yes that still
stands there: when nothing else can go, the new no is not kept (`_preview_push_out`). The answer for no cookie is
never pushed out for another, so a crowd with no cookie shares that one answer and asks the door again only when it
has none from the last 25 seconds. Each of these calls is counted by address in a budget of its own, a limit of 300
per address in 10 minutes, with a call the door answers yes given back. At most 4 of these calls are in flight at
once, so a slow door holds at most 4 of the gateway's connections this way. While 4 are in flight, a request with no
answer from the last 25 seconds gets a no at once, unless it has a yes from the last 30. For the clients the gateway
does not count (below), these calls are not counted at all. A visitor the door's answers do not pass is answered as
a request with no login is: a page goes to the door's sign-in, anything else gets a bare 401. The join page and its
POST pass on their own rules as before, so the invite link's "Look around first" works for a visitor with no cookie
yet. On a door whose preview is for invite links only, a withdrawn or expired invite ends its preview at the door at
once, and at the gateway within 30 seconds. A signed-in person's request never asks about the preview.

With the preview on, the gateway counts a visitor's requests by address, a limit of 3000 per address in 10 minutes,
the same numbers the door uses. A request with a `kg_session` cookie that the gate has not confirmed in the last 30
seconds asks the gate again while its address has such calls left, and those calls are counted in their own window,
a limit of 300 per address in 10 minutes. A call that confirms a person, or that finds the door down, is given back,
so only forged, stale or signed-out cookies, and a door too slow or failing, use them up. The gateway keeps each of
these counts, and the preview's above, for 4096 addresses (`_VISITOR_MAX_ADDRS`), so requests from more addresses
than that can drop an address's count before its 10 minutes end. The gateway never counts `127.0.0.1`
(`FRONT_PEER`) or `::1`, on any bind, because Funnel's front connects from 127.0.0.1, as does any other forwarder on
this box whose connections come from a loopback address, such as an `ssh -L` tunnel to 127.0.0.1. Nor does it count
any 127.x client when its `GW_BIND` is a 127.x address. One count there would let anyone use up everyone's requests
and lock every sign-in out with ten wrong passwords (`_JOIN_FAIL_LIMIT`). This holds for every count by address,
wrong Basic logins included. Every other peer address keeps its counts, so the clients of any other forwarder are
counted at the addresses its connections come from. A proxy that `GW_TRUSTED_PROXY` names is the one exception:
kg-edge counts each of its requests at the visitor's address it names, always, a loopback one too ("Behind a proxy
that names each visitor" above).

kg-edge counts an IPv6 client by its /64 network in every per-address limit but wrong Basic logins (by its /48,
above): the connection caps, the body budget, failed joins and sign-ins, visitor requests, gate calls, preview calls
and visitor seats. A /64 is the least one home or mobile line is given, so the addresses of one line share one count,
as the clients behind one IPv4 address do. `X-Forwarded-For` still carries the whole address. Only a `GW_BIND` that
takes IPv6 clients, such as `::`, has any as peers, and the Python gateway (`GW_EDGE=0`) listens on IPv4 only. A
proxy that `GW_TRUSTED_PROXY` names can name IPv6 visitors on any bind, an IPv4 one included, and they are counted
the same way (above).

A door that the gateway reaches from 127.0.0.1, or that is told addresses (`forwarded_for`), sees every client that
reaches the gateway from 127.0.0.1 at that address too, and counts nobody there either. For those clients the door
counts a wrong password try in one of two ways. A try whose first `kg_known` cookie is the door's mark for that
login (set at a password sign-in or sign-up to it, kept by the browser a year, and replaced at a password sign-in or
sign-up to another login) counts only against the browser id in that mark: after the fourth wrong try in a row under
that id, the next waits 1 s, and twice as long after each one more, up to 10 minutes (`door_logins.NameTries`). That
count starts over at a right password, or once an hour passes with no try counted under that id, and the door keeps
at most 4096 such counts, dropping the one used longest ago. Every other try falls under one count shared by all of
them, 30 wrong password tries per username in 10 minutes (`door_logins.USERNAME_FAILS`), which tries on other names
cannot push out (`Door.name_fails`). So a guesser who spends the 30 uses up none of the tries under a browser's id.
A door that is told addresses counts any other 127.x peer as one client. Behind a proxy that
`GW_TRUSTED_PROXY` names, the gateway sends the door each visitor's own address in `X-Forwarded-For`, so a door that
is told addresses counts each visitor at that address, and one that is not still sees every request at 127.0.0.1.

For a client that reaches the gateway from 127.0.0.1, at such a door, a wrong sign-in code or invite is answered at
once and counted nowhere, which is enough, because each is signed with HMAC-SHA256 and is not found by trying.
So is a wrong owner token, which is as strong as the token itself: the one `deploy.py` makes is 32 random bytes.
Asking whether a username is taken, with a sign-up invite, on a door whose preview is public, or as a signed-in
person with no login yet, has no count per client at all. That is accepted, because a name learned this way buys a
guesser nothing past the door's count on it. One such client can keep the door's password hashing busy, so that
every request that hashes a password waits, a password sign-in or sign-up among them, and one that waits over 10 s
is refused. It can also take every visitor seat, and make gate calls and visitors' requests with no count. Nothing counts these per client, and only the limits on all clients together hold them, such as the
gateway's limit on all its connections (`GW_MAX_CONNECTIONS`, above). A gateway with a 127.x `GW_BIND` has always
counted none of these clients.

Past an address's 300 gate calls the gateway still asks the gate, because it cannot tell a real session from a
forged one without asking, but it pays for each call with one of the address's 3000 visitor requests. A call
that confirms a person, or finds the door down, is given back, as a gate call is. A cookie the gate refuses goes the
visitor's way, counted once: a visitor seat, the visitor's deadlines and body caps, and only the paths a visitor may
reach. So a forged cookie gets nothing a visitor without one does not, and a signed-in person there is still a
person, counted only while the gate answers, and never held to a visitor's limits. A gate too slow or
failing keeps the request spent, as it keeps a gate call. Past the visitor requests too, a session the gate has not
confirmed in the last 30 seconds gets the 429 without a gate call, as a visitor does. So a crowd has to spend the 300
gate calls and the 3000 visitor requests in a window, as it would with no cookie, before the people at a busy shared
address whose confirmations have lapsed get that 429 until the 10 minutes end. A refund goes to the 10 minutes that
paid, never to the next.

At most half of `GW_MAX_CONNECTIONS` gate calls for session cookies are in flight at once (32 of the default 64,
`proxy.py:_GATE_ASKING_MAX`). While that many wait on a slow door, a request whose session the gate has not confirmed
in the last 30 seconds gets the 503 of a door that did not answer at once, and its address gets back the call it did
not make. So cookies, forged or not, hold at most half of the gateway's connections on the door. A session confirmed
in the last 30 seconds is not asked about and passes as before.

The join, sign-in, captcha, sign-out and temporary-account POSTs pass without Basic, so their body, at most 4 KiB, has
a visitor's deadline: it must arrive within 10 seconds, in all (`_VISITOR_BODY_S`). Past that the connection closes with
no answer and the door never sees the request, and a join or sign-in cut off this way stays counted among its
address's failed tries. Before, each read of such a body had its own timeout, so a client that sent a byte at a time
could hold a connection for a long time.

A person's request, one the door's cookie lets in, has a deadline for its body too: the same 10 seconds and one more
for each 32 KiB it declares, about 4 and a half minutes at the 8 MiB most (`proxy.py:_person_body_s`). That rate is
the slowest link the web UI plans for: it gives a 4 MiB answer part of a linked GPU 2 minutes
(`studio/kernelscope/webui/kboxlink.js` `PART_TIMEOUT_MS`), and such a body gets 138 seconds here. Each read of the
body may still wait at most 60 seconds, so a body that pauses for longer is cut off before its deadline. Past either
limit the connection closes with no answer and the door never sees the request. A request with the gateway's login has
no deadline in all: each read of its body may wait 5 minutes, so a script on a slow link can still post a large body.

The gateway also counts a person's requests in flight, not their connections, by the account the door's gate names in
`X-KG-Account`: a person's id, or `owner`. A door that names no account the gateway knows, as one older than that header
does, makes each session an account of its own. One account may have at most 32 requests being handled at once, or
half of a smaller `GW_MAX_CONNECTIONS` and at least one (`proxy.py:_ACCOUNT_REQUESTS_MAX`), from however many
sessions and addresses, loopback's included, because an account is one person's even behind Funnel.
`GW_MAX_PER_ADDRESS` does not change it, because behind Funnel Tailscale opens one connection to the gateway for each
request a browser has in flight: three tabs' long polls (up to 9) and a linked-GPU operation with its answer parts
(about 3) leave 20 places for a page load's burst. A request past the cap waits up to 2 seconds for a place, as a new
connection past an address's cap does, because a cold page load behind Funnel can send well over a hundred requests
at once and a browser does not retry a script that got a 503. The account's requests that wait are at most
`GW_MAX_CONNECTIONS` less a quarter of it rounded down, less the cap, and at least one
(`proxy.py:_ACCOUNT_WAITERS_MAX`): 160 waiting at a cap of 256, 16 at the default 64. So the bound applies once one
account's requests already hold or wait for all but that quarter of the connections, and a request past it gets the
503 at once. A quarter of `GW_MAX_CONNECTIONS`, rounded down, thus stays clear of any one account's requests being
handled or waiting, though not of its other connections, as below. A place given back has no order: one of the account's
requests takes it, a waiting one or one that has just arrived, so the request that has waited longest can still get
the 503. None takes a place once its 2 seconds are over. The 2 seconds bound the wait for a place, not a
connection's life. What is bounded is the requests being handled or waiting, not the account's connections: one idle
between requests, or one whose request is still arriving or still being confirmed, counts only against the
connection caps above, so behind Funnel, where no per-address cap applies, such connections can still fill the last
quarter. When the gateway is full, another person's new connection waits at accept, as described above, up to 2
seconds for a connection to end or to have been idle a second, and competes there with the busy account's own new
connections, because accept cannot tell whose a connection is. When `GW_MAX_CONNECTIONS` new connections already
wait at accept, it is closed at once. A request that gets no place, at once or after its 2 seconds, gets a 503 with
`Retry-After: 2` and a line of plain text. A request without
a body keeps its connection after that 503, and one whose body stays unread closes it. To a request that says `Expect:
100-continue`, `proxy.py` has sent its `100 Continue` by then and kg-edge has not, as the kg-edge section below says.
Whether the web UI asks again depends on the operation: a build (`studio/kernelscope/webui/livebuild.js`) reports that
the server is unreachable, and a linked GPU's answer part (`kboxlink.js`) is sent once more after any 5xx.

Only the prefix root, the door's root, and paths under the door's `/lineinfo/` and `/isa/` (where its snapshot's
entries live) and `/viewer/` (the ISA viewer's old base, which the door answers with a 308 to `/isa/`) pass
for a visitor, spelled exactly as the door
matches them: printable ASCII, no
doubled slash, no dot segment, plain or encoded, and no fragment. The door's own pages (`/_kg/...`) and the
KernelBox bundle path keep the rules they had before the preview, in every spelling. Only a GET or HEAD without a
body, or a POST of at most 16 KiB with one plain Content-Length, with at most one `Cookie` field, reaches the door.
A visitor's compile-only build and its two SASS columns (`/lineinfo/api/guest_build`, `/lineinfo/api/sass_pane`
and `/lineinfo/api/sass_pipes`, spelled exactly so) post one file's source, so on those three paths alone the POST
may be 96 KiB, the most the door reads of one (`door_preview.MAX_BUILD_BODY`). A build or a SASS pane read whose
JSON is over that comes gzipped (`Content-Encoding: gzip`, on `guest_build` and `sass_pane` only) and may be 960 KiB,
the most the door reads of one (`door_preview.MAX_PACKED_BODY`), so a visitor can build every link the store keeps;
any other request, and `/mcp`, is refused as it is today. The prefix root redirects a visitor to the door and
closes the connection.

Visitors hold only a few of the gateway's connections once their request line is read. A connection takes one of
`GW_VISITOR_CONNECTIONS` visitor seats (16 by default) for a preview request it sends to the door and keeps it
between such requests. Any other request on it, Basic, a person's, the join or sign-in page, or a refusal, gives
the seat back before it is handled, and a connection seated for 30 seconds closes after its next reply, so the
browser connects again. A seated connection is closed after 5 idle seconds rather than 60, and one address holds
at most 6 seats, a browser's worth, when the gateway can tell addresses apart. When every seat is taken, one of
half as many passing places serves a single request and then closes the connection. As many visitors as there
are passing places may wait up to a second for one, and anyone else, or a waiter none comes free for, gets a 503
with `Retry-After: 2`. A visitor's request must arrive whole within 10 seconds of its head and its reply be
written within 30 seconds of its first byte, a streamed reply's waits for the door included, so a client that sends
or reads slowly, or a door that pauses mid-stream, holds nothing for long. Seats, passing places
and waiters together may take at most half of `GW_MAX_CONNECTIONS` (16, 8 and 8 of 64 by default), and a larger
`GW_VISITOR_CONNECTIONS` refuses to start. So visitors whose requests have been read can never hold more than half
of the gateway's connections; connections still sending their request line, a visitor's or anyone's, are limited
only by `GW_MAX_PER_ADDRESS` and the 20-second header deadline, as before the preview. The one setting for this:

- `GW_VISITOR_CONNECTIONS` — the visitor seats with `GW_LINEINFO_PREVIEW=1`, 16 by default; half as many passing
  places and waiters come with them, all within half of `GW_MAX_CONNECTIONS`. Read from the environment, and only
  when the preview is on.

`GW_LINEINFO_PUBLIC=1` is for a `lineinfo` serve that `start.sh` launches
itself. That serve gets `KSCOPE_PUBLIC=1`, so no request is treated as the box
owner's just because it arrived on loopback. It changes nothing for a serve
that is already running, so stop that serve first.

With either setting on, the gateway answers 403 to every request for the
`lineinfo` app's `/mcp` before it reads the body or contacts the backend. That
holds for every method and every spelling that reaches the same path on the
serve, such as `/mcp/`, `//mcp`, `/x/../mcp`, `/%6dcp` (also encoded twice) and
`/mcp?x=1`, and in door mode for `/lineinfo/mcp` too, because the door hands
that path to its serve as `/mcp`. A path that does not decode is refused the
same way. `/MCP` is a different path to the serve, so it is forwarded.

`GW_NVCC_FLAGS_POLICY=safe` is the default. It exposes named numerical/codegen
controls (fast math, FTZ, division/square-root precision, FMA, optimization and
register count), but refuses include paths, compiler/linker forwarding,
response files, plugins, and other arbitrary nvcc argv. Setting it to
`arbitrary` is an explicit operator opt-in intended for a sandboxed remote
compiler. `start.sh` passes the choice to an auto-started Lineinfo backend and
refuses to expose an already-running managed Lineinfo if `/api/status` reports
a different policy. This flag policy is defense-in-depth: compiling arbitrary
posted CUDA on an unsandboxed host is itself a trust boundary.

## kg-edge, the Rust gateway: `GW_EDGE`

`kg-edge/` is this gateway in Rust (tokio and rustls, built by `make kg-edge`). It reads the same `gateway.env`,
`cert.pem` and `key.pem` and keeps every rule above; `test_kg_edge_parity.py` runs `test_proxy.py`'s own tests
against it. It is the gateway that runs: `proxy.py` becomes kg-edge in the same process (`exec`), so the pid file,
`stop.sh` and systemd keep following the gateway, and `proxy.py --check` checks the configuration with kg-edge. The
binary is `kg-edge` beside `proxy.py` (an installed gateway, where every release route puts it), else this checkout's
`kg-edge/target/release/kg-edge`. Only `proxy.py --check KG_EDGE` names another, which is how the release routes check
a staged kg-edge before they rename it beside `proxy.py`; no environment variable picks the binary. With no binary
there the gateway refuses to start rather than run the Python one, so `gateway.env` always says which gateway runs. In a checkout,
`start.sh` and `funnel.sh` run `make kg-edge` each time, which cargo finishes at once when the source is unchanged
and rebuilds when it changed, so a gateway they start never runs an old build of changed source (one already running
keeps its build until `./stop.sh`). If the build fails, a build that is there is used with a warning, and with none
they stop. Building needs cargo; the crates come from the repo's own cargo cache (`make kg-edge-crates`).

`GW_EDGE=0` in `gateway.env` runs the Python gateway instead (0 or 1, 1 when unset or empty, and any other value
refuses to start). That is the way back for a box until the Python gateway goes: it is `LEGACY`, and goes once kg-edge has replaced
it everywhere. It refuses to start while `GW_TRUSTED_PROXY` is set, because only kg-edge reads the visitor's
address that such a proxy names ("Behind a proxy that names each visitor" above), so on a box behind such a proxy
the way back also takes that setting out, and the counts by visitor with it.

`make kg-edge` builds it offline from one cargo home per box for its crates (`KG_EDGE_CARGO_HOME`, by default
`~/.cache/cudaexplorer/cargo`), which `make kg-edge-crates` fills once over the network. Every
release route installs `kg-edge` beside `proxy.py` as one pair: a release built from a checkout builds it the same
offline way, and the self-host bundle carries it (`studio/cloud/selfhost/natives.py`).

A client can tell kg-edge from `proxy.py` only where kg-edge refuses earlier or more plainly, or sends a header less:

- a request whose path or query holds a byte outside printable ASCII gets a 400 at once, before any check or backend
  (`proxy.py` answers such a path as it answers any other it refuses, or with a 502, because http.client will not
  send it);
- a request with more than 100 header fields, or a request line and headers over 64 KiB, gets a 431;
- a request line whose version is not `HTTP/1.` and one digit, as RFC 9112 writes it, or that has no word, one word
  or more than three, gets a 400, and a line of two words, a method and a target, is closed with no answer. The line
  is split on spaces and tabs only, so another blank such as \x0c inside it is no separator. (`proxy.py` splits on
  every blank and takes up to 10 digits in each part of a version, but sends a `100 Continue` only when the version
  is at least "HTTP/1.1" as a string, and chunked replies to every version but "HTTP/1.0", so `HTTP/1.01` gets the
  second and not the first. It closes an empty line with no answer, answers HTTP/0.9 and a two-word line with no
  head, sends a one-word line, a malformed version or HTTP/2.0 or later an error page with no head, and answers
  other versions below 1.0 with a head.)
- a request with `Expect: 100-continue` gets its `100 Continue` only once it has passed every check and its body is
  wanted (`proxy.py` sends one for every such request, before any check);
- its own answers say `Server: gw`, with no Python version after it, and carry no `Date` header.

`kg-edge gateway --dir DIR --plaintext [--count-loopback] [--test-limits NAME=VALUE,...]` serves without TLS, counts
the client at 127.0.0.1 as any other address in its counts by address (gate calls, preview asks, visitors' requests
and seats, failed joins, the body budget), though never against the per-address connection cap, which no 127.x
client meets, and sets some of its timeouts and limits under `proxy.py`'s names for them (`_VISITOR_REPLY_S=0.5`,
say; `config.rs` `apply_test_limits` lists them). All three flags are for tests, and
refuse any bind but a loopback one.

## Files

| File | Committed? | What |
|---|---|---|
| `proxy.py`, `setup.sh`, `start.sh`, `stop.sh`, `lib.sh`, `funnel.sh`, `test_proxy.py`, `gateway.env.example`, `README.md` | yes | the gateway (`lib.sh` holds `listener_owned`, the shared "is this backend mine?" test) |
| `kg-edge/`, `test_kg_edge_parity.py` | yes | kg-edge, the gateway in Rust, and its tests (above) |
| `gateway.env` | no (gitignored) | your secrets + `GW_APPS` |
| `cert.pem`, `key.pem` | no (gitignored) | your TLS cert |
| `logs/` | no (gitignored) | backend + gateway logs |

`proxy.py` is stdlib Python only and kg-edge one Rust binary; no nginx/caddy needed. If you have a cloud firewall, allow inbound TCP on `GW_PORT`.

## Test and deploy

`test_proxy.py` covers routing, auth, framing, rewriting and header isolation
with local sockets only, and `test_kg_edge_parity.py` runs those tests against kg-edge. `make check` runs both in
the cpu tier, because the gateway's `units.toml` row lists them under `tests`, and it builds kg-edge first (it is one
of `CHECK_BUILDS`), as `scripts/mkvenv.sh` does for a new worktree. After a change, run one alone with
`make quick QUICK_ARGS=studio/gateway/test_proxy.py`, after `make kg-edge` for the parity file.

A running gateway runs the copy it was started from. Editing this directory
changes nothing live until the operator restarts the gateway from the new code;
check which `proxy.py` the live process runs before debugging live behaviour here.

## Off-tailnet access via Tailscale Funnel (`funnel.sh`) — optional, OFF by default

`start.sh` above assumes the box has its own **public IP** (e.g. a cloud VM). A
machine behind home NAT has no inbound public IPv4, so the
gateway alone isn't reachable from outside. `funnel.sh` bridges that with
**Tailscale Funnel**: Tailscale relays public HTTPS (real cert, no port-forward)
to the gateway, which still enforces the secret prefix + basic auth.

```
internet --Funnel (real TLS)--> gateway :GW_PORT (loopback: secret prefix + basic auth)
         --> viewer / kernelscope on 127.0.0.1:8765 and :8321
```

Nothing runs until you ask. The gateway reaches the viewer and KernelScope on
127.0.0.1, where they listen by default, so neither needs to listen on the
tailnet address, where every device on the tailnet could reach them without
the gateway. Start them before `on`: `on` and `selftest` refuse, naming the
app, while either does not answer on 127.0.0.1, as for an older setup that
started them on the tailnet address alone, rather than publish a gateway that
answers 502. Turning Funnel on or off changes nothing else on the tailnet.

```bash
cd studio/gateway
./funnel.sh selftest   # prove auth+obfuscation locally, WITHOUT going public
./funnel.sh on         # start auth gateway (loopback) + open Funnel; prints URL + login
./funnel.sh status     # ON (public) or off (tailnet-only)
./funnel.sh off        # close Funnel + stop gateway; tailnet stays up
```

- **One-time enable:** the tailnet policy must allow this node to use Funnel.
  If `on` reports *"Funnel is enabled, but the list of allowed nodes … does not
  include the one you are using,"* grant it in the admin console
  (Access controls → add the `funnel` node attribute for this machine, or visit
  the URL the command prints), then re-run `on`.
- **Public port is 8443** (override with `GW_FUNNEL_PORT=10000`; **443 is
  refused**, because a node's own `tailscale serve` mapping often uses it). `off`
  targets the exact port that `on` recorded and **never** runs `funnel reset`, so
  any other serve config on the node is untouched; `off` also *verifies* via
  `tailscale funnel status` that the mapping is gone. If it can't confirm that,
  it warns (non-zero) and keeps the recorded port, so `off` can be run again.
  `off` stops only the gateway pid that `on` recorded and this checkout's own
  tmux session (`gw-funnel-` and 12 hex digits of the checkout's physical
  path), so such a retry, which has no pid left, leaves alone any gateway
  someone started on `GW_PORT` since, and neither `on` nor `off` ever ends
  another checkout's. A gateway that an older `funnel.sh` left in the session
  `gw-gateway` is no checkout's: end it once with
  `tmux kill-session -t '=gw-gateway'` (the `=` asks for that exact name). `off` and
  `status` read `gateway.env` without checking it, so a broken one never keeps
  Funnel on.
- **Safety interlock:** `on` starts no gateway while anything else listens on
  `GW_PORT`. It takes the gateway's pid from its own tmux pane, which runs
  `proxy.py`, which runs kg-edge in the same process, and opens Funnel only when
  the listener on `127.0.0.1:GW_PORT` is that process **and** it returns `401`
  (auth required) on the secret prefix. So it never publishes a gateway it did
  not start, such as one left running from another checkout. `selftest` asserts
  these locally (non-zero exit on any mismatch) without touching Funnel.
- ⚠️ **Same code-execution caveat as above, now internet-facing:** kernelscope
  `/api/recompile` compiles CUDA and `/api/sassrun` runs kernels. Anyone with
  **both** the secret URL and the password can run code on this GPU box. Treat
  `gateway.env` like an SSH key; share the URL + login only with people you'd
  give a shell. `./funnel.sh off` closes it instantly.
