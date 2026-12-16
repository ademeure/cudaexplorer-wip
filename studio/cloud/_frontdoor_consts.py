"""Constants, header sets, and facade lookup for frontdoor."""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path

import door_logins
import door_room
from lineinfo_split import first_words

HERE = Path(__file__).resolve().parent
KSCOPE = ("127.0.0.1", 8321)
VIEWER = ("127.0.0.1", 8765)
KSCOPE_BASE = "/lineinfo"
VIEWER_BASE = "/isa"
#: visitors' reads of the ISA viewer relayed at once, and how long one waits for its turn (Door._visitor_isa): the
#: door holds each reply whole (_proxy) and a schema.json is up to 80 MB, so visitors who read slowly hold at most
#: this many, and leave the viewer's 64 connections to the people signed in. One address
#: holds at most VISITOR_ISA_PER_ADDRESS of those turns, so one visitor's many connections cannot take them all and
#: leave every other visitor the busy reply. A read past its address's share waits
#: for one of them, as a read past the door's waits for a turn, since a browser loads the viewer's page files many at
#: once and every one past the second was refused, which left the page at "Loading…". Each read that waits,
#: for either turn, holds a thread of the door's, so at most VISITOR_ISA_QUEUE_PER_ADDRESS of one address's reads wait
#: at once and at most VISITOR_ISA_QUEUE of all visitors', and a read past either is told at once that the viewer is
#: busy. Visitors' reads of the viewer so hold at most VISITOR_ISA_QUEUE + VISITOR_ISA_AT_ONCE of the door's
#: DOOR_MAX_CONNECTIONS threads, on a door that cannot tell clients apart too (Door._client_addr). A read whose client
#: closes its connection while it waits gives its place up within VISITOR_ISA_LOOK_S, so clients that send reads and
#: leave hold no place in the line
VISITOR_ISA_AT_ONCE, VISITOR_ISA_PER_ADDRESS, VISITOR_ISA_WAIT_S, VISITOR_ISA_QUEUE_PER_ADDRESS = 6, 2, 20.0, 32
VISITOR_ISA_QUEUE = 128
VISITOR_ISA_LOOK_S = 0.5
#: What such a read is told (Door._visitor_isa_busy), and the seconds after which it may come again, which the
#: answer's Retry-After names. A visitor's browser comes again by itself. A page load gets a small page that loads
#: itself again after the wait. On the viewer's pages the door's script (_frontdoor_tokens._visitor_retry) sends a
#: fetch again after the wait, VISITOR_ISA_RETRIES times at most. When one of the page's scripts or stylesheets did
#: not load, the script fetches that file, and loads the page again after the wait if the file is there now or the
#: viewer is still busy, VISITOR_ISA_RELOADS times in VISITOR_ISA_RELOAD_WINDOW_S at most. An image, an
#: XMLHttpRequest and a fetch that cannot be sent again as it was get the answer as it is.
VISITOR_ISA_BUSY = "The SASS ISA Viewer is busy with other visitors. Try again in a moment."
VISITOR_ISA_BUSY_CODE = "visitor_isa_busy"
VISITOR_ISA_RETRY_S, VISITOR_ISA_RETRIES, VISITOR_ISA_RELOADS, VISITOR_ISA_RELOAD_WINDOW_S = 5, 4, 3, 300
# The ISA viewer's old path, which the door answers with a 308 to the same place under VIEWER_BASE
OLD_VIEWER_BASE = "/viewer"
NOT_HERE = {"error": "not here: CUDA Explorer is under /lineinfo/, the SASS ISA Viewer under /isa/"}
COOKIE = "kg_session"
# What a browser that opened a valid invite link holds on a door whose preview is for such browsers only
# (PREVIEW_MODES "link"): the invite's digest and expiry, signed as kind "preview", which signs nobody in. The
# preview lasts while the invite does: until it expires, is used up or is withdrawn (Door._previewing).
PREVIEW_COOKIE = "kg_preview"
# Who sees a door's preview (show_preview): anyone, or only a browser that came through a valid invite link.
PREVIEW_MODES = ("public", "link")
# Who may register (install.json's registration, show_preview): under a "public" preview, "open" lets anyone register
# without an invite (_signup_open), and "invite" asks every sign-up for one, so the public look is only a look.
REGISTRATIONS = ("open", "invite")
# What a sign-up invite's link opens on a door that shows a preview (install.json's invite_opens, show_preview):
# "preview", the default, lands on the preview with its Welcome holding the sign-up form,
# and "signup" opens the sign-up form at once, as before. The join page keeps the code in its tab's sessionStorage
# alone, and only a sign-up spends a use (_join_preview, kernelscope webui/preview.js and welcome.js). A door with no
# preview always opens the form.
INVITE_OPENS = ("preview", "signup")
# What a sign-up invite that is not good says, by its state (Door._invite_state), at a sign-up and at a "link" door's
# preview alike
INVITE_REFUSED = {"withdrawn": "This invite was withdrawn by the studio's owner. Ask for a new link.",
                  "used": "This invite has been used up. Ask for a new link.",
                  "expired": "This invite link has expired. Ask for a new link.",
                  "invalid": "This invite link is not valid: copy all of it, or ask for a new link."}
# A sign-up that cannot be lost. The join page asks the door for this cookie just before it posts
# a sign-up (Door._join's JSON GET), and the post binds it to that one attempt (Door._claim_begin). A browser that
# leaves the page while the account is made never takes the reply's session cookie; when its join page or sign-in page
# next asks the door within CLAIM_S, the claim signs it in as the account that its own attempt made, once
# (Door._redeem_claim). A browser that opens another page of the studio is signed in once it reaches one of those two:
# a browser signed in as nobody is sent to the sign-in page, or on a door with a preview is shown the preview, whose
# Register link opens the join page.
# A claim counts only beside its pairing value (CLAIM_PAIR_HEADER): a random value the arming ask gives the page in its
# JSON, whose sha256 the claim carries, and which the page keeps in its origin's localStorage and sends with every ask
# and post. A page on another port of the door's host name gets the claim cookie too, and its script can plant one
# (cookies are not kept apart by port, and http://localhost is a secure context), but it can neither read nor write the
# door's origin's storage. So a claim it planted, or took from another browser, counts as no claim: the door arms a
# fresh one over it and never signs anyone in by it. Only the JSON asks of the join and sign-in pages,
# and the join page's post, can send the header, so only they redeem a claim; a page's HTML GET never does.
# The door keeps only the sha256 of the cookie, in memory (ClaimTable), as a row [state, expiry, network, person]. A
# claim is pending while its attempt runs, and names its person as soon as the attempt has made one, before the
# person's login can be used, so a sign-out or an erase from then on ends it. It is made once the
# attempt finished, redeeming while a browser is being signed in by it, and spent when its attempt made nobody, when it
# was used, when a sign-out or an erase ended it, or at the first request signed in as its person, which shows the
# sign-up's reply reached a browser. A sign-out that carries a claim no attempt has bound yet leaves a
# row for it too (ClaimTable.revoked), so a sign-up already on its way with that claim binds nothing.
# The name's __Host- prefix makes a browser take the cookie only from this host over https, with Path=/ and no Domain,
# so a site on a parent or sibling domain cannot plant a claim in its place. The gateway in front
# leaves such a cookie at Path=/ (studio/gateway/proxy.py _scope_cookie). A claim is signed with the key the door draws
# at each start (Tokens.code_key), so another door on the same host, which shares the cookie's one place in the
# browser, never makes a claim this door takes.
CLAIM_COOKIE, CLAIM_S = "__Host-kg_signup", 600
CLAIM_PAIR_HEADER = "X-KG-Claim-Pair"
CLAIM_PENDING, CLAIM_MADE, CLAIM_REDEEMING, CLAIM_SPENT = "pending", "made", "redeeming", "spent"
# The most live claims (pending, made or redeeming) the door holds at once. Past this many a sign-up is refused, to be
# tried again, before any account is made, so no sign-up ever goes ahead without the claim that keeps it from being
# lost. Only sign-ups that passed every check bind a claim.
CLAIMS_MAX = 4096
# A claim the browser holds unbound is given again, not replaced, while it has at least this long left, so two asks
# of one browser (two tabs, or a post on its way and the page's next ask) never take each other's claim,
# and a person who leaves mid-sign-up has at least this long to come back.
CLAIM_KEEP_S = 480
# A sign-up whose claim has less than this left is refused, to be tried again with a new claim, so the claim outlives
# its attempt, whose hash waits at most door_logins.HASH_WAIT_S for its turn, and the join page's whole wait for it
# (SIGNUP_WAIT, five minutes). The page's own claim has at least CLAIM_KEEP_S left when it posts.
CLAIM_BEGIN_S = 360
# The arming budget: new claims a minute from one network, and from all of them. The network is the one the sign-up
# limits count by (door_logins.network_of of Door._client_addr), so a door that cannot tell clients apart, and an
# address many clients may share (a loopback, private or link-local one), keep no count by network, because one
# client would use up everyone's (rounds four and seven). The budget only bounds the sign-out
# table: CLAIM_ARMS claims a minute for CLAIM_S is fewer than CLAIM_REVOKED_MAX, so no sign-out's row is pushed out
# of its table before its claim expires (ClaimTable.revoked), and using the budget up takes about 100 asks a second,
# sustained.
CLAIM_ARMS_PER_NETWORK, CLAIM_ARMS = 60, 6000
# The most sign-outs' rows for claims no attempt bound (ClaimTable.revoked), about 200 bytes each, so about 13 MB in
# all; past it the oldest goes.
CLAIM_REVOKED_MAX = 65536
# The answer to an ask of where a browser's sign-up stands that comes from another origin (Door._join, _login).
FOREIGN_ASK = "ask from the studio's own page"
# The words of a sign-up refused because no claim in the browser's cookie pairs with the page's pairing value
# (Door._claim_begin). The join page first asks again and posts once more, so a person reads them only when that
# post is refused too.
CLAIM_LOST = "Your sign-up did not go through, because this browser's cookie for it changed. Try again."
#: marks a browser that signed in with a username's password before, for the count of wrong passwords alone
#: (Door._password_try); it signs nobody in, and lasts a year
KNOWN_COOKIE, KNOWN_S = "kg_known", 365 * 24 * 3600
# A sign-in lasts two weeks.
SESSION_S = 14 * 24 * 3600
# A person's sign-in lasts at most this long however active they are: sliding re-issues stop at it,
# and the owner then sends a new link.
PERSON_MAX_S = 14 * 24 * 3600
# How long after the door first signs sessions with its own key (door_people.door_session_key) it still takes a session
# cookie that the owner token's key alone signed before then: the longest such a cookie lives, so the change signs
# nobody out. At its end the door takes no such cookie, whatever its date, and removes its record of the window, so the
# owner token's route into a person's workspace is closed for good.
OLD_KEY_S = max(SESSION_S, PERSON_MAX_S)
CODE_S = 60
CODE_MAX_S = 600                  # the longest a login-code may ask for (a self-host's printed link)
# An invite link's sign-up code waits this long for its uses, at JOIN rather than SIGN_IN. It is signed with the owner
# token's key (Tokens.signup_key), not the per-start code key, and its uses are written to INVITES_USED beside the
# person registry, so a restart neither voids it nor lets it be used again.
INVITE_MAX_S = 7 * 24 * 3600
JOIN = "/_kg/join"
# where a one-time sign-in code is used (POST {"code"}), and the page that takes a username and a password
SIGN_IN = "/_kg/login"
# A sign-up invite is good for this many people at most, so no link is ever open to everyone. It is the registry's own
# limit (door_people.PEOPLE_MAX), so one posted link can serve 1,000 sign-ups a day for its 7 days, with install.json's
# max_people_per_day as the daily bound.
INVITE_USES_MAX = 10_000
# Where a signed-in person with no login, or the owner, sets a username and a password (door_logins.py).
ACCOUNT = "/_kg/account"
# A visitor spends a challenge pass here to make a temporary account (Door._temporary, door_temporary.py).
# The door deletes it 1 hour after the last action, or 2 hours while a tab stays open, unless the visitor
# sets a username and a password on the account page.
TEMPORARY = "/_kg/temporary"
# Where an open tab of a temporary account says it is still open, visible or hidden (Door._presence): no action, so
# the door answers it itself and never passes it on.
PRESENCE = "/_kg/presence"
# The door's mark on a request of a temporary person, or of their agent, while the box is busy (door_load.py): the
# personal front refuses such a request when it would build, act or run (KernelScope's serve/people.py BUSY_HEADER).
# The mark only takes away, so a client that sends it itself refuses only its own work, and the door drops any such
# header a client sends (_DROP) before it marks its own.
BUSY_HEADER = "X-KScope-Busy"
# The door's mark on every request of a temporary person or of their agent: the personal front keeps the share links
# they make in the temporary accounts' own part of its store (KernelScope's serve/person_links.py
# TEMPORARY_STORE_MAX_BYTES), so they never refuse a registered person's. It too only takes away, and is dropped (_DROP).
TEMPORARY_HEADER = "X-KScope-Temporary"
# What a gateway in front asks before it lets a request in on the door's cookie instead of its own login
# (studio/gateway/proxy.py): 204 for a signed-in person's cookie or the owner's, 401 for anything else.
GATE = "/_kg/gate"
# Where a browser signs out (Door._logout). A session is a signed value and the door keeps no table of the
# live ones, so it remembers the ended ones instead: SIGNED_OUT beside a writable registry holds the sha256 of
# each ended session's subject (the middle part of its cookie, which a re-issue keeps) until no cookie of that
# session can still be valid.
LOGOUT = "/_kg/logout"
SIGNED_OUT = "signed_out.json"
# An ended session is remembered this much longer than any cookie of it can last, for a re-issue that a request
# running beside the sign-out had already made.
SIGNED_OUT_MARGIN_S = 3600
# The seats (door_room.py): a door that keeps people lets at most this many of them work
# at once, unless make_server is given another number (a self-host install's "seats"); 0 is no room. A person without
# a seat gets the demo, or the page at LINE, which says their place, and their page asks LINE how the line moves.
SEATS = 20
# A visitor may only look around where the preview builds nothing, so the words promise no
# compile
SEATS_FULL = ("All active workspaces are in use right now. You can keep looking around as a guest, or try again in a few "
              "minutes.")
# what a visitor is told when the registries could not record a new temporary account (their own words name files)
TEMPORARY_UNMADE = "The studio could not make a temporary account just now, so none was made. Try again in a minute."
LINE = "/_kg/line"
# FILM lists three files per Welcome film in door_film.FILMS order, skipping absent films.
# The door serves each file at FILM/<name> before it asks who the request is from (Door._film).
FILM = "/_kg/film"
# A door answer with this header ends the client's connection at a gateway in front too (studio/gateway/proxy.py),
# so a page that waits for a seat holds no gateway connection between its asks.
CLOSE_HEADER = "X-KG-Close"
# The demo's every reply to a person without a seat carries this header, which reaches the page: an open workspace page
# whose seat went to someone waiting reloads on it (kernelscope webui/line.js), as on a 503 in_line.
LINE_HEADER = "X-KG-Line"
# An open workspace page sends its person in this header on each of its requests (kernelscope webui/kssession.js,
# serve/people.py PAGE_PERSON_HEADER), and the demo's pages name nobody, so a request with it is no demo's.
PAGE_PERSON_HEADER = "X-KScope-Page-Person"
# What the line says, by state, and to a newcomer whose network holds its share (Door._line_words). The page shows
# these words as the door sends them. {turn}, {idle} and {limit} are the room's times as _span says them.
LINE_TITLE = {"waiting": "The studio is full right now", "turn": "It is your turn",
              "idle": "Your seat went to someone who was waiting", "missed": "Your turn went to the next person",
              "limit": "Your seat went to someone who was waiting",
              "network": "Your seat went to someone on your network",
              "network_full": "Your network holds its share of the studio"}
LINE_TEXT = {
    "waiting": "You are number {place} in line for your own workspace.{demo} Keep this tab open to keep your place.",
    "turn": "Your workspace is ready. Open it within {turn}, or it goes to the next person in line.",
    "idle": "You had done nothing for {idle} when someone was waiting for a seat, so your seat went to them. Your "
            "kernels are kept.",
    "missed": "Your workspace was ready for {turn} but was not opened, so it went to the next person in line. Your "
              "kernels are kept.",
    "limit": "You had held your seat for {limit} or more when someone was waiting for one, so it went to them. Your "
             "saved kernels are kept.",
    "network": "Your seat had no action for {idle} when someone else on your network came, and your network already "
               "held as many seats as one network may, so your seat went to them. Your kernels are kept.",
    "network_full": "People on your network already hold as many seats and places in line as one network may.{demo} "
                    "This page asks again by itself and lets you in, or into the line when others wait, once one of "
                    "them leaves, or does nothing in their seat for {idle}."}
# A seated person's warnings before their seat goes at its limit (door_room.Room._limit), in the line's box over their
# workspace (line.js): the first from door_room.WARN_S before, its {left} counting down, and the last from
# door_room.LAST_WARN_S before. Each private reply to the warned person's workspace requests carries SEAT_ENDS_HEADER,
# the seconds left, so their open page asks LINE for these words. "Within": the seat may go sooner, as an idle one.
# A no-cache reply carries no header, so the ISA viewer shows no warning, and an agent shows none either
#. The serve's JSON answers say no-store, also beside a shared-retention studio's no-cache, so they carry it.
# The page reloads when the seat goes. Unbuilt source edits are kept in the browser and offered back at the next
# load, but unsaved Project-pane edits, unapplied SASS, the Launch pane's unsaved header module and a launch-plan edit
# still waiting for its save are lost then.
SEAT_ENDS_HEADER = "X-KG-Seat-Ends"
SEAT_TITLE = "Someone is waiting for a seat"
SEAT_SOON = ("You have had your seat for {held}. Within {left} it goes to the next person in line, if they still need "
             "one then. Apply your SASS edits and save your project before then. Your saved kernels are kept.")
SEAT_LAST = ("Within a minute your seat goes to the next person in line, if they still need one then. Apply your SASS "
             "edits and save your project now. Your saved kernels are kept.")
LINE_DEMO = " Look around this example kernel meanwhile."
# The demo's own words for a person in line, who is signed in already, in place of a visitor's: the line where a pane
# shows what the example does not hold (kernelscope webui/preview.js QUIET), and the Welcome's preview note
# (first_words.md's Welcome, :::preview). They are on the line's pages themselves (door_preview.Snapshot.in_line), so the page has
# them before it has asked anything.
LINE_QUIET = "Not part of this example. Your own workspace shows it once you have a seat."
LINE_WELCOME = ("While you wait for your own workspace, look around all of this example kernel. Building, running, "
                "profiling, editing and saving open in your workspace when it is your turn.")
LINE_ACTION = ("You are number {place} in line. Building, running and editing open in your own workspace when it is "
               "your turn.")
# the start of a turn's tab title, on the line's own page and on the demo's (line.js)
LINE_TAB = "Your turn - "
LINE_BUTTON = {"turn": ("take", "Open my workspace"), "idle": ("join", "Join the line again"),
               "missed": ("join", "Join the line again"), "limit": ("join", "Join the line again"),
               "network": ("join", "Join the line again")}
LINE_REFUSED = "The studio is full right now. You are number {place} in line for your workspace."
LINE_REFUSED_OTHER = "You do not have a seat in the studio now. Reload this page to see where you are."
LINE_REFUSED_FULL = ("Your network holds its share of the studio right now: people on it already hold as many seats "
                     "and places in line as one network may.")
# the demo's 429 to a person in line, whose requests are counted as theirs, not by address (Door._preview)
LINE_TOO_MANY = "Too many requests. Try again in a few minutes."
# What a browser drops when its person leaves, and when it signs in as someone else: the page's stored state
# (unbuilt edits, the Your Modal GPU link) and its cached replies. Not "cookies": that directive drops every
# cookie of the whole registrable domain and the browser's HTTP logins, so it would sign the browser out of a
# gateway in front, of another door on the same host and of unrelated apps on a shared domain. The door
# expires its own cookies by name instead (Door._gone_cookies).
CLEAR_SITE = ("Clear-Site-Data", '"cache", "storage"')
# The form of the random value a page sends with each log out and the door's yes echoes (Door._logout): 16 bytes
# as hex, as signout.js newNonce and ACCOUNT_HTML make it.
LOGOUT_NONCE = re.compile(r"[0-9a-f]{32}")
# A person may sign out this often an hour. Each sign-out is kept for two weeks and rewrites SIGNED_OUT, so a
# loop of sign-ins and sign-outs would otherwise grow the file and the door's work without bound.
SIGN_OUTS_PER_HOUR = 30
SIGN_IN_WRONG = "Wrong username or password."
SIGN_IN_LIMITED = "Too many failed sign-ins. Try again in a few minutes."
#: what the owner's first login asks for, which a page's script never holds (Door._owner_proof_refusal): a new owner
#: sign-in link, or the owner token
OWNER_PROOF_ASKED = ("Your first login asks for a new owner sign-in link. Use uv run deploy.py open on the studio's "
                     "machine and paste the link it prints, or paste the owner token. If this page has no field for "
                     "it, reload the page.")
OWNER_PROOF_WRONG = ("That is neither a new owner sign-in link of this studio nor its owner token. Use uv run deploy.py open "
                     "again and paste the new link it prints.")
#: The words of KernelScope's first messages, which its owner writes in studio/kernelscope/webui/first_words.md: the
#: door says the login page's (signin_page) and the sign-in dialog's refusal of a visitor's request (Door._gate), and
#: the page says the rest. Read once, when the door starts, so a release makes an edit live.
FIRST_WORDS = first_words.read()
#: what a page whose tab outlived its sign-in is told when it names someone other than the person signed in now
#: (Door._erase_own, Door._logout)
OTHER_SIGN_IN = "This page belongs to another sign-in. Reload it."
#: what a sign-up is told once its address has asked for too many names that were taken
SIGN_UP_TRIES = "Too many tries. Wait a few minutes, then try again."
#: all a suspended person is told, at sign-in and on any page: no reason, and no other person
SUSPENDED = "This account is suspended by the studio's owner."
#: what a sign-up is told while the owner has paused sign-ups, and once the studio holds the accounts it takes
SIGN_UPS_PAUSED = "Sign-ups are closed for now."
SIGN_UPS_FULL = "This studio has all the accounts it takes for now."
#: what the account page says to a person with no login whose sign-in is from before the door's move to its own key, on
#: {day}: such a session sets no login, because the owner token could have made it, and a login would outlast the old
#: key's window (Tokens.before_move). The steps go in the order that loses nothing: a
#: signed-in browser's sign-up goes straight in as itself, and once signed out nothing signs this person in again.
#: {invite} names the invite a door that takes no sign-up without one asks for.
BEFORE_MOVE = ("You signed in before this studio's update of {day}, and such a sign-in cannot set a password. To keep "
               "your work, first save each kernel's source files to your computer with the Watch files button above "
               "its source, then log out, sign up again with a password{invite}, and copy your kernels over.")
#: what a browser is told whose sign-up's claim names an account deleted or being erased (Door._claim_refusal)
CLAIM_GONE = "The account this browser made was deleted or is being erased, so this browser cannot be signed in to it."
#: what a sign-up's own reply says when a sign-out ended its claim while its account was made (Door._new_account)
SIGNED_OUT_MEANWHILE = ("Your account was made, but a sign-out came while it was being made, so this browser is not "
                        "signed in. Sign in with your username and password.")
#: the file in the door's folder whose presence pauses every sign-up (`kernelgod invite --pause`)
PAUSED_FILE = "signups_paused"
#: what a sign-up is told while the disk the door keeps its accounts on is under its floor (Door.signup_free_gib)
DISK_LOW = "The studio is short of disk space, so it makes no new accounts for now. Try again later."
#: what a sign-up over a limit is told (door_logins.Signups), by the limit; the invite keeps its use
SIGN_UP_LIMITED = {"signups_per_address_hour": ("Too many accounts were made from your network in the last hour. "
                                               "Try again later.", 3600),
                   "signups_per_address_day": ("Too many accounts were made from your network today. "
                                              "Try again tomorrow.", 86400),
                   "signups_per_minute": ("Many people are signing up right now. Try again in a minute.", 60)}
#: a sign-up whose use of its invite could not be written: no account, and the invite as it was
UNRECORDED_USE = "The studio could not record this invite's use, so no account was made. Try again in a minute."
#: what the join page says while it waits to send again a sign-up the door's limit on sign-ups a minute refused; the
#: page puts the seconds left in for {s}
SIGN_UP_AGAIN = "Many people are signing up right now. Your sign-up is sent again in {s} seconds."
INVITES_USED = "invites_used.json"
# The invites this door minted, so the owner can list them and withdraw an unused one (kernelgod invite --list,
# --revoke): each code's id (short_id), person, expiry, when it was minted, the sha256 of the code and whether it
# was withdrawn. Never the code itself. A withdrawal also goes in INVITES_USED, so it holds whatever becomes of this
# file.
INVITES = "invites.json"
# The owner's page mints an invite here, with the owner's session (the top bar's workspace popover, webui/wsdata.js).
INVITE = "/_kg/invite"
# The door's public invite (Door._public_set, `kernelgod invite --public N`): one ordinary sign-up invite whose link a
# visitor's Welcome shows, so anyone may register until the owner's limit of accounts is made. PUBLIC_INVITE, beside
# the registry, holds the owner's limit (null: off), the invite in place (its id in INVITES and its short code, or
# "" where the limit leaves no place) and the accounts the public invites before it made. The limit is that count
# plus the invite's uses, so it is raised by a new invite and never by changing one. A visitor's page asks for it
# at PUBLIC_INVITE_PATH (Door._public_ask), and PUBLIC_LABEL is the invite's note in the owner's list.
PUBLIC_INVITE = "public_invite.json"
PUBLIC_INVITE_SCHEMA = "kernelgod-public-invite@1"
PUBLIC_INVITE_PATH = KSCOPE_BASE + "/api/public_invite"
# A visitor's live check of whether a temporary account can be created right now (Door._visitor_state), queried when
# the preview loads and when Welcome opens so the Temporary account button disables with a reason before a click.
VISITOR_STATE_PATH = KSCOPE_BASE + "/api/visitor_state"
PUBLIC_LABEL = "public sign-up"
# The public invite is good until its places run out or the owner turns it off, and every invite has an end, so
# its own is this far off. A door that starts gives it to one in place that has less (Door._keep_public_open).
PUBLIC_INVITE_S = 10 * 365 * 24 * 3600
# The owner's page reads the public invite's counts and sets its limit here, with the owner's session (the workspace
# popover, webui/wsdata.js publicAsk), as it mints an invite at INVITE.
PUBLIC_PAGE = "/_kg/public-invite"
# A person's own invites (install.json person_invites, door_invites.py): the account page makes and withdraws them,
# at most this many times an hour for one person, as a failed sign-in is limited (Door._person_invite).
PERSON_INVITE_TRIES = 10
PERSON_INVITES_LIMITED = "You made or withdrew many invites in the last hour. Try again later."
CONSOLE = "/_kg/console"
CSRF_HEADER = "X-KG-CSRF"
MAX_BODY = 64 << 20
# The request bodies the door holds at once on their way to a backend (_frontdoor_proxy.BodyRoom). The door reads a
# body whole before it sends it on, so it bounds how much it holds. A body over BODY_ROOM_FREE counts in BODY_ROOM,
# and in its sender's share (Door._share), by the bytes of it that have arrived, until it has gone to the
# backend, so a body that is only declared, or comes slowly, holds no more than it has sent. One whose declared length
# finds no room beside what has arrived of the others is answered 503 at once, unread, with BODIES_BUSY, and one
# whose next piece finds none is answered so then (Door._read_counted). BODY_ROOM,
# BODY_ROOM_PER_PERSON and BODY_ROOM_FREE are the people front's numbers for what it holds behind the door
# (KernelScope's serve/people.py HELD_BYTES, HELD_BYTES_PER_PERSON and PARSE_MAX_BYTES), so a person's request to
# KernelScope meets the same limits at the door as behind it. Any other sender but the owner has a share of
# BODY_ROOM_PER_SENDER, one body of the largest size: a guest of a door that keeps no people, and a person's upload
# to the ISA viewer, which no front stands behind and which takes that much. So no one sender but the owner fills the
# room, whether their bodies arrive or are only declared. A body of at most BODY_ROOM_FREE is read as ever, and
# DOOR_MAX_CONNECTIONS of those are 128 MiB.
BODY_ROOM, BODY_ROOM_PER_PERSON, BODY_ROOM_FREE = 256 << 20, 16 << 20, 256 << 10
BODY_ROOM_PER_SENDER = MAX_BODY
BODIES_BUSY = "The studio is taking in as many uploads as it holds at once. Try again in a few seconds."
BODIES_BUSY_CODE = "bodies_busy"
# The answers the door holds on their way back from a backend count in a second room with the same numbers and shares
# (Door.answer_room), so a door busy sending answers never refuses an upload. A visitor's read and a public read have
# no share there, as they have none for their bodies, which the door reads before it relays them and never counts, so
# their answers count in the door's room alone. The door reads an answer to its end before it sends any of it, and an
# answer counts there by all the bytes the door holds of it now, once they are over BODY_ROOM_FREE. One the door gzips
# as it reads it holds its first bytes, up to _GZIP_WHOLE_MAX, whole until all of them are packed, and counts them as
# far as they fitted, with its compressed bytes. One it gzips whole counts its gzipped copy on top of it while both are
# held (_frontdoor_proxy._packed), so the two copies together decide whether it is over BODY_ROOM_FREE, and a page
# counts the door's scripts before they go in. Either way the compressor takes a quarter of a BODY_PIECE of the answer
# at a time, so none of its outputs reaches a BODY_PIECE, and each is counted before it is kept. An answer whose
# next piece finds no room is sent at once, from what the door holds of it, and the rest as it comes, as the door
# sends downloads (Door._proxy_stream). The piece that found no room was refused, so it is held uncounted until it is
# written, or packed when the door gzips the answer: at most BODY_PIECE past what the answer counts, or past
# BODY_ROOM_FREE when it counts nothing. Beside what it counts, the door holds per answer the spare room of the buffer
# it reads into (up to an eighth of what it holds) and, while it gzips, the compressor's state (about 256 KiB). Once
# such an answer streams, the door gives back what it counted of each piece once that piece is written, before it
# waits on the backend again, so it holds no more of the answer than the piece being written, the piece that found
# no room, and the first bytes of one it gzips until they are packed; and it gives the gzip stream all the compressor
# holds before each read of the backend (Z_SYNC_FLUSH), so the client can unpack all it has while the backend pauses.
# Its status, its other headers and its bytes are the same, but it goes out with Connection: close, and with the
# backend's Content-Length as a number unless the backend sent it in chunks or with a length http.client did not
# take, or the door gzips it. Without a length it goes to an HTTP/1.1 client in chunks, each written whole as it
# comes, the last of them only once the backend's answer has ended whole, and to an HTTP/1.0 client ended by the
# close. So a backend that cuts it short
# leaves it short, and seen as short, rather than a 502, and the backend waits while a slow client reads. An answer
# whose gzipped copy finds no room goes out plain, with its length, as to a client that takes no gzip, but to a client
# that takes no plain body (identity;q=0, or *;q=0 with identity not named) it goes out gzipped as it is packed, as
# above. A page the door rewrites whole (one that gets the shim, or a visitor's page of the viewer, which gets the
# retry script) cannot go out as it comes, and one that finds no room, as it is read, for the door's scripts or as it
# is gzipped, is answered 503 with ANSWERS_BUSY, or a visitor's read of the viewer with the visitor's busy answer
# (VISITOR_ISA_BUSY, a page that loads itself again for a page load); no page of ours comes near BODY_ROOM_FREE with
# its scripts and its gzipped copy, so none is ever counted. The door drops what it holds of an answer, and of the
# request's body, and gives their counts back before it writes such a 503, or a 502, which it writes only for a
# backend that failed before the client had a head, and so it does before each answer it writes in place of relaying
# a body (a 400 for a duplicate header, a 503 for a backend still starting or an erase, a 403 for a person suspended
# meanwhile); a client that does not take the head of an answer gets no other answer.
ANSWERS_BUSY = "The studio is sending as many long answers as it holds at once. Try again in a few seconds."
ANSWERS_BUSY_CODE = "answers_busy"
# Such a body is read in pieces of at most BODY_PIECE, each counted as it arrives. One with a sender's share (any but
# the owner's and their agents') must arrive whole within BODY_GRACE_S and a second for each BODY_MIN_RATE bytes of its
# declared length (a 64 MiB body: 60 s and 256 s, about 1.7 Mbit/s), or it is answered 408 with BODY_TOO_SLOW and the
# connection closed. So a sender who sends most of a body and then stalls holds its room that long at most, however
# slowly each read is fed inside the door's per-read timeout. Bodies are let in by what has arrived of the others, so when many
# arrive at once one may be answered 503 partway, where it used to be answered before it was sent.
BODY_PIECE, BODY_GRACE_S, BODY_MIN_RATE = 64 << 10, 60.0, 256 << 10
BODY_TOO_SLOW = "The upload arrived too slowly, so the studio stopped taking it in. Try again on a faster connection."
BODY_TOO_SLOW_CODE = "body_too_slow"
# After a reply to a body the door left unread, it takes in and drops what the client still sends of that body before
# it closes the connection (Door.finish). No read of it starts later than UNREAD_DRAIN_S after the reply, and none
# waits longer than UNREAD_IDLE_S for bytes, so the two together bound it. A connection closed over unread bytes is
# reset, and a client still sending, or a gateway in front, then often loses the reply. A gateway on this box has
# sent the whole body within milliseconds, and a body that takes longer than this to send still meets the close.
UNREAD_DRAIN_S, UNREAD_IDLE_S = 10.0, 1.0
# The one KernelScope path answered without a sign-in: a KernelBox bundle at the server's secret
# path, /kbox/bundle/<token>/<sha256>.tar.gz, which a user's install cell fetches for "My Modal
# GPU". The token (make_server's bundle_token, 64 hex digits) is the capability, because the sha256
# is public; the serve checks it again and sends only bytes that hash to the name. The request
# reaches the serve unsigned. Any other path, a wrong token included, needs a sign-in as before.
PUBLIC_BUNDLE = re.compile(KSCOPE_BASE + r"/kbox/(?:bundle/([0-9a-f]{64})/[0-9a-f]{64}\.tar\.gz"
                           r"|script/([0-9a-f]{64})/[0-9a-f]{64}/kbox_install\.py)")
BACKEND_TIMEOUT_S = 3600          # a ktime or a trace can run for many minutes
BACKEND_START_WAIT_S = 60.0       # a request to a backend still starting waits this long
# The connections the door holds at once, in all. One more is closed at accept, before any answer (_Server).
# Behind a gateway every client comes from 127.0.0.1, so there is no cap per address, and the host's gateway caps its
# own connections at 256, so behind it the gateway's cap bites first.
DOOR_MAX_CONNECTIONS = 512
# What a removal of a person's workspace, or of the person, must say, so a stray call removes nothing.
REMOVE_CONFIRM = "remove this workspace"
FORGET_CONFIRM = "forget this person"
ORPHANS_CONFIRM = "erase these workspaces"
# The subject of a code that signs in the owner (an installer's printed link), on any door.
OWNER_SUBJECT = "owner"

# Strip client auth, forwarding and actor-signature headers before proxying.
_DROP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
         "proxy-connection", "te", "trailer", "trailers", "transfer-encoding",
         "upgrade", "content-length", "host", "authorization", "cookie", "expect",
         "x-forwarded-for", "x-forwarded-host", "x-forwarded-prefix",
         "x-forwarded-proto", "x-kscope-actor", "x-kscope-actor-sig",
         "x-kscope-actor-ts", "x-kscope-seen", "x-kscope-seen-sig",
         "x-kscope-visitor", "x-kscope-visitor-sig", "x-kscope-visitor-ts", "x-kscope-busy", "x-kscope-temporary",
         "x-kg-account", "x-kg-close", "x-kg-edge-relay"}
# The longest backend answer the door gzips once it has read all of it (Door._proxy): in one gzip.compress call while
# the answer and the most its copy can be stay within BODY_ROOM_FREE, and a quarter of a BODY_PIECE at a time above
# that, each output counted before it is kept (_frontdoor_proxy._packed). A longer one is gzipped as it is
# read (_frontdoor_proxy._gzipped), so a long answer that its backend sends plain no longer sits whole in the door's
# memory beside its compressed copy, once per reader.
_GZIP_WHOLE_MAX = 1 << 20
_SINGLE_SECURITY_HEADERS = frozenset({"host", "origin", "x-kg-csrf", "authorization", "cookie"})


def _duplicate_security_header(headers_items) -> "str | None":
    """Return the lowercased header name if any single-value security header repeats."""
    seen: set[str] = set()
    for name, _val in headers_items:
        key = name.lower()
        if key in _SINGLE_SECURITY_HEADERS:
            if key in seen:
                return key
            seen.add(key)
    return None
# (x-kg-close is the door's own word to a gateway in front, CLOSE_HEADER, and x-kg-line its word to a page,
# LINE_HEADER, and x-kg-seat-ends its word to a warned seat's page, SEAT_ENDS_HEADER, which no
# backend gives)
_DROP_RESPONSE = {"connection", "keep-alive", "transfer-encoding", "content-length",
                  "content-encoding", "set-cookie", "x-kg-close", "x-kg-line", "x-kg-seat-ends"}

DOOR_SCHEMA = "kernelgod-door@1"
DOOR_KEYS = {"schema": str, "port": int, "serve_port": int, "viewer_port": int, "state_dir": str, "owner": str,
             "actor_key": str, "owner_actor": str, "backend_uid": int, "bundle_token_file": str,
             "forwarded_proto": str, "forwarded_for": bool, **dict.fromkeys(door_logins.SIGNUP_LIMITS, int),
             "signup_free_gib": int, "max_people": int, "max_people_per_day": int, "seats": int,
             **dict.fromkeys(door_room.ROOM_SETTINGS, int)}
DOOR_NEEDS = ("schema", "port", "serve_port", "viewer_port", "state_dir", "owner", "actor_key")
_KINDS = {str: "a string", int: "a whole number", bool: "true or false"}
_OWNER_ACTOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_PRINTABLE = re.compile(r"[\x21-\x7e]+")
_DOT_SEGMENT = re.compile(r"(?:\.|%2e){1,2}", re.IGNORECASE)   # ".", "..", or either with a dot percent-encoded
STANDALONE_HINT = "It is the <code>owner</code> key of the front door's config file on the server."


def _fd():
    """The frontdoor module. It holds the state a run changes (KSCOPE and VIEWER, which standalone_server sets, the
    visitor ISA turns, AUDIT_FILE) and the names a test replaces, so the _frontdoor_* modules read those through it.
    frontdoor.py registers itself under this name when it runs as a script, so a process has one such module."""
    return sys.modules["frontdoor"]
