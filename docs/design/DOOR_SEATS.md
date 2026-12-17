# Seats at the front door

Status: built, in the front door that keeps a person registry. A door with `seats` set lets at most that many
signed-in people work at once. Everyone else who signs in gets a place in line, the preview demo while they wait (when
the door shows one), and their workspace when a seat frees, so nobody gets a bare error or a hung page because the box
is full. A door has no room unless it is given a number of seats. The standalone door (`frontdoor.py serve --config`)
reads `seats` from its config and defaults to 0, which seats everyone. The room also needs a writable registry. The
door's general design is in [DOOR_IN_FRONT.md](DOOR_IN_FRONT.md), and the sign-up that makes the people who take
seats is in [INVITE_LINKS.md](INVITE_LINKS.md).

The code is `studio/cloud/door_room.py` (the room: `Room.enter`, `ask`, `take`, `join`, `leave`, and the bookkeeping
in `_tend`, `_arrive` and `_limit`), the door's handlers in `studio/cloud/_frontdoor_preview.py` (`Door._unseated`,
`_in_line`, `_line`, `_line_words`), the words in `studio/cloud/_frontdoor_consts.py` (`LINE_TITLE`, `LINE_TEXT`,
`LINE_BUTTON`, `SEAT_SOON`, `SEAT_LAST`, `LINE_REFUSED*`), and the page side in `studio/kernelscope/webui/line.js`.

## Why the door counts seats

Only the door knows who a person is, because it checks the signature of a `kg_session` cookie against its registry.
A proxy in front sees connections, and behind some proxies every client arrives from one address. So a seat belongs
to a person id, never to a connection or an address, and one person holds one seat or one place however many tabs,
browsers or agents they use. A forged or missing cookie is no one at the door, so it gets the preview or the sign-in
page, and never a seat or a place.

## Who takes a seat

A signed-in person takes one when the door would pass a request of theirs to the serve: a path under `/lineinfo/`,
under `/isa/`, or `/mcp`. Their agents (a Bearer token the door maps to the person) share the person's seat. An agent
has no button to press, so its work at its person's turn takes the seat, and its work while they are away puts them
back in line. The owner, the owner's agents, the door's own pages and the bundle path never take one.

## The four states

| State | What it means | How it ends |
|---|---|---|
| seated | requests pass to the serve | sign-out; no action for `seat_idle_minutes` while someone waits (away, idle); the time limit while someone waits (away, limit); or a newcomer of the person's network past its share while the seat is idle (away, network) |
| waiting, place k | in line, first come first served | a seat frees (turn); or no ask for 2 minutes (`LINE_KEEP_S`), which drops them from the room |
| turn | a seat held for this person for `turn_seconds` | the person presses Open (`Room.take`), so seated; or no press, so away (missed) |
| away | a seat or turn lost as above | the person presses Join (`Room.join`) or their agent works, so back at the end of the line; 30 minutes (`AWAY_KEEP_S`) after their line page last asked, a visit comes in as anyone new |

The settings are keys of the door's config, and `door_room.ROOM_SETTINGS` maps each to the room's argument:

| Setting | Default | Meaning |
|---|---|---|
| `seats` | 0 (no room) | how many people work at once |
| `seat_idle_minutes` | 3 (`SEAT_IDLE_S`) | an idle seat goes to someone waiting after this long without an action |
| `turn_seconds` | 90 (`TURN_S`) | how long the first in line has to take a freed seat |
| `seat_limit_minutes` | 60 (`SEAT_LIMIT_S`), 0 for no limit | a seat held this long goes to someone waiting, after warnings |
| `seats_per_network` | 2 (`PER_NETWORK`), 0 for no cap | seats, turns and places one network's people hold together |

Each must be a whole number of at least 1 (0 allowed for the limit and the share). A whole number below that keeps
the default, and the door's audit log says so with a line that starts `DEFAULT <name>` (`door_room.settings`).
`_frontdoor_consts.SEATS` (20) is the size meant for a hosted install, but no caller in this tree passes it.

The rules that move people:

- A seat is taken back only while someone waits, so a quiet studio moves nobody, except that a newcomer whose network
  holds its share takes back that network's idle seats (below).
- **The time limit** (`Room._limit`) counts from when the person took the seat. While someone waits, idle seats go
  first, the longest idle first. Then, for each person still short of a seat, the seat held longest among those
  within 10 minutes of the limit (`WARN_S`) is warned, and it goes 10 minutes after that first warning, with a
  second warning 1 minute before (`LAST_WARN_S`). A warning clears once nobody is short of that seat any more, and a
  later wait warns afresh, so no seat goes at its limit without 10 minutes' notice. A limit under 10 minutes
  therefore acts as 10. While nobody waits there is no warning, and a person keeps the seat however long they work.
- **Warnings reach the open page.** While a seat is warned, the door's private replies to the person's workspace
  requests carry `X-KG-Seat-Ends` (the seconds left, `SEAT_ENDS_HEADER`). `line.js` then asks `/_kg/line`, whose
  answer holds the warning's words, and shows them in a box over the workspace. A reply marked `no-cache` carries no
  header, so a person who works only in the ISA viewer gets no warning, and an agent shows none either. The seat
  still goes at its limit.
- **A page's own polls are not actions** (`_frontdoor_http._page_poll`, a copy of the serve's
  `serve/people.py page_poll`): a GET of `/api/activity` without `wait`, of `/api/kernel_open`, or of
  `/api/status`, `/api/import_events`, `/api/gpu_queue` or `/api/gpu_warm` with `X-KScope-Poll: 1`, and the POST of
  `/api/page_settings` with that header. A poll keeps a place in line but never keeps a seat busy. A poll from
  someone the room does not hold takes a seat only when one is free that nobody waits for, and that seat counts as
  idle from the start, so it goes first to the next person who comes.
- **Away pages keep asking** once a minute, and each ask keeps the person away (`Room.ask`). So a tab left open does
  not rejoin the line by itself and take a turn from people who wait. Only a page that stops asking lets the room
  forget them, 30 minutes after its last ask.
- **Leaving.** A sign-out frees the seat at once (`Door._logout` calls `Room.leave`). A delete, a forget or a
  suspension frees it within a second, because `_tend` drops anyone the door no longer lets in (`present`). The room
  does its bookkeeping at most once a second (`TEND_EVERY_S`), on the next call, and runs no thread besides the save
  timer.
- **Temporary accounts** reserve a seat before their registry entry is written (`Room.reserve_seat`, then
  `confirm_seat`, or `leave` when the account could not be made). While no seat can be had at once
  (`Room.can_seat_now`), the door refuses new temporary accounts with 503 `seats_full`, or `network_full` past the
  network's share, and `GET /lineinfo/api/visitor_state` gives the same answer before the visitor clicks
  (`Door._temporary_refusal`).

## One network's share

Accounts are cheap to make, so without a share one client could hold every seat and the front of the line. Where the
door is told client addresses (`forwarded_for`), the people of one network hold at most `seats_per_network` seats,
turns and places together. A network is an IPv4 address or an IPv6 /48 (`door_logins.wide_network_of`), because one
person can get a whole /48 from a free tunnel.

- Every seat counts toward the share, idle or not, because a held person is never checked against the share again.
- A newcomer whose network holds its share takes back that network's seats idle for `seat_idle_minutes`, the longest
  idle first, and only as many as bring the network under its share. Their holders are away (network). A seat of
  another network, or one in use, is never taken back.
- A newcomer for whom that is not enough gets `network_full`, and the room keeps nothing of them. Their line page asks
  again every 20 s and lets them in once the share has room.
- A client the door cannot place (no forwarded address, or one that is not global, such as a loopback, private or
  tailnet address) is never counted, because one count for all of them would cap the whole door at 2.
- Networks live in memory only, never in `room.json`, so client addresses never reach the disk. After a restart each
  person counts for the network of their next request.
- People behind one public IPv4 address, such as a classroom or a carrier's NAT, share its 2. The owner raises
  `seats_per_network` for them.

## What a person without a seat gets

- Their own browser gets the preview demo (`door_preview.Snapshot.in_line`), its pages marked `data-kg-line="1"` and
  naming the person (`door_preview.for_person`). `line.js` puts the line's box over the demo, and every demo reply
  carries `X-KG-Line: 1`. The demo's reads are counted under `person:<id>`, not the client's address, and past its
  limit the answer is 429 with `LINE_TOO_MANY`. A read the demo does not hold gets a 401 with the code
  `preview_sign_in`, which the page shows as its quiet line (`LINE_QUIET`). The preview's prompts switch to the
  person-in-line wording while `KLine.on()` is true (for example `preview.js LINE_SIGN_IN`).
- Their agent and their open workspace page never get the demo, because the page sends its person in
  `X-KScope-Page-Person` (`kssession.js`). Both get 503 `in_line` with `Retry-After: 10` and the state, place and
  words, and the page reloads into the demo on it.
- With no preview shown, a page load gets a 302 to the door's waiting page `/_kg/line` (`LINE_HTML`), and anything
  else gets the same 503.

`GET /_kg/line` answers the person's state as JSON from memory: `state`, `place`, `left_s` or `why`, the words
(`title`, `text`, `button`, `press`, `action`, `lost`, and `tab` at a turn) and `again_s`. That is 5 s at a turn or for
places 1 to 10, 20 s further back or while the network holds its share, and 60 s otherwise. At a turn the text gives
the time left rounded down to 5 s, because a hidden tab may learn of its turn late. `POST /_kg/line` with
`{"take": true}` or `{"join": true}`, from the same origin, is the box's button.

Every answer to a person without a seat carries `X-KG-Close: 1` and closes its connection, so people who wait hold no
connection between their asks. A proxy in front that honours the header closes the client's connection too. The door
drops any backend's copy of `X-KG-Close`, `X-KG-Line` and `X-KG-Seat-Ends`, so only the door sends them.

## Restarts

The room is written to `room.json` beside the registry (mode 600, atomic) within a second of each change
(`SAVE_AFTER_S`) and flushed when the door stops. A door that starts reads it back, keeps only people the registry
still holds, and starts every clock again, so seats and places survive a restart but every seat's time limit starts
over. A file it cannot read is reported on stderr, and the room starts empty. A restart with fewer seats seats the
first of its people again and puts the others at the front of the line, in their order.

## Load shedding

Seats bound how many people work at once, but a few heavy builds can still load the box. A door made with
`sheds_load=True` therefore refuses new accounts and visitors' builds with 503 `box_busy` and `Retry-After: 120`
while the box is busy (`studio/cloud/door_load.py`). People who already have an account work on. The box counts as
busy while the 1-minute load average is at least 1.5 per CPU (`LOAD_PER_CPU_MAX`), while available memory is under
15 % (`MEM_AVAILABLE_MIN`), or while the `people/` cgroup, where present, passes 7/8 of its cap
(`PEOPLE_MEM_MAX_SHARE`) or records a new out-of-memory kill. The busy state holds for 120 s after readings recover
(`HOLD_BUSY_S`), the door reads `/proc` and the cgroup at most every 2 s, and a file it cannot read never counts as
busy, because the rule only sheds load. No caller in this tree sets `sheds_load`, and the Modal studio's door does
not shed load, because its container's `/proc` says nothing of the box its work runs on.

## Known limits

- A restart gives every seated person their full time limit again, and a warning given before it is gone after it.
- A waiting person counts until their place lapses, 2 minutes after their page last asked, so a seat can go to
  someone who just closed their tab, whose turn then lapses unpressed.
- A waiter whose place keeps lapsing and coming back clears the seat's warning each time, so that seat may never go at
  its limit.
- When a seat goes the page reloads. Unbuilt source edits are kept in the browser and offered back, but unsaved
  Project-pane edits, unapplied SASS, the Launch pane's unsaved header module and a launch-plan edit not yet saved are
  lost. The warnings say to apply SASS edits and save the project.
- A background tab asks at most once a minute, so it may learn of a 90-second turn late, and a phone that freezes a
  tab for more than 2 minutes loses the place.
- One network's share holds a client with many networks to 2 for each of them, not to 2 in all.
- The owner is not told when the share refuses someone.
