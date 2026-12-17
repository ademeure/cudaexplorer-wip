# What a shared studio keeps for a person, and how it is deleted

This page is for the people and agents who change the front door or the KernelScope serve of a studio that
several people share. It lists everything the studio keeps for one signed-up person, where it is, and what
"Reset my data" and "Delete my account" do to each item. The code is `studio/cloud/door_erase.py`,
`frontdoor.py:Door._erase_own` (in `_frontdoor_auth.py`) and the people front in
`studio/kernelscope/src/lineinfo_split/serve/people.py` and `people_store.py`.

## Where this applies

Nothing in the release turns any of this on. The Modal studio that `deploy.py` installs runs its door without a
person registry, so it signs in only the owner and the owner's agents, and keeps none of the files below. A door
keeps people only when it is given a state folder, as `frontdoor.py serve --config FILE` does with the config's
`state_dir`. The rest needs more from whatever hosts the door:

- A reset or a delete needs the host's `Hooks` to set `erases_people` and to implement `remove_person_workspace`,
  `person_homes` and `revoke_agents`. The base `Hooks` in `_frontdoor_http.py` do none of these, so the account
  page then offers neither button.
- Temporary accounts need `frontdoor.make_server(..., temporary_accounts=True)` on a door that shows a public
  preview and erases people.
- The door snapshots (`door_backup.py`) and the rotation of the logs are jobs for the host's supervisor, which is
  not part of this tree. The times below that depend on them are the ones the code's defaults assume.

## Who a person is on disk

The door names a person by an id it draws, `p` followed by 12 lowercase base-32 letters
(`door_people.PERSON_ID_RE`), and signs them in to the serve as the user `guest-<id>`. A person who signed up also
has a username, which is the label of their registry entry too. Only the door's state folder joins the id to the
username. Everything else names a person by the id alone, so once a delete has removed the registry entry and the
login, a line that still holds the id holds no name.

## Who can sign in as a person

Only the person can. Every invite makes a new person, and so does every sign-in code the owner makes for anyone but
the owner. No link names a person who exists, so the door answers a login-code request that names one with 410
`no_person_link` (`_frontdoor_admin.py:_new_person`). An agent token that a person owns signs nothing in, because the
door's token table and the serve both leave such tokens out (`door_people.person_owned`,
`principal.person_owned`).

The door signs sessions with a key made from both its own `session.key` (mode 600, made at its first start) and the
owner token (`Tokens.use_door_key`), so whoever holds the owner token alone cannot make a person's cookie. Sign-up
invites and their short codes are still signed with the owner token's key, so a link already sent keeps working.
No cookie that the owner token's key alone signed signs anyone in, and no person's session whose sign-in is older
than the door's move to its own key counts (`own-key.json`, `door_people.door_moved_at`).

So a person who has no password, such as one who came by an invite link and never set one, is signed in for at most
14 days (`PERSON_MAX_S`), and after that nothing signs them in to their workspace again. They keep it by setting a
username and a password on their account page while they are signed in.

## The inventory

Door paths are relative to the door's state folder. `<people>` is the people front's folder of personal workspaces.

| What | Where | Reset | Delete |
|---|---|---|---|
| Registry entry: id, username as label, creation time | `people.json` | kept | removed, so every session of theirs ends at once |
| Login: username, salt, scrypt hash and its parameters | `logins.json` | kept | removed, so the username is free for a new sign-up |
| Session and device cookies | signed values in the browser, nothing on the server | kept, still valid | worthless once the entry is gone, and cleared in the browser that asked |
| A sign-up's claim: the sha256 of the browser's `__Host-kg_signup` cookie, the id the sign-up made, its network and its expiry, at most 10 minutes after the sign-up (`CLAIM_COOKIE`, `CLAIM_S`) | the door's memory only | ended | ended, so it signs nobody in |
| A session they signed out of: the sha256 of the session's subject and when to forget it, with no id and no cookie | `signed_out.json` | kept | kept until it is forgotten |
| A used invite: the code's sha256 and its count, with no id | `invites_used.json` | kept | kept, because a used invite stays used |
| Invite list rows: the id among a sign-up invite's people, as the maker of a person's own invite, or in the row of an invite that named them, and the owner's note on a sign-up invite | `invites.json` | kept | the id and any row naming them removed, the count kept; once nobody a sign-up invite made is left, its note goes and its time of use becomes a bare mark that it was used |
| Their own invites: the id, how many more they may make, how many of theirs made an account, and the sha256 and expiry of each open one (`door_invites.py`) | `person_invites.json` | kept | their open invites withdrawn at once, and the row removed when the erase ends |
| A suspension by the owner: the id and when | `suspended.json` | kept, because a reset keeps the account | removed |
| A pending erase: the mode only | `erasing/<id>.json` | removed when done | removed when done |
| A temporary account's mark: the id (`door_temporary.py`) | `temporary.json` | a temporary account has no reset | removed once its erase is done |
| A temporary account's last action and last presence ping | the door's memory only | a temporary account has no reset | gone with the account's row |
| Their seat or place in the door's line: the id and its state, with no time and no address (`door_room.py`) | `room.json` | kept | dropped at the room's next look, because the room drops anyone the registry no longer holds |
| The network a person in the room came from, an IPv4 address or an IPv6 /48 | the door's memory only | kept | dropped with their place in the room |
| Copies of the door's files above | `door-snapshots/<UTC time>/`, folders mode 700 and files 600 (`door_backup.py`) | kept | gone once no snapshot older than the delete is kept: by default a snapshot an hour and 48 kept, so within about 49 hours while snapshots are taken. A restore of an older copy brings the entry and the login back |
| Workspace: kernels, versions, runs, builds, sweeps, every cache, the activity clock and the settings the person keeps on the studio | `<people>/<id>/` | removed, then the starting kernels are built again | removed |
| A waiting run's snapshot: what the run was submitted with, what its follow job polls the batch with, hard links to the h5 files its inputs were read from, and its outputs while it waits to be filed (`serve/run_snapshots.py`) | `<people>/<id>/work/.run-snapshots/<name>/<run id>/`, files 0o600 in 0o700 folders, removed when the run's result is written, on its cancel or failure, and at the serve's next start for one that no run owns | removed with the workspace | removed with the workspace |
| A parked home that a removal left | `<people>/.trash/<id>/` | removed | removed |
| Removal note and prepared mark | `<people>/.removed/<id>.json`, `<people>/.prepared/<id>` | removed | removed |
| The owner's hold on a suspended person's workspace: an empty file | `<people>/.held/<id>` | kept, with the suspension | removed |
| Share links: one row each by id, with the link's token, the kernel's name and when it was made and expires, beside the copy of the build it shares and the keyed tags of its guests of the last hour (`serve/person_links.py`) | `<people>/.share-links/` | removed | removed on a delete or a suspension; on a temporary account's expiry, detached instead (the person's id cleared), so the link lives out its 7 days without naming anyone |
| Hourly budget: the times of their builds and shared-GPU runs in the last hour | `<people>/.person-budget.json` and the front's memory (`serve/person_budget.py`) | kept, each time gone an hour after it was counted, so a reset does not refill the budget | removed |
| Access record: the totals of their builds, GPU runs, GPU seconds and time used, and when they first and last used the studio | `<people>/.person-usage.json` and the front's memory (`serve/person_usage.py`) | kept, as the owner's record of their use | removed |
| The owner's activity log: one line per operation with its kind, times, CPU and GPU seconds, queue counts and outcome, and no id, name, kernel, path or anything a person sent, so no line can be tied to a person or to another line of theirs (`serve/activity_log.py`); at most 4 MiB a day, days past 30 removed | `<people>/.activity-YYYY-MM-DD.jsonl`, and the front's memory until each line is written | kept, naming nobody | kept, naming nobody; the front forgets the person's unwritten operations at once |
| The owner's live view: operations under way, the day's newest 1,000 finished lines, a random number per person that is drawn again each UTC day and at each start, and counts of active people and networks (`activity_log.LIVE_FILE`) | `<people>/.activity-now.json`, replaced every few seconds and removed when the front closes | kept, naming nobody | the front forgets the person's number and lines at once |
| Request rate: how many requests they may still send at once (`serve/person_rate.py`) | the front's memory only | kept until the front stops or the table is swept | removed |
| Lifetime lock: an empty file named by a hash of the home's path | `<people>/.lifetime-<hash>.lock` | removed | removed |
| The person's serve, its processes and its cgroup | the people front's children | stopped before anything is removed | stopped before anything is removed |
| KernelBox sessions the serve had open | `<people>/.remote-sessions/`, parked by the removal | closed, then removed, within seconds while KernelBox answers | the same |
| Agent tokens the person owns, which sign nothing in | the host's settings, the door's token table and the serve's copy | kept | revoked first through `Hooks.revoke_agents`, so they open nothing |

What stays after a delete names nobody:

- **Log lines.** The door's audit lines (`frontdoor.audit`), the serve's `[people]` lines, the root call log's
  rows and KernelBox's run lines (`client=k-...`, an HMAC of the id under `<people>/.kbox-client-key`) name the id,
  never the username, and after a delete nothing joins that id to a name. How long they live is the host's log
  rotation.
- **The hourly budget after a reset.** It keeps the id and the times of the builds and GPU runs counted in the last
  hour, and drops each time an hour after it was counted. It stays because a reset needs only the password, and
  removing it would refill the budget. A delete removes it at once, and so does a switch of the people folder away
  from personal retention as the serve starts (`check_people_policy`).
- **The access record after a reset.** It keeps the id and the totals of the person's use, nothing they made or
  sent, and goes at a delete or a switch away from personal retention, as the budget does.
- **Memory tables.** The door's failed sign-in counts by username age out within 10 minutes, and KernelBox's
  per-client queues and rate buckets age out or go at its restart.

What a delete cannot reach:

- **A studio that once kept one shared workspace.** Work a person did then is in the root store under the user
  `guest-<id>`, mixed with everyone's, and the delete does not remove it.
- **Another KernelBox.** An installation whose `personal_kbox` names a KernelBox elsewhere sends the person's GPU
  runs there under the `k-...` id, and that server's records are its owner's.

A person's saved records name the KernelBox endpoint a call went to by `endpoint_id`, an HMAC of its URL, never the
URL (`studio/kernelscope/src/lineinfo_split/saved_endpoint.py`). Their serve digests under a key that its front
derives from the installation's key and their id, so no file of theirs holds a key. The installation's key is
`~/.config/kernelscope/endpoint-key`, mode 600, outside the studio's data, and the Modal studio takes it from the
Secret `<app>-endpoint-key` at each start ([AGENT_REFERENCE.md](AGENT_REFERENCE.md#pitfalls)).

## The captcha

The captcha (`door_challenge.py`) gives a pass for one password try or one temporary account. Temporary accounts
need a pass only where the host turned the captcha on, always or only while the server is loaded, in the
`.temporary-captcha` file beside the registry (`door_temporary.challenge_switch`). A password needs a pass after a
failed login. While the door's mark on a network lasts, a password try from it needs a pass unless the door
verifies the browser's `kg_known` cookie for that login. A wrong password renews the mark for `OWED_S` (an hour).

A network is the door's `wide_network_of` key, an IPv4 address or an IPv6 /48. Where the door sees no public client
address, a failed sign-in never asks for a captcha, and such visitors share a door-wide limit of 240 pictures a
minute, so a door behind a trusted proxy should set `forwarded_for`.

The visitor sees a server rack (`door_rack.py`, 720 by 960 pixels) with one cable hanging below its empty port and
clicks the cable. A click counts within 48 picture pixels of it. The arrow keys move a marker and Enter clicks.
There is no version for people who cannot see the picture, who can sign in with a token, a sign-in link or a
browser that has signed in before. A wrong click closes the captcha to its network for 10 seconds. This is a speed
bump, and the sign-in, sign-up and seat limits run first and remain the real defence.

`POST /_kg/challenge` hands out a picture or checks one click. The page sends the resulting `X-KG-Pass` on one
`POST /_kg/temporary` or password `POST /_kg/login`, which spends it even on failure. Pictures and passes expire
after two minutes, each network may get 20 pictures a minute, and the door keeps at most 4,096 of each. All of it
stays in memory and disappears at a restart. The door keeps no clicks and joins no name to a picture.

## Temporary accounts

A door that shows a public preview and erases people can offer a visitor a temporary account
(`frontdoor.py:Door._temporary`, `door_temporary.py`), unless its `registration` is `invite`, where a visitor
with no invite only compiles. It is an ordinary person in `people.json` with an empty label
and no login, signed in in that one browser, so the serve gives it a workspace of its own. It counts as an account in
every limit on sign-ups, and while the server is busy the door marks its requests (`BUSY_HEADER`) and the people
front refuses its builds, actions and GPU runs with 429 `box_busy`. Creating one is refused when sign-ups are paused
or capped, the disk is low, the server is busy, or every seat is taken (`503 seats_full`), and
`GET /lineinfo/api/visitor_state` reports this so the page can disable the button.

`temporary.json` (mode 600) marks the id before the registry entry is written, so no account is left unmarked. The
door keeps the time of its last action in memory, and every request of the person's or their agent's moves it
(`Door._count_action`), except a short list of non-actions that pages and the gateway send by themselves
(`Door._no_action`), such as the presence ping, the page's polls and a log out.

An open tab pings `/_kg/presence` every minute (`PRESENCE_EVERY_S`), and a tab counts as open while the door has had
a ping in the last 5 minutes (`PRESENCE_FRESH_S`). A ping is no action. One hour after the last action, or two
hours while a tab counts as open, a door thread that looks once a minute deletes the account with the `expire` erase
mode: the same erase as a delete, except that its share links are detached rather than revoked. A door that starts
gives each temporary account a whole hour from its start, on a clock that no step of the wall clock moves.

The person can delete it sooner with "Delete my account" on the account page, confirmed by typing "delete" because
there is no password, or with the studio's "Log out and delete it". Setting a username and a password keeps it: the
login is written first, then the mark goes, and from then on it is an ordinary account.

## How an erase runs

1. The person opens their account page (`/_kg/account`) or the account box in the studio's top bar
   (`studio/kernelscope/webui/account.js`, with the log-out dialog in `signout.js`), chooses "Reset my data" or
   "Delete my account", and types their password again. The page names the person it showed, and the door refuses
   with 409, before it checks the password, an erase that names someone other than the person signed in now. The
   door takes only a same-origin JSON post, checks the password as a sign-in does, and counts wrong ones against the
   same limits (10 per client address and 30 per username in 10 minutes). Nothing else starts an erase: no agent
   token or MCP call reaches it, and the owner's console reaches only the owner's forget, which is a delete.
2. The door writes `erasing/<id>.json` before its first step, and from then on answers that person's requests
   with 503, so nothing of theirs is written back.
3. A delete revokes the agent tokens the person owns, then removes the registry entry, then the login, so the
   person is signed out everywhere and the username is free before the workspace goes.
4. The door asks the serve to erase the workspace (`Hooks.remove_person_workspace`). The serve stops the person's
   serve and its process tree, parks the home under `.trash`, erases it without following any link
   (`items.erase_workspace`, `erase_tree`), and removes the note, the prepared mark and the lifetime lock. Every
   path comes from the id, which the door took from the signed session and never from the request.
5. The door removes the record. After a reset it builds the starting kernels again, so the person lands where a
   new sign-up lands.

Every step is safe to repeat. If the serve does not answer, the record stays and the door's erase thread tries
again every 30 seconds (`door_erase.RETRY_S`) and at every start, so an erase is never left half done. A
workspace whose id the registry no longer holds is erased only when the owner asks (`Erasing.orphans`), never at a
start, because a registry moved aside would make every live person look like one.

The owner keeps their account, because the studio's invites, console and updates all depend on it.
