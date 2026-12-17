# Invite links: a link leads to a sign-up with a username and a password

Status: built, in the front door that keeps a person registry (the standalone door, `frontdoor.py serve --config`).
The owner makes an invite link for one person or for many. A person who opens it chooses a username and a password,
gets a workspace of their own, and from then on signs in with that username and password in any browser. There is no
email and no password recovery, so a person who loses their password asks for a new invite and starts a new
workspace. The door's general design is in [DOOR_IN_FRONT.md](DOOR_IN_FRONT.md).

The code is in `studio/cloud/`. `_frontdoor_tokens.py` signs the codes (`Tokens.mint_signup`, `short_signup`) and
holds the sign-up claims (`ClaimTable`). `_frontdoor_signup.py` handles the join page, the sign-up and the invite
list (`Door._join`, `_signup`, `_new_account`, `_claim_begin`, `_redeem_claim`, `_invite_rows`, `_revoke_invite`).
`_frontdoor_auth.py` handles password sign-in, the account page and the failure counts (`_password_sign_in`,
`_account`, `_password_try`, `_token_try`). `door_logins.py` stores logins and holds every limit on guessing and on
sign-ups, `door_invites.py` keeps people's own invites, and `_frontdoor_pages.py` holds the join and sign-in pages
(`JOIN_HTML`). Constants are in `_frontdoor_consts.py` unless another file is named.

## 1. The flow

1. **The owner makes a link**, with `frontdoor.py invite --config FILE [--uses N] [--days 1..7] [--label NOTE]
   [--base URL]` (which posts to the owner API `/_kg/api/login-code`), or with **Invite** in the owner's workspace
   popover (`studio/kernelscope/webui/wsdata.js`, which posts to `/_kg/invite` with the owner's session). A link is for
   1 person unless the owner says more, and for at most `INVITE_USES_MAX` = 10,000, the registry's own limit
   (`door_people.PEOPLE_MAX`), so no link is ever open to everyone. The label is the owner's note of whom it is for.
   Nobody is made yet.
2. **The code** is `<expiry>.<nonce>.u<uses>.<mac>` (`Tokens.mint_signup`): an 18-byte random nonce and an HMAC-SHA256
   over the expiry, nonce and number of uses, as kind `signup-code`, under `Tokens.signup_key`, which the owner token
   derives. A restart therefore neither voids a code nor changes its meaning. A code waits at most `INVITE_MAX_S`
   (7 days). The door's public invite (`PUBLIC_INVITE_S`, 10 years) is the exception, because it lasts until its places
   run out or the owner turns it off. The link is the door's address followed by `/_kg/join#<code>`, so the code sits
   in the URL fragment and never reaches a server log, a proxy or a `Referer` header.
3. **The short code** is what links actually carry: `i` and 26 base64url characters, which encode the invite's 6-byte
   registry id and a 13-byte tag (`Tokens.signup_alias`). The tag is an HMAC under the same key over
   `signup-alias:<id>:<sha256 of the long code>`. The door finds the row in `invites.json` by the id, recomputes the
   tag, compares the whole code in constant time (`Door._find_signup_invite`) and then treats it as the long code, so
   the two forms share every use, the withdrawal and the expiry. A short code lives only as long as its row: restoring
   an older `invites.json` makes the short links of invites it lacks invalid, while their long codes still work.
4. **The sign-up.** The join page reads the fragment, removes it from the address bar, and posts the code, a username
   and a password to `/_kg/join` as same-origin JSON. The door checks the invite's signature, expiry, withdrawal and
   remaining uses (`Door._invite_state`), then whether sign-ups are paused or capped (`_signups_closed`), whether the
   disk is low or the box busy (`door_load.py`), the username, the sign-up limits and the password. It then makes the
   person, labelled by their username, stores the login, records the use in `invites_used.json` before it answers,
   and sets the session cookie `kg_session` (`HttpOnly`, `Secure`, `SameSite=Lax`, two weeks, `PERSON_MAX_S`). A use
   that cannot be recorded undoes the person and the login. A refused username or password leaves the invite as it
   was and keeps the form.
5. **Sign-in.** `/_kg/login` takes a username and a password as same-origin JSON (`Door._password_sign_in`) and gives
   the same session, so a person's workspace and serve name (`human:guest-<id>`) are the same in every browser.
6. **A new workspace** gets the starting kernels (`studio/kernelscope/src/lineinfo_split/starting_kernels.py`), built
   in the background from the moment of the sign-up.

A door started with `registration="open"` under a public preview also takes sign-ups with no invite
(`Door._signup_open`), with every check above except the invite's. The owner pauses all sign-ups with
`POST /_kg/api/signups {"paused": true}`, which writes the flag file `signups_paused` in the door's folder, so it holds
at once and across restarts. The door's settings `max_people` and `max_people_per_day` cap the accounts in all and in
any 24 hours, and a sign-up past either gets 503 `signups_full`.

## 2. Logins

The rules live in `door_logins.py`:

- A username is 3 to 32 letters, digits, `-` or `_` (`USERNAME_RE`). Usernames are unique without regard to case, and
  the names in `RESERVED` (`owner`, `admin`, `root`, `support` and the like) are the owner's alone. A username that is
  already another person's label is refused too, because a new person's label is their username.
- A password is 10 to 1,024 characters (`PASSWORD_MIN`, `PASSWORD_MAX`), and there is no other rule. The upper bound
  caps what one sign-in costs to hash.
- `logins.json` sits beside `people.json` in the door's state directory (file mode 600, directory mode 700, written
  whole and synced). Each row holds the username, whose login it is (a person id or `owner`), a random 16-byte salt,
  the 32-byte scrypt hash and the parameters that made it: `n` = 32,768, `r` = 8, `p` = 1 (`SCRYPT_*`), so each hash
  takes 32 MiB and about 0.1 s. The parameters are stored per row so they can rise later and old rows still verify.
- At most two hashes run at once (`_HASHING`), so a burst of sign-ins costs 64 MiB. A password waits at most
  `HASH_WAIT_S` (10 s) for a slot, and at most `HASH_HOLD_MAX` (256) passwords may be hashing or waiting at once, so a
  further one is refused at once with 503 `busy`.
- An unknown username is checked against a decoy hash (`Logins.verify`), so a wrong username and a wrong password
  cost the same work and get the same answer. The password is never stored, logged or put in a URL.
- A logins file that is not as the door wrote it refuses the start, because starting empty would let anyone with an
  invite take a name whose holder then could not sign in.
- Nothing resets a password, and the owner has no call that does. A person who loses theirs gets a new invite, and
  the owner removes the old workspace with `POST /_kg/api/person-forget`, which also frees the username.

**No link signs in a person who exists.** Every invite makes a new person, and a login-code request that names a
person gets 410 `no_person_link`. Sessions are signed with a key mixed from the door's own key and the owner token's
(`Tokens.use_door_key`), so the owner token alone cannot forge a person's cookie, while a new owner token still ends
every session. Sign-up codes keep the owner token's key, so links already sent still work. A signed-in person who has
no login yet may set one, once, on `/_kg/account`.

## 3. The owner's login

The owner signs in on the same page. `frontdoor.py owner-link --config FILE` prints a one-time link,
`/_kg/login#code=<code>`, good for `CODE_MAX_S` (10 minutes). The owner then sets a username and a password on
`/_kg/account`. The first login asks for proof that only the owner holds (`owner_proof`): a fresh owner link or the
owner token. A right owner code is not counted, and anything else counts as a try at the owner token. A later change
asks for the current password (`password_now`), which counts as a sign-in try. Only the owner token makes an owner
sign-in link, so the browser session is refused one (`owner_link_by_token`). As a result, a script running with the
owner's browser session cannot leave itself a way back in.

Setting the owner's login, the first time or again, ends every owner session and every owner sign-in link made
before it (`Logins.owner_since`, checked in `Door._session` and `Tokens.check_code`). Changes are dated at least a
second apart, so two changes in one second each end what came before.

## 4. The owner's invite list

- `GET /_kg/api/invites` lists `invites.json` (beside the registry, mode 600): each invite's 12-hex id, when it was
  minted, its expiry and its state (open, used, withdrawn or expired). A sign-up invite's row also holds its number of
  uses, the owner's note and the people who signed up with it. It never holds a code, only the code's sha256.
- The uses are counted in `invites_used.json`, and the last use moves the code to the spent codes there. At start the
  door also takes the list's rows as a floor, so an invite never has fewer uses behind it than the people its row names.
- `POST /_kg/api/invite-revoke {"id"}` (`Door._revoke_invite`) records the code as spent in `invites_used.json`, so
  the link can never be used again whatever becomes of the list. People who already signed up with it stay.
- The page makes no link while it is open on a loopback address, because the link is the page's own address and
  nobody else could open it.

## 5. Limits on guessing and on sign-ups

The door knows a client's address only when its config says the proxy in front forwards it (`forwarded_for`, which
makes the door read the last `X-Forwarded-For` value, `Door._client_addr`). Without it every client looks like the
proxy, so only the counts that do not depend on addresses hold. A loopback client is never counted by address. Every
try is counted before it is checked and given back when it was right, so tries sent at the same moment cannot slip
under a limit together. All counts live in memory, so a restart forgets them.

| What | The limit | Where |
|---|---|---|
| Wrong passwords from one network | 10 per 10 minutes (`ADDRESS_FAILS`), a network being an IPv4 address or an IPv6 /64 | `Door._password_try`, `door_logins.Fails` |
| Wrong passwords on one username, door told addresses | three counts of 10 per 10 minutes (`KIND_FAILS`): networks with a wrong try on the name in the last hour, networks without one, and clients with no network | `door_logins.NameTries` |
| Wrong passwords on one username, door not told addresses | 30 per 10 minutes (`USERNAME_FAILS`) for every browser the door does not know | `Door.name_fails` |
| The wait per network on one username | 3 free wrong tries, then a wait that doubles from 1 s to 10 minutes; an hour without a wrong try starts over (`DELAY_*`), so one network gets fewer than 300 guesses a day | `NameTries.wait_after` |
| Wrong owner tokens from one network | 10 per 10 minutes, an IPv6 network being a /48, counted only where the door is told addresses; past it even the right token gets 429 | `Door._token_try` |
| Successful sign-ups | 3 an hour and 6 a day per network, and 6 a minute for the whole door (`SIGNUP_LIMITS`, overridable in the config) | `door_logins.Signups` |
| "That username is taken" at sign-up | counts against the network's 10 wrong passwords | `Door._new_account` |

A browser that signed in or signed up to a login gets the `kg_known` cookie (one year, signs nobody in). Its wrong
tries on that login fall under no count, only its own wait, so strangers failing a person's sign-in on purpose
cannot lock that person out of a browser they have used before. On a browser the door does not know, keeping a
person out takes 10 networks every 10 minutes that have had no wrong try on the name for an hour. The tables keep
their 4,096 most recent keys, except `Door.name_fails`, which drops a username only once its tries have aged out, so
tries on other names cannot push its count out.

A sign-up refused by the whole door's per-minute limit names `again_s`, and the join page sends the same form again
after a random wait between half and all of it, at most 4 times (`RESENDS`), so people refused together do not all
retry at once.

## 6. A sign-up cannot be lost

The password hash can take seconds on a loaded box, and a browser that closes the page while its account is made
would never receive the session cookie. A short-lived claim cookie lets such a browser come back signed in.

- **Arming.** Just before posting, the join page asks the door (`GET /_kg/join` as JSON) for a claim:
  `__Host-kg_signup`, random, signed with the per-start key `Tokens.code_key`, `HttpOnly`, `Secure`,
  `SameSite=Strict`, `Path=/`, 10 minutes (`CLAIM_S`). The `__Host-` prefix stops a parent or sibling domain from
  planting one. The ask also returns a random **pairing value**, whose sha256 the claim carries. The page keeps the
  value in its origin's `localStorage` and sends it in `X-KG-Claim-Pair` with every ask and post. A claim without its
  pairing value counts as no claim. This matters because browsers share cookies across ports of one host name, so a
  page on another port could plant or read the cookie, but it cannot read the door's `localStorage`. The page sends
  the marker `none` while it holds no value, because Safari may drop an empty header.
- **Binding.** The post binds the claim to that one attempt only after every check has passed (`_claim_begin`,
  `ClaimTable.begin`), so a refused sign-up binds nothing. A second post while the first runs gets 409
  `signup_pending`. A claim with less than 6 minutes left (`CLAIM_BEGIN_S`) is refused with 409 `claim_old`, so the
  claim outlives the attempt. A pairing value with no matching cookie gets 409 `claim_lost`, and the page arms a new
  claim and posts once more. At most `CLAIMS_MAX` (4,096) claims are live at once, and past that the sign-up gets
  503 `signups_busy` before any account is made.
- **Keeping.** An ask from a browser that already holds a claim with at least 8 minutes left (`CLAIM_KEEP_S`), or
  one whose attempt runs or made an account, gets the same claim back, so two tabs never take each other's. The join
  page's tabs also take turns through Web Locks, waiting at most 90 s (`LOCK_WAIT`).
- **Redeeming.** When the join page or the sign-in page later asks whether the browser is signed in, with the
  pairing value, a claim whose attempt made an account signs the browser in as that account, once (`_redeem_claim`).
  It must come from the sign-up's network where the door is told addresses, else the answer is `made_elsewhere`. A
  suspended person gets the suspension sentence, and a deleted or erased one gets 410 `account_gone`. The first
  request signed in as the person spends the claim. A page's own GET cannot send the header, so it never redeems.
- **Sign-out.** A sign-out ends a bound claim only beside its pairing value, so a page on another port cannot end it.
  A claim no attempt bound yet gets a row in `ClaimTable.revoked` until its expiry, so a sign-up already on its way
  with it binds nothing. That table holds at most `CLAIM_REVOKED_MAX` (65,536, about 13 MB).
- **Arming budget.** New claims come at 60 a minute per network and 6,000 a minute in all
  (`CLAIM_ARMS_PER_NETWORK`, `CLAIM_ARMS`), and past that the ask gets 503 `claims_busy` with `Retry-After: 60`. The
  whole-door figure keeps the revoked table from overflowing within a claim's 10 minutes.
- **Origin.** Only the door's own pages may ask, because a cross-site or same-site request is refused with 403 before
  any claim is read or armed (`Door._foreign_origin`, by `Sec-Fetch-Site` and `Origin`). The door also arms a claim
  only for an ask that carries the pairing header, which another site cannot send without a preflight.

## 7. A person's own invites

A door made with `person_invites=N` (0 to 100, `door_invites.MOST`) lets each person invite N people. It is 0 by
default, so only the owner invites. The owner raises one person's or everyone's allowance with
`POST /_kg/api/person-invites` (`Door._more_invites`).

- The count is the server's (`door_invites.py`, `person_invites.json` beside the registry): per person, how many of
  their invites made an account, which never come back, and the sha256 and expiry of each one still open. A withdrawn
  or expired invite gives its place back once.
- The account page shows "Invite someone" to a person with a username. The button posts `{"invite": "make"}` with
  the person the page showed, and a mismatch with the session gets 409, so a stale tab makes nobody's invite. The
  answer is a one-use, 7-day sign-up invite, shown once. A make is refused while sign-ups are paused or full, when
  the person has none left, and past 10 makes or withdrawals an hour (`PERSON_INVITE_TRIES`).
- The join page's answer about such an invite carries the maker's username (`by`), so the Welcome says who invited
  the person. Only the holder of the code gets that answer.
- Suspending, forgetting or deleting a person withdraws every open invite they made, and a code whose maker is
  suspended or gone is refused whatever the withdrawal wrote (`Door._invite_state`, `_maker_out`).
- A door snapshot's restore merges the ledger with the folder's own (`door_invites.merged`): each count is the higher
  of the two and the open codes are both sides', so a restore never gives back a used invite.

## 8. What the design does not hold

- **A stolen cookie** works on another machine until it expires. The owner ends it by forgetting the person. A stolen
  cookie of a person with no login can also set their login on `/_kg/account`, which makes the theft last.
- **A weak or reused password**, because the only rule is the length.
- **A lost password** is lost, by design.
- **A link sent to the wrong person** is theirs once they sign up with it, and a leaked many-use link can be used up
  to its uses within its 7 days. The owner withdraws it first and then forgets the people who should not have come.
- **A door not told addresses** holds sign-ups only by the whole door's 6 a minute, so one script can spend a 100-use
  link in about 17 minutes. People behind one public address share its 3 sign-ups an hour.
- **Failure counts and claims across a restart.** All counts and claims live in memory. A restart within 10 minutes
  of an abandoned sign-up forgets its claim, and the person signs in with the password they chose.
- **One client can lock its network out of new sign-ups** by asking for claims at about one a second, which uses the
  network's 60 a minute. It clears 60 s after the client stops. Signing in is not affected.
- **Two lost replies in a row** (the sign-up's own and the redeeming ask's) leave the account made but the browser
  signed out. The username and password still sign the person in. Keeping the issued session to give again would
  widen what a stolen claim cookie can do.
- **A browser without Web Locks or without site storage** may lose the claim, and then signs in by password.
- **Nothing else may be served on the door's host name**, and on `localhost` not even over http, because the session
  cookie has no pairing value and every port of a host name shares it.
