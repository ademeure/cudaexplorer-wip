# Fair turns between people

Status: built. It orders the serve's capacity slot and, on a KernelBox token marked fair, KernelBox's GPU turn.

Several people, and their agents, can share one studio and one GPU. Wherever their work waits in line, people take
fair turns. An admin gets three turns to everyone else's one, and a person who has waited 10 s since their last turn
goes next, however much an admin or anyone else sends. The rule lives in one stdlib-only module,
`core/rsi_core/fairq.py`, so every queue that picks between people uses the same code.

## Who a turn belongs to

A turn belongs to a person, not to a request, a session or a token.

`studio/kernelscope/src/lineinfo_split/serve/principal.py:person_of` maps a request's principal to its person. A
signed human (`human:<user>`) is that person. An agent is its owner when its `KSCOPE_ACTOR_TOKENS_JSON` entry says
`"owner": "<user>"`, so its work counts against its owner's share, and otherwise it is a person of its own
(`agent:<id>`). An unknown caller is nobody.

`fairq.fair_key` turns that into a key and a weight, by the first rule that applies:

1. A person is `p:<person>`.
2. Nobody falls back to the trusted client address, `a:<addr>`, with an IPv6 address taken per /64, so new session
   keys from one address buy no extra turns.
3. Otherwise the session id, `s:<sid>`.
4. Otherwise one shared anonymous key, `s:`.

An admin weighs `ADMIN_WEIGHT` (3) and everyone else `USER_WEIGHT` (1). Only a person can be an admin
(`principal.py:resolve_role`): one listed in `KSCOPE_ADMINS`, an agent whose own token entry says `"role": "admin"`,
or an agent whose owner is an admin. Nothing a request sends can make it an admin. The serve's own entry point is
`principal.py:fair_key_of`, which passes the caller's address so that two callers who are both nobody are not one.

## The rule every queue uses

`fairq.pick` chooses the next waiter, in this order.

1. **Aging, per person.** A person who has waited `AGE_S` (10 s) since their own last turn, or since they began to
   wait, goes next, the longest-waiting first. Aging is per person rather than per waiter, because a person whose
   turns keep coming must never age however deep their queue. Otherwise a flood of queued work would turn the order
   into first come, first served.
2. **Weighted stride between people.** Each key has a pass value, a grant adds `1 / weight` to it, and the waiting
   key with the smallest pass goes next. A tie goes to whoever was served least recently. While a key keeps waiting,
   it gets at least `weight / sum(weights)` of the turns, so with one admin and three users all busy, each user gets
   at least a sixth.
   - A key that starts waiting begins at the current virtual time, or at its own pass if that is later. So a key
     whose queue emptied after a turn keeps its charge while it is still ahead, and sending one request at a time
     buys no extra turns.
   - Nothing is remembered once the whole queue is empty, and at most 1024 keys that came and went are remembered
     at any time (`_REMEMBER_MAX`).
3. **Within one person**, a waiter that has waited 10 s goes first. Then their interactive work goes before their
   own background work, oldest first. Background work is an agent's, an `/mcp` request's, or anything else the serve
   sends on the `background` GPU line (`principal.py:gpu_priority_for_request`). So someone's click beats their own
   agent's sweep, but never jumps another person's turn.

The charge happens when a waiter is chosen, so a waiter that leaves after its grant keeps the charge.

## Where it applies

| Point | Code | Notes |
|---|---|---|
| The serve's capacity slot | `serve/lanes.py:_run_wait_capacity` on an `rsi_core.fairq.FairGate` | keyed by `principal.py:fair_key_of`. A gate may hold `reserved` slots that only a person's request takes, and a person's waiter takes a free slot before one who is not a person. |
| KernelBox's GPU turn | `studio/kernelbox/python/kernelbox/priority_scheduler.py`, on a token marked `"fair": true` | the fair group still takes one turn against other groups, but inside it `pick` chooses the sub-client, weighted by `X-Kbox-Client-Weight`. |
| KernelBox's rate buckets | `studio/kernelbox/python/kernelbox/mcp/limits.py`, per sub-client | the serve sends each person's calls as a sub-client of its own (`principal.py:kbox_client_id`, `rsi_core.mcp.user_client`). |

KernelBox's GPU turn goes further than the serve's slot in one respect. A fair token's background request is put in
the `llm` class (`kernelbox/mcp/auth.py:_effective_actor_class`), so every person's background work waits behind
every person's interactive work, and a person's Run never waits behind anyone's agent. Within the `llm` class the
background hint still orders that sub-client's jobs among its other agents' work.

KernelBox honours the weight header only from a sub-client of a fair, admin-tier token (`auth.py:_honoured_weight`),
because only such a token is a serve its operator trusts to weigh its own users. A value that is not a whole number
from 1 to 100 (`CLIENT_WEIGHT_MAX`) counts as 1 rather than being clamped, so a garbled value buys nothing.

The serve sends a client id and weight only when `KSCOPE_KBOX_TOKEN_NAME` names its KernelBox token and its own calls
go as that token itself, that is when `KBOX_MCP_CLIENT_ID` holds the same name
(`serve/op_worker.py:per_person_ids`). The token can reach every one of its sub-clients' jobs, so the serve's status
and its threads outside an op still reach each person's runs. Each worker keeps a cached KernelBox session per person,
so past 16 people (`op_worker.py:_MAX_USER_CLIENTS`) a worker sends the rest as the serve. The client id is a hash of
the person (`kbox_client_id`), so an owned agent shares its owner's, and it carries nothing secret. The client id and
weight are set only by the serve, from the principal it resolved: `rsi_core/mcp.py` builds the `X-Kbox-Client` and
`X-Kbox-Client-Weight` headers from the `user_client` context the serve entered, never from the request, so nothing a
request sends can choose them.

## Setting it up

A studio that wants fair turns at the GPU needs all of these:

- the serve's KernelBox token has `"subclients": true` and `"fair": true`, and the serve names it in
  `KSCOPE_KBOX_TOKEN_NAME` (the hosted studio's `studio/cloud/bootstrap.py` and `studio/cloud/_app_serves.py` set
  this, together with `KBOX_MCP_CLIENT_ID`);
- each agent token that works for a person lists `"owner": "<user>"`, and `KSCOPE_ADMINS` names the admins;
- KernelBox runs the priority scheduler (`KBOX_MCP_PRIORITY_SCHED=1`), because the default queue
  (`kernelbox/mcp/gpu_queue.py:GPUQueue`) is first come, first served;
- optionally, `KBOX_MCP_LLM_MIN_SHARE` keeps a share of the GPU time for the `llm` class, where an agent's direct
  calls run (see the gaps below). It defaults to 0.

`KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S` caps no background run's eval timeout by default, so no agent's kernel is cut short by
a timeout. Instead an agent's batch runs in chunks that hand the GPU to a waiting person
(`kernelbox/mcp/sched.py`), and a chunk that runs too long for that person may be killed and run again. After
`KBOX_MCP_SCHED_BG_PREEMPT_MAX` kills (3 by default) a chunk is protected for a window that doubles up to 2 s
(`_BG_PROTECT_CAP_S`). Past twice that many kills the window keeps doubling past 2 s, and once it would pass an hour
(`_BG_PROTECT_UNCAPPED_MAX_S`) the chunk runs to the end. So every chunk finishes after a bounded number of kills,
however long it is.

## Known gaps

- **One login shared by several people is one person.** Fair turns are only as fine as the identity the serve
  receives. A front that signs everyone who holds one login as one user gives them one person's turns and one
  bucket. The door ([DOOR_IN_FRONT.md](DOOR_IN_FRONT.md)) signs one name per person.
- **An agent that calls KernelBox directly** with its own token, rather than through the serve, is a separate token,
  and KernelBox has no person to attach it to. Its background runs are in the `llm` class, so it gets the `llm` share
  when everyone is busy rather than an owner's turn. Its interactive runs take one turn against the serve's token in
  KernelBox's round robin between tokens.
- **CPU time is not shared out.** Cores have not been where people wait, so there are no per-person cgroups. They
  would need cgroup delegation in the service unit, and come back only if a measurement shows CPU contention.
