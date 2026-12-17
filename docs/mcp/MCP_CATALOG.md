# The MCP tools, in plain words

This is a map of every tool the two CUDA Explorer MCP servers offer, written for an agent that has never seen this repo.
It says what each tool does, what it takes and returns, when to reach for it and which tools go with it. It is not the
key reference: once connected, `help {topic: "keys", tool: "<name>"}` on KernelScope and `kbox_help('<tool>')` on
KernelBox document every key from the code itself.

## The two servers

- **KernelScope** (`lineinfo-split serve`, its `/mcp` endpoint; `/mcp?profile=sass` exposes the focused 23-tool Inline SASS menu and slashes `tools/list` schema tokens) builds CUDA kernels into artifacts (the per-kernel JSON
  of SASS mapped to source), keeps their history, edits their SASS and measures them. It has 139 tools. Every tool is
  either a row of `studio/kernelscope/src/lineinfo_split/serve/op_table.py:_OPERATIONS`, also reachable as
  `POST /api/<op>` with the same JSON body, or one of the named adapters in
  `studio/kernelscope/src/lineinfo_split/serve/mcp_binding.py:_NAMED` (such as `run`, `propose_version`, `help` and
  `status`). A cpu-only server hides the tools that need a GPU. Eight older names are retired from MCP, one op of the web page is kept out of it, and the
  [last section of Part 1](#retired-tools) says what to call instead.
- **KernelBox** is the GPU side. It compiles, runs, times, profiles and edits cubins on Modal or a local GPU, and
  KernelScope reaches the GPU through it. It has 39 tools, registered in
  `studio/kernelbox/python/kernelbox/mcp/tools/registry.py:ORDER`. An agent that works through KernelScope rarely
  needs them, except for what KernelScope has no tool for, such as `gpu_catalog`, `sass_lookup`, `sass_analyze`
  and `sass_resize`. KernelScope's `status` shows the first three rows of KernelBox's shared GPU queue, so
  `gpu_queue` is needed only to see the whole queue.

In a checkout, `.mcp.json` registers both servers as `kscope` and `kbox`, so Claude Code names the tools
`mcp__kscope__<tool>` and `mcp__kbox__<tool>`. How to connect from elsewhere is in
[docs/clients.md](../clients.md).

A few rules hold for every KernelScope tool, so the entries below do not repeat them. A key the tool does not take is
refused with `code: unknown_key`. Every refusal is `{ok: false, stage, code, error}` with an optional `hint`, so
branch on `code` and follow the hint when there is one. A reply larger than `max_bytes` (64 KiB by default) becomes an
outline with a handle for `get_page`. Five GPU tools take `wait_s` (45 seconds by default over MCP): `run`,
`profile`, `ktime` (its `check: true` form too), `bench_pair` and `climb` (its reads answer at once). A call to one of them that outlasts it returns `pending`
with an id, which `run_status` and `run_result` follow, while other GPU tools such as `trace`, `sass_trace` and
`project_run` reply only when they finish. Pass `gpu_type` on the build and on every GPU call, because a kernel runs only on its build's architecture.

## Find a tool by task

| I want to | KernelScope tools |
|---|---|
| see what is here and start | `list_kernels`, `status`, `help`, `kernel_new`, `agent_workspace` |
| build or rebuild a kernel | `propose_version`, then `get_version` or `artifact_slice` to read it |
| describe the launch | `plan`, `launch_preview`, `launch_spec` |
| run it, check outputs and time it | `run`, `run_status`, `run_result`, `runs`, `bench_ledger` |
| compare two kernels or versions on one GPU | `bench_pair`, `ref_set` with `ref_compare`, `sweep` |
| keep a change only when it is right on hidden inputs and faster | `climb` |
| find where the cycles go | `ktime` then `ktime_report`, `ktime_get`, `ktime_query`; `profile` then `profile_source` |
| see the values each instruction writes | `sass_trace`, `sass_trace_get`; for CUDA source values `trace`, `trace_get`, `trace_explain` |
| read the SASS | `artifact_slice`, `sass_range`, `sass_deps`, `sass_pipe`, `sass_diagnose`, `sass_check`, `sass_atlas`, `isa_skim`, `sass_provenance`, `sass_diff` |
| edit the SASS | `inline_sass` (`__sass__` blocks in the source) or `sass_textedit` (whole-function text), then `patches`, `patch_history` |
| go back in history | `exp_tree`, `state`, `checkout`, `diff`, `compare` |
| read output tensors | `h5_list`, `h5_meta`, `h5_slice`, `h5_stats`, `h5_diff`, `h5_accuracy` |
| feed one real weight to many runs without sending it each time | `put_artifact`, then `run` with `{artifact: <handle>}` |
| tune ptxas options on the GPU | `compileiq_start`, `compileiq_status`, `compileiq_result`, `compileiq_apply` |
| work with a multi-file project | `project_save`, `project_build`, `project_entries`, `project_run`, `project_trace` |
| stop something | `cancel` (a kernel's queue on this server), `gpu_queue_cancel` (a run on the shared GPU queue) |

## Part 1: KernelScope

### Start, status, help, the session and storage

These tools get an agent started and keep it oriented: what the server is doing, what kernels exist, how to read a reply that was too big, and how to stop a request. The second half is housekeeping for kernels and the workspace (create, tag, delete, share, export, measure and free disk), most of which a person or the server's operator does from the web page.

#### `help`

Answers questions about the server's tools and conventions from text built into the server, so an agent needs no repo docs. Never touches a GPU.

- **Takes:** `topic` (one of `start` (the page to read first: the shortest path to a measured speedup, the tool for each question, when to write inline SASS), `sass`, `b200` (read before optimizing on a B200 or B300), `keys`, `results`, `lenses`, `inline_sass`, `inline_sass_reference`, `inline_sass_refusals`, `vsass`, `loop`, `plans`, `fills`, `plan_keys`, `tools` (what the default menu leaves out), `deployment`, `tutorials`), `tool` with topic `keys` for every key of one tool, and `name` for one tutorial or one `plan_keys` section.
- **Returns:** the topic's text, or with no topic the list of topics and every short topic's text.
- **Reach for it when:** starting (topic `start`), a key, a refusal or a step of the optimization loop is unclear, or before writing SASS (topic `sass`).
- **Used with:** any tool, as `help {topic: "keys", tool: "<name>"}`.

#### `status`

Shows what the server is doing right now and what just failed. By default it is a summary of about 3 KB: recent failures, failing health checks, the newest six operations, the busy and waiting lanes (a lane is one kernel's request queue), the first three GPU queue rows with yours first (each says `mine` when it is yours), and the default GPU type and boundary. Never touches a GPU.

- **Takes:** `full: true` for every block of `GET /api/status` and the whole operation log.
- **Returns:** the summary above, or the full status.
- **Reach for it when:** starting a session, or finding out why a request waits or failed.
- **Used with:** `cancel`, `run_status`, `gpu_queue_cancel`.

#### `settings`

Reads the server's settings, such as the default GPU type and boundary, keep-warm, version retention and the default scheduling preset. It can also change `retention` and `sched_default`, but only for a caller that counts as a person. Never touches a GPU.

- **Takes:** nothing to read; `retention` (keys to change, or null for the default) or `sched_default` (`nvidia_mimicry`, `conservative` or `exact`, or null) to write.
- **Returns:** the settings table, or the result of the write.
- **Reach for it when:** you need the server's configuration beyond what `status` shows.
- **Used with:** `status`, `retention`.
- **Note:** a write refuses unless the caller counts as a person. On a plain local serve with no gateway or agent tokens, a loopback MCP client counts as the local person, so its write goes through. Over MCP, a write of `retention` always refuses, whatever it changes, and so does
`workspaces {ttl_hours, max_mib, results_hours}`, which writes it too. The web page's Settings pane uses the same route.

#### `page_settings`

Reads the settings table that a person's KernelScope page reports for one kernel while an agent folder is attached, so a paired agent sees what the page shows. The server holds each report in memory for up to 30 minutes. Never touches a GPU.

- **Takes:** `name`, the kernel as `list_kernels` names it.
- **Returns:** the rows with their values, options and help, the report's time and its age in seconds.
- **Reach for it when:** pairing with a person and you need their page's current settings.
- **Used with:** the agent folder's `go {set}`, which is how a setting is changed.
- **Note:** it refuses `no_page` when no such page showed that kernel recently. The folder's `kscope-extra.json` holds the same values.

#### `cancel`

Stops the requests in one kernel's lane, every busy lane blocking that kernel, or every request you sent with one `cancel_id`, including a pending GPU run. Never touches a GPU itself.

- **Takes:** `name` (the kernel, or a lane key from `status`) or `cancel_id`, plus `scope` (`mine` or `blocking`) and `grace` (seconds before the worker is killed, default 4).
- **Returns:** what happened, as a `mode` such as `cancelled`, `killed`, `idle`, `no_such_lane` or `stopping`.
- **Reach for it when:** a build or run is stuck, or you started the wrong one.
- **Used with:** `status`, `run_status`, `gpu_queue_cancel` (for a KernelBox GPU queue row).
- **Note:** an agent stops only its own work, so another principal's lane refuses `cancel_principal`.

#### `get_page`

Fetches part of a reply that was larger than `max_bytes` and came back as an outline with a `page.handle`. Never touches a GPU.

- **Takes:** `handle`, `path` (a JSON pointer such as `/ktime/warps`), `offset` and `limit` for a list, and `keys: true` for an object's key names only.
- **Returns:** that part, cut to fit its own `max_bytes`, with `next_offset` when more remains.
- **Reach for it when:** a reply says something was left out and names a handle.
- **Used with:** any tool with a large reply, such as `ktime`, `run`, `sass_trace` or `propose_version`.
- **Note:** a handle lasts 15 minutes and dies with a restart (`unknown_page`). A GPU result is stored, so read it again with its own read (`run_result`, `sweep_get`, `profile_get`, `ktime_get`, `trace_get`, `sass_trace_get`, `comparison_get`) rather than running it again; run the tool again only for a build or a read.

#### `list_kernels`

Lists every kernel the server knows, one row per kernel of each project target plus the scratch kernels (a scratch kernel is one made outside a project). Never touches a GPU.

- **Takes:** `project` (or `scratch`), `query` (a substring of any name, symbol or function), `archived`, `limit` (up to 5000), `offset`, `sort` (`modified` or `created` lists the newest first, and undated rows last; the default keeps the catalog's order), and `docs: true` to add a `docs` object with each project's notes and each artifact's doc text (the lead comment of its source), once each for the rows on the page, since those texts are most of a catalog's size.
- **Returns:** rows with the project, target, artifact name, kernel symbol and status, plus `total` and `next_offset`. A row carries `created_ns` (its kernel's first version) and `modified_ns` (the last version whose content changed, so a rebuild or a run never counts) when they are known, in nanoseconds since the epoch, sent as decimal strings like every integer past 2^53. A project row's status is `built`, `stale`, `error` or `unbuilt` and carries the target's version id. A scratch row's status is `built` or null, and its version id is null. A `built` row whose cubin is missing from disk says `no_cubin` instead. A saved project with no build target yet, such as a single-source `project@1` document, gets one row with its project id and name and no target or kernel.
- **Reach for it when:** starting, or looking for the exact `name` other tools take.
- **Used with:** `kernel_new`, `propose_version`, `plan`, `run`.

#### `kernel_text_search`

Searches the source files of the named kernels for a piece of text, as the kernel search's Contents section does on the page (studio/kernelscope/docs/KERNEL_TEXT_SEARCH.md). Never touches a GPU. It reads only the person's own store, in a searcher process of its own at idle priority that backs off whenever other work wants the CPU, so on a busy box it may answer with part of the list searched.

- **Takes:** `q` (3 to 200 characters, matched on one line ignoring ASCII case) and `kernels` (1 to 5,000 kernel names, as `list_kernels` gives `artifact_name`, in the order to answer them).
- **Returns:** `kernels`, the first 50 that match, each with up to 3 matching lines (`file`, `line`, `text`) and `more`, a count of the rest; `searched` of `of` kernels, `cut` when more kernels match, `timed_out` when its 3 s ran out, and `skipped` for names with no readable artifact or a files list past 16 MiB.
- **Reach for it when:** rarely: `list_kernels {contains}` gives the same search on the rows it lists.
- **Used with:** `list_kernels`, `get_version`.

#### `get_version`

Fetches one stored version of a kernel: its source, launch plan (the TOML launch description), artifact (the per-kernel JSON of SASS mapped to source), or cubin. Never runs on a GPU, but `cubin_ref` uploads the cubin to the KernelBox server.

- **Takes:** `id` (a version id, a unique hex prefix of 4 or more digits, an alias, or a kernel name for its current version) and `include` (any of `source`, `plan`, `artifact`, `cubin`, `cubin_ref`; default `source`).
- **Returns:** the version's record and what was asked for, a cubin as base64 with the verifier's verdict.
- **Reach for it when:** you need an earlier version's source or plan, or a cubin to hand to KernelBox.
- **Used with:** `exp_tree` and `state` (to find version ids), `diff`, `propose_version`.

#### `kernel_new`

Creates and builds a new scratch kernel from a template, posted source, several files, or a copy of another kernel. A template's launch plan is saved and its `__sass__` blocks (inline SASS, the GPU machine code) are patched. Compiles on the server but never touches a GPU.

- **Takes:** `name`, and one of `template` (`empty` by default, `latency`, `sass_playground`, `sass_microbench`, `multi_file`), `source`, `files` with `main`, or `copy_from`; also `gpu_type`, `defines` and `dry_run`.
- **Returns:** the build reply (version id, arch, verified) plus `created`, `plan_saved` and `inline_sass_patch`.
- **Reach for it when:** starting a new kernel or cloning one to try a change.
- **Used with:** `plan`, `run`, `propose_version`.
- **Note:** a taken name refuses `name_taken` with a `free_name`. Pass `gpu_type`, because a kernel runs only on its build's arch.

#### `kernel_delete`

Deletes a kernel that only MCP requests made and changed, with all its versions, runs, captures, comparisons, history and plans, for the kernel and its family (its `__ref` reference twin and agents' copies). Never touches a GPU.

- **Takes:** `name`, then `dry_run: true` first and `expect_fingerprint` on the real call. `scope` is `kernel` (the default), because this build refuses `version` and `old_versions` with `scope_unsupported`.
- **Returns:** the dry run's plan in counts and bytes with a `fingerprint`, and `would_refuse` when the real delete would refuse this caller; or what was deleted and what failed.
- **Reach for it when:** cleaning up scratch kernels you made.
- **Used with:** `list_kernels`, `kernel_meta` (archiving is the gentler choice).
- **Note:** it is on the default menu. Agents and people share one workspace, so over MCP it refuses `not_agent_made` unless a request over MCP made the kernel, its twin and each copy, no request from anywhere else wrote any of them since (a build, a plan, a reference, a build setting, a tag, a star, a draft, a retention override or a report stored with it), and no kernel outside the family that MCP did not make alone pins or compares against it. A kernel made before KernelScope marked who made kernels counts as a person's. Over MCP it also cancels no queued request, refusing `kernel_busy` instead. A person deletes any kernel from the web page's kernel list. It also refuses a project's kernel (`project_owned`) and refuses while a run of the family is going, and an agent's delete refuses when runs carry evidence (`evidence_runs`, an acceptance or a review). The web page's catalog uses it.

#### `kernel_meta`

Reads or sets a scratch kernel's catalog metadata: whether it is filed under Archive, and its tags. Never touches a GPU.

- **Takes:** `name` or `names`, and to write, `archived` and or `tags` (lowercase words, which replace the old ones).
- **Returns:** each kernel's `archived`, `tags` and where the tags came from.
- **Reach for it when:** tidying the kernel picker, or hiding kernels without deleting them.
- **Used with:** `list_kernels`, `kernel_delete`.
- **Note:** a kernel that belongs to a project refuses `project_owned`, because a project's kernels are archived with the project (`project_meta`). The web page's catalog uses it.

#### `agent_workspace`

Creates or reads an agent workspace: a saved, unbuilt project that a person's browser attaches as a local agent folder for pairing. It never compiles and never touches a GPU.

- **Takes:** to create, `name` and `gpu_type`, with optional `files`, `main` and `function` (no files gives a minimal copy kernel); to read, `id` alone.
- **Returns:** the workspace manifest, the project document and an unbuilt source view.
- **Reach for it when:** setting up a folder that a person and an agent will work in together.
- **Used with:** `project_build`, `project_load`, `page_settings`.
- **Note:** the browser writes the local files, not the server. The web page's New, Agent workspace menu uses it.

#### `artifact_slice`

Returns part of a big artifact (the per-kernel JSON of SASS mapped to source): one function, chosen sections or fields, or a range of rows. With neither `function` nor `sections` it lists every function and its instruction count. Never touches a GPU.

- **Takes:** `name`, `function`, `sections` (such as `flow` or `latency`), `fields` (dotted paths such as `source` or `flow.blocks`) and `rows` (`[lo, hi)`).
- **Returns:** the kept values byte for byte, and a `slice` record of what was cut.
- **Reach for it when:** you need the source, SASS or one section of a kernel without its whole artifact.
- **Used with:** `list_kernels`, `propose_version`, `sass_range`, `ktime`.
- **Note:** the web page reads artifacts through the same route.

#### `share_create`

Makes a public link to a kernel's latest build for 7 days: its source, SASS and sub-expression lineinfo, as the Source and SASS panes show them, never runs, traces, patches or other results. It compiles nothing again. Never touches a GPU.

- **Takes:** `name`, and optionally `label`, the name the link shows (a project target's own name), by default `name`.
- **Returns:** the share `id` (the page opens it at its address plus `#share=<id>`), the name, `expires_at` in Unix seconds, and a note that a link lasts 7 days from when it is made and records the caller's address and browser.
- **Reach for it when:** a person asks to show a kernel's source and SASS to someone, who may have no account.
- **Used with:** `list_kernels`.
- **Note:** a kernel with no build refuses (`share_no_build`); personal workspaces, a public server's page and a hosted server without a share store refuse it, and it is rate limited. The web page's kernel menu and command palette call it where `status` says `share_links`.

#### `stage_ledger`

Reads the server's lasting record of where each operation's time went, stage by stage (such as parse, nvcc and disassembly), across restarts. Never touches a GPU.

- **Takes:** `op`, `name`, `arch` to filter, `limit` (newest rows, default 200) and `summary: true` for the table only.
- **Returns:** per operation and stage, the number of samples, the median and the last time in milliseconds, the distinct groups the filter matched, and the newest rows.
- **Reach for it when:** checking whether a build or edit stage got slower.
- **Used with:** `status`.
- **Note:** it is a maintenance read, and no web page pane calls it.

#### `tutorial_offer`

Installs the shipped tutorial kernels that this workspace lacks and updates older ones nobody edited, never touching your own kernels. It can also put back a tutorial an update replaced, or install the starting kernels. It builds on the server for up to about a minute but never touches a GPU.

- **Takes:** `dry_run`, `again` (offer ones offered before), `arch`, `sources_only`, `restore` (a tutorial's name), or `starting` with `only`.
- **Returns:** what it installed, updated or would do.
- **Reach for it when:** the tutorials are missing or out of date.
- **Used with:** `help {topic: "tutorials"}`, `list_kernels`.
- **Note:** the hosted studio's start-up and the owner console call it. No web page pane does.

#### `store_export`

Exports the whole workspace (kernels, their states and runs, and projects) as one `.kscopepack` file in base64. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** `filename`, `bytes` and `pack_b64`.
- **Reach for it when:** moving a workspace to another server or keeping a copy.
- **Used with:** `store_import`.
- **Note:** a pack over 1 GiB refuses `pack_too_large`, and `GET /api/store_export` downloads a pack of any size as a file. No web page pane calls it.

#### `store_import`

Adds the kernels and projects of a `.kscopepack` that this server does not have yet, and skips the ones it has. Never touches a GPU.

- **Takes:** `pack_b64`, the base64 of a pack made by `store_export`.
- **Returns:** `imported`, `skipped` and `skipped_projects`.
- **Reach for it when:** bringing a workspace over from another server.
- **Used with:** `store_export`, `list_kernels`.
- **Note:** the pack is capped at 1 GiB. No web page pane calls it.

#### `workspaces`

Lets an admin manage people's personal workspaces on a studio that keeps one workspace per person. Never touches a GPU.

- **Takes:** nothing to list; `remove` (a person id), `prepare` (a new person id, to build their starting kernels ahead of their first visit), or `ttl_hours`, `max_mib` and `results_hours` to set the limits (how long a workspace lives, its size, and how long its runs, captures and caches are kept; 0 turns the last off).
- **Returns:** each person's workspace with its usage, last activity and expiry, and the current limits; or the result of the change.
- **Reach for it when:** you operate a studio and need to clear or size people's workspaces.
- **Used with:** `workspace_usage`, `retention`.
- **Note:** admin-only, called by the owner console's people page, and a serve with one shared workspace refuses `retention_not_personal`.

#### `workspace_usage`

Measures this workspace's size now, by part and by kernel or project, and says what could be freed. It walks the workspace's files. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** the sizes by part and by owner, and the freeable amounts.
- **Reach for it when:** disk is filling or before a large capture.
- **Used with:** `workspace_free`, `workspace_rules`.
- **Note:** the web page's workspace size popover in the header uses it. Its `rules` block is the workspace rules' last hourly pass.

#### `workspace_rules`

A dry run of the workspace rules: what a pass would remove now from each idle kernel (its caches, its build leftovers, and the plan inputs a TOML plan's recipe draws again) and what falls due on each of the next 7 days. It lists the kernels with the most due first, and it removes nothing. Never touches a GPU.

- **Takes:** `limit` (kernels listed, 1 to 5000).
- **Returns:** `mode`, `class`, the days each rule waits, `now` and `files` per part, `ahead` per day, `kept` (kernels a run job holds), and `kernels`.
- **Reach for it when:** you want to know what the hourly rules will remove before they do.
- **Used with:** `workspace_usage`, `settings` (the rules are `retention.rules`).
- **Note:** sources, plans, patches, history and GPU results are never removed by a rule, but a plan's saved data (a `*.data.h5` right in its folder) may go with the plan inputs (`retention.rules.<class>.unrecorded_data`). Each workspace class has its own mode (`retention.rules.shared.mode`, `retention.rules.personal.mode`), `on` by default, and a stored `preview` keeps a workspace in preview; changing them is a person's call, because over MCP every write of the retention policy refuses.

#### `workspace_free`

Frees disk in this workspace. With no keys it deletes every kernel's caches, which the server makes again when needed. With `older_than_days` it also deletes old runs, captures, comparisons, run files, CUDA build leftovers, tool memos, kernel folders nothing claims and the versions nothing keeps (what the retention rows protect, a bookmark, a verdict, a note, a plan, an import or the only copy of a source keeps one) and, with the seed line, the plan inputs a Run draws again byte for byte from their seeds, but keeps sources, plans and every other plan input, and a folder holding anything but build leftovers and caches or that a plan names. Anything it cannot read keeps what it might name, and while a Python plan's code reads files every old run, version and folder stays. Never touches a GPU.

- **Takes:** `older_than_days` (0 to 3660), `dry_run` and `lines`, the optional lines to turn on (`ledger_h5`, on by default, frees the .h5 files of runs only a bench ledger names; `seed_inputs`, on by default, frees plan inputs a Run draws again byte for byte from their seeds).
- **Returns:** `freed_bytes`, `kept_bytes`, per kind what went (`kinds`) and what stayed and why (`kept`), and the new usage, or with `dry_run` the `would_free_bytes`.
- **Reach for it when:** disk is short; the plain cache free is safe for an agent.
- **Used with:** `workspace_usage`.
- **Note:** a real free of old data is a person's call and refuses over MCP (`person_only`), though its dry run works. The workspace popover's Free button uses it.

#### `retention`

Shows the version retention policy (which old versions get deleted, and when), a dry run of what it would delete and why, the deletion log, or runs it now. Never touches a GPU.

- **Takes:** `dry_run` (true to plan, false to run), `ids`, `log`, `target` or `project` for one policy, `limit`, `at_most`.
- **Returns:** the policy, the last background run, this workspace's usage, and the plan, log or run asked for.
- **Reach for it when:** checking whether old versions will be or were deleted.
- **Used with:** `settings` (to change the policy), `workspace_usage`.
- **Note:** a deleting run refuses over MCP (`person_only`). The web page's Settings, History, Retention group uses it.

### Building kernels, sources and projects

These tools turn CUDA source into artifacts (the per-kernel JSON of SASS mapped to source), explain what the preprocessor and the compiler did with that source, bring in cubins that a Python DSL such as Triton built, and manage projects, which are multi-file, multi-target CUDA trees saved as one document. Only `project_run` and `project_trace` always run on a GPU. `propose_version` runs on one only when a phased build sends `early_run`, and every other tool here works on the server alone.

#### `propose_version`

Builds CUDA source into a new version of an artifact, or rebuilds the artifact's own saved source when you send none, optionally after small text edits. Fast math is on unless your `nvcc_flags` say otherwise, and a rebuild keeps the arch the kernel was built for. It builds on the server and needs no GPU, unless a phased build (`phased: true`) also sends `early_run`, which runs the new build on the GPU as soon as it compiles.

- **Takes:** `name`, then either `source`, a whole tree as `files` with `main`, or `edits` (a list of `{old, new}` replacements, each matching once) with `base_version`; also `gpu_type` or `arch`, `defines`, `nvcc_flags`, `expect_version` and `detail`.
- **Returns:** the new `version_id`, the arch, each kernel's register count, local memory, instruction count (`insns`) and most frequent opcodes (`opcodes`, counted as `sass_range {opcodes: true}` counts them), the inline-SASS patch result, and notes such as `replaced` (the version it superseded) or `arch_changed`.
- **Reach for it when:** you change a kernel's source, or a stale build needs building again.
- **Used with:** `kernel_new` before it, then `plan`, `run`, `ktime`, `sass_diff` and `get_version`.
- **Note:** a project target's artifact is refused with code `project_artifact`, whose hint points at `project_build`.

#### `recompile_upgrade`

Finishes a phased build. A build sent with `phased: true` replies early with an `upgrade_token`, while the identity proof (the check that the mapped build has the same SASS as the plain one) carries on in the background. By default that first reply is the split parts view (`phase: "parts"`) before it is verified, and when the split cannot come first it is the plain unsplit compile instead. This tool collects that second half and commits the verified artifact. Never touches a GPU.

- **Takes:** `name` and the `upgrade_token` from the phased reply, plus `inline_artifact` to get the artifact back.
- **Returns:** the committed build with `phase: "verified"` and `upgraded: true`, or a refusal such as `upgrade_lost`, which means build again.
- **Reach for it when:** you built with `phased: true`, or a refusal's hint tells you to land a pending upgrade.
- **Used with:** `propose_version` with `phased: true` before it.
- **Note:** the web page sends this on its own after each build.

#### `rebuild`

Rebuilds up to 128 kernels in order without measuring anything, and stops at the first one that fails. A project target rebuilds through its project, and a reference twin (the `<kernel>__ref` build) rebuilds through its kernel. Never touches a GPU.

- **Takes:** `items`, a list of `{name, version_id}` where the version is optional and refuses an item that moved, and `original: "restore"` to rebuild a starting kernel from its shipped source.
- **Returns:** `rebuilt`, the list of names with their new version ids, and `kept_draft` when a restore saved your unbuilt edits as a draft.
- **Reach for it when:** several kernels went stale at once, or you want a tutorial kernel back as it shipped.
- **Used with:** `list_kernels` to find stale kernels before it.
- **Note:** the catalog's Rebuild and Restore original buttons (webui/staleness.js) post it.

#### `compile_advisor`

Explains where compile time goes for a saved build. It compiles the stored source again with the build's own flags under nvcc's time trace, then runs NVIDIA's ctadvisor on that trace. Never touches a GPU.

- **Takes:** `name`, and `trace` (false by default over MCP, which returns the trace's path and size instead of a large Chrome trace).
- **Returns:** the time per compiler stage in milliseconds, ctadvisor's advice as text, the nvcc command line it used, and the trace or its path.
- **Reach for it when:** a kernel takes long to compile, for example a large template-heavy one.
- **Used with:** `propose_version` before it.
- **Note:** the Source pane's compile time analysis button posts it. An imported kernel is refused because it has no CUDA source to compile.

#### `defines_list`

Lists the preprocessor defines a kernel builds with and what each one does to the source. Defines resolve as a build resolves them, from the request first, then the saved launch record. Never touches a GPU.

- **Takes:** `name`, and optionally `defines` to describe a different set without building it.
- **Returns:** each define's name, value and where it came from, the source lines that use it, and the `#if` regions it makes active or excluded.
- **Reach for it when:** a kernel has `#if` switches and you want to know which branches a define set turns on.
- **Used with:** `source_preprocessed` beside it, then `propose_version` with the `defines` you chose.

#### `source_preprocessed`

Shows a kernel's source after the C preprocessor ran with the build's define set, so you can see which `#if` branches survived. Nothing is built into the artifact. Never touches a GPU.

- **Takes:** `name`, and optionally `defines` to preview another set.
- **Returns:** the preprocessed device source (which includes the expanded headers, so it is large and pages), `excluded_lines` listing the source lines the preprocessor dropped, and the defines used.
- **Reach for it when:** you need to know what code the compiler actually saw.
- **Used with:** `defines_list` and `propose_version`.
- **Note:** the Source pane uses `excluded_lines` to dim dead `#if` branches (webui/ifdim.js).

#### `split_refine`

Reports on the background search for a finer source split. A build maps SASS back to source by splitting statements apart, and when that search runs out of rounds the build publishes with some statements kept whole while a background job keeps narrowing them. Never touches a GPU.

- **Takes:** `name`.
- **Returns:** the job's `state` (`none`, `running`, `ready`, `exact`, `stopped` or `failed`), whether it is still running, and what it reached.
- **Reach for it when:** a build said its split is still refining and you want the finer mapping, which a rebuild picks up once the state is `ready`.
- **Used with:** `propose_version` before and after it.
- **Note:** the web page polls it every 5 seconds while such a build is on screen (webui/splitrefine.js).

#### `import_binary`

Imports a cubin bundle that a Python DSL such as Triton, CuTe DSL or cuTile built, as the artifact `imp__<subject>`. Nothing is compiled, because KernelScope only views and SASS-edits these kernels. Never touches a GPU.

- **Takes:** the bundle as `bundle_b64` (up to 6 MB), as chunks (`upload`, `seq`, `data_b64`, `last`, `commit`), or as a `path` under a configured import root; optionally `subject`.
- **Returns:** the imported artifact's name and version. An identical cubin reuses the current version.
- **Reach for it when:** you need a DSL kernel in KernelScope and its capture client is not posting it for you.
- **Used with:** `import_ir`, `import_launch` and `load_export` after it.
- **Note:** the `kscope_capture` client normally posts bundles itself over HTTP.

#### `import_ir`

Reads the compiler stages of an imported kernel, such as Triton's `.ttir` and `.ttgir`, from the Python line down to PTX. Never touches a GPU.

- **Takes:** `name`, and optionally `stage` (absent lists the stages), `version`, `lines` as `"lo-hi"`, or `at` as `file.py:42` for the IR of one Python line.
- **Returns:** the list of stages with their dialect and line counts, or the numbered lines of one stage.
- **Reach for it when:** you want to see how a Python line of an imported kernel became IR and then SASS.
- **Used with:** `import_binary` before it, then `sass_range` and `artifact_slice`.
- **Note:** this is what the IR ladder pane shows (webui/importview.js).

#### `import_launch`

Stores one captured launch of an imported kernel, meaning its grid, block, parameters and input buffers, so a plan can run it with real data. Never touches a GPU.

- **Takes:** `subject`, `launch` (an `import-launch@1` record) and `files` (the buffer files `launch/<n>.bin` in base64).
- **Returns:** a confirmation naming the kernel, with a note when the launch belongs to an earlier build and is kept only for history.
- **Reach for it when:** you captured a launch by hand and the capture client did not send it.
- **Used with:** `import_binary` before it, then `plan` and `run`.
- **Note:** the `kscope_capture` client normally sends launches itself.

#### `load_export`

Exports a verified SASS edit of an imported kernel as a load entry (`kscope-load@1`) that the user's own Triton or CuTe DSL program loads in place of the cubin it builds. Only a patch whose check passed on the import's current cubin is exported. Never touches a GPU.

- **Takes:** `name` (the imported kernel) and optionally `patch_id` (absent means the active patch).
- **Returns:** the entry's manifest and its files, such as the edited cubin, in base64.
- **Reach for it when:** an edit of an imported kernel is faster and correct, and the user wants it in their program.
- **Used with:** `patches` and `run` with `compare: true` before it.
- **Note:** `kscope-capture pull` calls it for the user.

#### `project_build`

Builds a project target's kernels into its artifact, after optionally merging edited files into the project. With no `target` on a project of several targets, it builds every stale target in order. Never touches a GPU.

- **Takes:** `id`, `target`, `files` (`{relpath: text}` written into the project first) with `base_sha256` to refuse a file that changed under you, `gpu_type` or `arch`, `nvcc_flags` (saved for every target), and `phased`.
- **Returns:** the build reply, as `propose_version` gives it, plus `file_sha256` for your next edit and `write_back`, which lists the files written and skipped.
- **Reach for it when:** you change or rebuild a kernel that lives in a project.
- **Used with:** `project_load` before it, then `project_entries`, `project_run` and `project_trace`.

#### `project_build_upgrade`

Finishes a phased project build, the project form of `recompile_upgrade`. It is a tool of its own because the parked build lives in the project's lane (the per-project request queue). Never touches a GPU.

- **Takes:** `id`, `target` and the `upgrade_token` from the phased reply.
- **Returns:** the committed, verified build, or `upgrade_lost`, which means build again.
- **Reach for it when:** you sent `project_build` with `phased: true`, or a refusal's hint names it.
- **Used with:** `project_build` before it.
- **Note:** the web page sends it on its own.

#### `project_delete`

Deletes a project document, its input files and its derived index. The kernels it built stay in the catalog as scratch kernels. Never touches a GPU.

- **Takes:** `id`, `dry_run: true` to list what would go, and `expect_doc_sha256` or `expect_updated_ns` from that dry run to refuse a document that changed since.
- **Returns:** the deletion plan on a dry run, otherwise a confirmation.
- **Reach for it when:** a person asks you to remove a project.
- **Used with:** `list_kernels` before it.
- **Note:** the catalog's delete dialog posts it after a dry run.

#### `project_entries`

Lists the kernels in each target of a project, with each target's build status. For a target that was never built it scans the source tree instead. Never touches a GPU.

- **Takes:** `id`, and optionally `target`.
- **Returns:** per target, its status (`built`, `stale` or `unbuilt`) with the reason, its artifact name, the kernel rows with their symbols, and `orphaned` settings that no longer match a kernel, plus the project revision and `file_sha256`.
- **Reach for it when:** you need a project kernel's name before running or tracing it.
- **Used with:** `project_load` before it, then `project_run`, `project_trace` and `project_build`.
- **Note:** this is the Project pane's entry list (webui/project.js).

#### `project_load`

Reads one whole project document. Never touches a GPU.

- **Takes:** `id`.
- **Returns:** the document (its files, targets, per-kernel settings and build seeds) and `file_sha256`, the hash of each file that `project_build`'s `base_sha256` expects.
- **Reach for it when:** you want to read or edit a project's files.
- **Used with:** `project_build` or `project_save` after it.
- **Note:** the Project pane and the project files dialog load documents with it.

#### `project_meta`

Sets a project's catalog category and its archived flag. Never touches a GPU.

- **Takes:** `id`, `category` (the heading it sits under in the kernel picker) and `archived`.
- **Returns:** the project id, its category and archived flag as saved, and the document's new `updated_ns`.
- **Reach for it when:** a person asks you to file or archive a project.
- **Used with:** `list_kernels` before it.
- **Note:** the catalog's category and Archive actions post it (webui/catalog.js).

#### `project_run`

Runs one project kernel, or a program (a chain of launches across targets, run the way the project's `main.cu` runs them), with the project's launch plan. It rebuilds stale targets first. Runs on a GPU.

- **Takes:** `id`, then `function` (a name, `target::name` or a symbol) or `program`; launch overrides such as `grid` and `args`; `bench` to time it; `compare` and `ref` for an A/B check; `patch_id`; `gpu_type`; `dry_run` to resolve without a GPU.
- **Returns:** what `run` returns (outputs, a verdict, timings, comparisons), and for a program each buffer's final digest.
- **Reach for it when:** you run or time a kernel that lives in a project.
- **Used with:** `project_entries` and `plan` before it, then `run_status`, `run_result` and `bench_ledger`.
- **Note:** the Project pane's run and time buttons post it.

#### `project_save`

Creates or replaces a project document, such as a `lineinfo-split/project@2` document with `files` and `targets`. Nothing is built. Never touches a GPU.

- **Takes:** `project` (the document), `id` to save it under, and `expect_updated_ns`, where 0 means create only and a stamp refuses a document that changed since you read it.
- **Returns:** the saved id and name, the new `updated_ns` and `file_sha256`.
- **Reach for it when:** you set up a new multi-file project, or change its targets or settings rather than file text.
- **Used with:** `project_load` before it, then `project_build`.
- **Note:** to change only file text, `project_build` with `files` is simpler.

#### `project_trace`

Records a CUDA value trace of one project kernel, which captures the values its source variables take. It instruments the file that defines the kernel, headers included, then runs it and saves the trace against the target's built version. Runs on a GPU.

- **Takes:** `id` and `function`, optionally `target`, launch overrides, `gpu_type`, `warp` (-1 records every warp) and `device_iter_cap` (the first firings kept per site, 25 by default, 0 for all).
- **Returns:** the recorded trace with its launch, as `trace` returns it.
- **Reach for it when:** a project kernel gives wrong values and you need to see them line by line.
- **Used with:** `project_entries` before it, then `trace_get`, `trace_diff` and `trace_explain`.
- **Note:** the Project pane's trace button posts it.

### Launch plans, runs, benchmarks and references

These tools describe how a kernel is launched, run it on a GPU, keep and read its timing history, and judge a build against a pinned reference. The plan (the TOML launch description, or a Python plan that builds one) is the source of truth for every launch, so most of the loop starts with `plan` and ends with `run`, `bench_pair` or `ref_compare`.

#### `plan`

Reads or saves a kernel's launch plan. Without `source` it returns the plan file, or a generated default when the kernel has none yet, and with `source` it saves the text and evaluates it, refusing a plan that does not evaluate unless `allow_broken` is set. Never touches a GPU.

- **Takes:** `name` and `function`, optional `source`, `update` (merge GPU count, argument bindings, placement or bench settings into a TOML plan), `copy_from` (start from another kernel's plan), `comments` and `format`; `project` alone lists a project's programs.
- **Returns:** the plan text, its format and path, the evaluated summary (grid, block, buffers), whether it is stale, what the next run will do with it, and on a save the evaluation result.
- **Reach for it when:** you set up or change how a kernel launches, before any run.
- **Used with:** `kernel_new`, `propose_version` before it, `run`, `sweep`, `bench_pair` after it.
- **Note:** the Launch pane reads and saves plans through this op. `help {topic: "plans"}` has the grammar.

#### `plan_convert`

Converts a kernel's plan between TOML and Python. TOML to Python is a pure text change, and Python to TOML starts from the last good evaluation and freezes any buffers the Python plan made into a content-bound .h5 file. Never touches a GPU.

- **Takes:** `name`, `function`, `to` (`toml` or `python`) and `write` to save and evaluate the result.
- **Returns:** the converted text, the source and target formats and notes about what changed.
- **Reach for it when:** a Python plan blocks a tool that reads TOML only (such as `kbox climb`), or a person wants Python's flexibility.
- **Used with:** `plan`, `plan_eval`.
- **Note:** a plan with `[shapes]` or `[task]` tables refuses to become Python, because a Python plan converts back from one shape. The Launch pane's format switch uses it.

#### `plan_eval`

Evaluates the saved plan, or saves `source` first and evaluates it, and writes the resolved plan and its inputs file. Unlike `plan`, it keeps a source that fails to evaluate, because its job is to show the evaluation. Never touches a GPU.

- **Takes:** `name`, `function`, optional `source` and `format`, and `shape` to evaluate one `[shapes.<name>]` point exactly as a run would.
- **Returns:** the resolved plan, its summary, and on failure the stage, error and traceback (plus `grant_required` when a Python plan needs a trust grant).
- **Reach for it when:** a plan evaluates wrongly and you want the error, or you want to see one sweep point's resolved launch without running it.
- **Used with:** `plan`, `launch_preview`, `sweep`.

#### `plan_generate`

Generates the default launch plan from the kernel's signature, in the `format` you name, else the existing plan's format, else TOML, and with `write` saves it over the current plan and evaluates it. Never touches a GPU.

- **Takes:** `name`, `function`, `format`, `comments`, `write`, and `launch` to replay a stored launch from an imported binary.
- **Returns:** the generated text, notes, the placeholders a person must fill in, and the evaluation when written.
- **Reach for it when:** you want to start a kernel's plan over from the default, or seed a plan from an imported launch.
- **Used with:** `plan`, `import_launch`, `kernel_new`.
- **Note:** `plan` already returns a generated default for a kernel with no plan file, so this is mostly for regenerating over an existing one. The Launch pane uses it.

#### `plan_header`

Reads or saves the header module a Python plan imports, either the shared copy under `plan_headers/` or a plan's own local copy. A save keeps the old text as `<name>.py.prev`. Never touches a GPU.

- **Takes:** `name` and `function` (the plan whose header to read), or `header` alone for a shared one, plus `source` and `scope` (`shared` or `local`) to save.
- **Returns:** the header text, where it lives and which plans use it.
- **Reach for it when:** a Python plan's evaluation fails inside code it imports.
- **Used with:** `plan`, `plan_eval`.
- **Note:** a header is code that runs when a plan evaluates, so saving one is refused (403 `plan_trust`) for an agent with a token, for a non-loopback caller and under `trust.local_python=never`. Reading is open. The Launch pane edits headers.

#### `plan_trust`

Grants one exact Python plan text, and its header, permission to run as local Python when the server's `trust.local_python` setting is `ask`. The grant covers the hash of the plan and header, so editing either asks again. Never touches a GPU.

- **Takes:** `name` and `function` of a kernel whose plan is Python.
- **Returns:** the recorded grant and the server's trust setting.
- **Reach for it when:** a run or `plan_eval` answers with `grant_required` and a person agrees to run that plan.
- **Used with:** `plan_eval`, `plan_convert` (converting to TOML needs no grant).
- **Note:** only a human principal may grant. A caller with an agent token gets 403, while a bare loopback caller counts as the local human. No web page button posts it.

#### `launch_spec`

Reads, merges or clears a kernel's remembered launch and build record, which sits under the plan. The launch part (grid, block, shared memory, dims, GPU type) is what runs inherit when no plan or request says otherwise, and the build part (fast-math policy, extra nvcc flags, unroll override, compiler) applies to every rebuild. Never touches a GPU.

- **Takes:** `name`, optional `function`, `launch` or `build` objects to merge, `seed` to fill only unset fields, `clear` to reset.
- **Returns:** the whole resolved record, the resolved nvcc flag list and where each field came from.
- **Reach for it when:** a build or launch differs from what you sent and you need to see the stored layer, or you want a build setting to stick.
- **Used with:** `propose_version`, `launch_preview`, `run`.
- **Note:** the Compile pane reads and writes the build part.

#### `launch_preview`

Answers what one verb would launch for a kernel, and which layer each field came from (the request, the plan, the stored launch or a default), without compiling, dispatching or saving anything. Never touches a GPU.

- **Takes:** `name`, `function`, `verb` (one of `build`, `run`, `profile`, `trace`, `ktime` or `sass_trace`, `run` by default), and any launch keys you would send (`grid`, `block`, `shmem`, `args`, `plan`, `shape`, `stored_launch`).
- **Returns:** the resolved grid, block, shared memory and arguments, each field's provenance, and the refusal the real call would hit.
- **Reach for it when:** a run launches an unexpected shape, or before a costly trace or ktime run.
- **Used with:** `plan`, `launch_spec`, then the verb itself.
- **Note:** no web pane posts it. `run {dry_run: true}` gives a similar answer for `run` only.

#### `readback_preview`

Answers what the next run would save in its .h5 file and bring back with the reply: each buffer's element count, the bytes against the reply budget, what would be cut to fit, and the same for every choice of the save settings. Nothing runs. Never touches a GPU.

- **Takes:** the run's launch keys (`name`, `function`, `patch_id`, `plan`, `shape`), and the save settings `readback`, `readback_elements`, `readback_storage` and `capture`. Send the same `capture` the run will use, because an MCP `run` defaults to `outputs` (unless the plan names one) while this preview defaults to `both`.
- **Returns:** a per-buffer table of counts and bytes for each choice, and whether it fits.
- **Reach for it when:** a kernel has large buffers and you need the run to keep particular outputs whole.
- **Used with:** `run`, `h5_list`, `h5_slice`.
- **Note:** this feeds the save line in the Output pane. An agent rarely needs it, because `run` itself reports what it cut.

#### `run`

Runs the kernel on a GPU through KernelBox and checks its outputs. With `bench` it also times it, with `compare` it runs an A/B against the original or a reference, and with `patch_id` it runs a SASS-edited cubin (a patch). Runs on a GPU.

- **Takes:** `name`, `function`, `gpu_type`, optional `patch_id` or `version_id`, launch keys (`plan`, `shape`, `grid`, `block`, `args`), `bench`, `compare`, `ref` (`"ref"`, `"stated"` for the source's stated reference without moving the pin, `"v_..."`, or `"patch:..."`), `expected` (`false` skips the plan's `[expected]` checks), `sanitize`, `same_as`, `readback_storage`, `wait_s`, `detail`.
- **Returns:** a brief with the verdict, the outputs' first values, the launch and its source, the GPU, timing medians when benched, the A/B verdict when compared, each buffer's whole-buffer digest, `readback_storage` (what storage the run used, and how to get whole buffers when it kept only a selection), and a `run_id`.
- **Reach for it when:** you need to know whether a build or patch is correct and how fast it is.
- **Used with:** `plan` and `propose_version` before, `runs`, `bench_ledger`, `ktime`, `bench_pair` after.
- **Note:** past `wait_s` (45 seconds by default) it answers `pending` with an id for `run_status` and `run_result`. It dispatches the `sassrun` op, which the Run button posts as `/api/sassrun`.
- **Note:** `readback_storage` defaults to `"auto"`: buffers come back whole and hashed only while a run's buffers total under 1 MiB, and past that only the selected elements come back, so digests may be null. On a KernelBox that cannot slice returns on the GPU or did not answer its capability probe, and for a compare on one that cannot compare whole buffers on the GPU, `"auto"` reads every buffer whole and the reply's note says why. Send `"full"` for whole-buffer digests, a `same_as` baseline or an .h5 that can grow past the selection. A `same_as` run takes `"full"` by default and refuses a baseline that kept no digests before any GPU time. A plan's `[expected]` and `compare: true` judge whole buffers whatever the storage (a packed output's compare only as far as it is read back).

#### `run_status`

Says where a pending run, profile or ktime run is: its state, how long it has been in that state, its place in the GPU queue and its recent states. Never touches a GPU.

- **Takes:** `id`, the id a pending reply gave, and `wait_s` (0 to 900 s) to wait for the run to finish first.
- **Returns:** whether it is done, the state and timings, the GPU queue position and a hint naming the next call.
- **Reach for it when:** a call answered `pending`, or a client timed out and you want to know whether the run went on.
- **Used with:** `run`, `profile`, `ktime`, `bench_pair` before it, `run_result` after.
- **Note:** an unknown id after a restart refuses with a hint to look in `runs`, where a finished run is still recorded.

#### `run_result`

Returns a pending run's reply once it is done, the same object every time it is asked, or the pending reply while it is still going. Never touches a GPU.

- **Takes:** `id`, `wait_s` (0 to 900 s) to wait for the run to finish, and `detail` for the reply's size.
- **Returns:** the reply the original call would have given, or the pending payload once `wait_s` runs out.
- **Reach for it when:** a call answered `pending`: `run_result {id, wait_s: 45}` returns as soon as the run is done, so call it again rather than polling `run_status`. A waiting read holds no serve slot.
- **Used with:** `run_status`, `run`, `runs`.
- **Note:** it only knows runs that went pending. A run that answered directly is read with `runs {run_id}`. The Timing tab uses it to collect a pending pair.

#### `gpu_queue_cancel`

Cancels one of your own rows in the shared GPU's queue, waiting or running, by asking KernelBox as you. KernelBox's own ownership check decides, so another person's row is refused and left alone. It runs nothing on a GPU itself.

- **Takes:** `id`, the integer id of a `gpu_queue` row that `status` shows with `cancellable: true`.
- **Returns:** whether it was cancelled, the state it was in, and whether its slot is free yet.
- **Reach for it when:** a queued or stuck GPU run of yours should not go on and the serve's own `cancel` cannot reach it.
- **Used with:** `status` before it.
- **Note:** refused on Your Modal GPU, which keeps no shared queue, and on a server that cannot tell people apart. The GPU queue list in the boundary popover uses it.

#### `runs`

Lists the stored runs (plain runs, ktime, profile and SASS trace captures, plus runs that failed before they were stored), newest first, one compact row each with its verdict and bench median. With `run_id` it returns that one run whole. Never touches a GPU.

- **Takes:** filters `name`, `function`, `kind`, `version_id`; paging `limit` and `offset`; `format`; `run_id` for one run; `kinds` for each kind's newest run.
- **Returns:** rows with run id, kind, time, kernel, patch, GPU, ok, median in microseconds and verdict; for one run its stored record, bench rows and buffer table.
- **Reach for it when:** you need an earlier result, or a client lost a reply.
- **Used with:** `run`, `bench_ledger`, `ktime_get`, `profile_get`.
- **Note:** the History pane's runs view shows the same index.

#### `bench_ledger`

Returns a kernel's benchmark history and, per GPU and kernel, the baseline (the oldest original timing), the best patch, the fastest timing and a noise-aware verdict on best against baseline. It can also judge two runs against each other, or read one `bench_pair` call back. Never touches a GPU.

- **Takes:** `name`, filters `function`, `gpu_type`, `gpu`, `since`, `side`, `limit`; `vs` (two run ids); `pair` (a `bench_pair` run id).
- **Returns:** the ledger rows, the per-GPU summaries and, for `vs` or `pair`, the call with its noise.
- **Reach for it when:** you ask whether an edit really beat the baseline across runs, or which patch is best so far.
- **Used with:** `run {bench: true}`, `bench_pair`, `runs`.
- **Note:** the ledger listing at the foot of the Timing tab reads it.

#### `bench_pair`

Times two kernels of one artifact against each other in a single GPU dispatch, in ABBA rounds (A, B, B, A), so both run on the same board under the same conditions. It returns each side's outputs and time and a call on whether b is faster than a, or why there is no call. Runs on a GPU.

- **Takes:** `name`, `a` and `b` (each a single run's launch keys such as `function`, `patch_id`, `version_id`, `plan`, `shape`), `rounds`, `bench`, `outputs: "same"` to check b's outputs against b's plan tolerance (`within_tol`, not bitwise identity), `detail` (defaults to `"brief"` on MCP; pass `"standard"` or `"full"` for per-round payloads), `gpu_type`, `wait_s`.
- **Returns:** each side's time and outputs, `delta_pct` (negative means b is faster), the noise and the call, and a run id.
- **Reach for it when:** you need a trustworthy speed comparison of two kernels or two versions.
- **Used with:** `run`, `bench_ledger {pair}`, `power_get`.
- **Note:** the Timing tab's "Time against…" picker posts it.

#### `sweep`

Runs every point of the plan's `[sweep]` table (every shape when there is none) from one build, batched into as few dispatches as it can, and gives a verdict per point and an aggregate. With `compare` it also checks outputs against a reference build and reports the geometric-mean speedup. Runs on a GPU.

- **Takes:** `name`, `function`, optional `patch_id`, `plan`, `points` (a subset), `compare`, `ref` (`"ref"`, `"stated"`, `"v_..."`, or `"patch:..."`), `bench`, `gpu_type`, `limit`.
- **Returns:** per-point rows (capped), the aggregate, the worst point, the speedup when compared, and a `sweep_id` for the full record, or `stored: false` with `store_note` when the record was not saved.
- **Reach for it when:** a change must hold across many problem sizes, not one shape.
- **Used with:** `plan` (to write the `[sweep]` table), `sweep_get`.

#### `sweep_get`

Pages through the rows of a stored sweep, because `sweep` returns only the first rows. Never touches a GPU.

- **Takes:** `name`, `sweep_id` (`sw_` and 16 hex digits), `offset`, `limit` (at most 64), and `reference` (`{sweep_id?, function?, point?}`) to judge every row against one stored row, of this sweep or of another stored sweep of the artifact.
- **Returns:** the requested rows of the sweep record and the aggregate, and with `reference` each row's `vs_ref` against that row. A row of another sweep has `same_dispatch: false` and a `why` that names only what differs for it, such as its build, and the reply's `reference` carries a `note` that times may have drifted between the two sweeps.
- **Reach for it when:** a sweep reply said rows were cut and you need the rest, or you want an earlier sweep's row (the build before an edit) as the reference.
- **Used with:** `sweep`, `sweep_list`.

#### `sweep_list`

Lists an artifact's stored sweeps, newest first, without their rows. Each artifact keeps its newest 200 sweeps, all its kernels together: in a folder the cap manages, a sweep removes the oldest past 200, and a folder that held more before the cap keeps them all. Never touches a GPU.

- **Takes:** `name`, `function` (only the sweeps that ran this kernel), `limit` (at most 50, default 20), `before` (the `next` of the page before).
- **Returns:** each sweep's id, time, kernels, point count, plan, patch, cubin sha256, saved version, GPU type, aggregate and reference row, whether its rows can be judged against another reference, `next` (with `function`, at most max(50, limit × 3) records are read and `next` says where the scan stopped), `cap`, `count`, `at_cap`, `over_cap`, `capped` (the cap manages the folder) and `prunes` (the next sweep removes the oldest), and a 503 `sweeps_unreadable` when the folder cannot be read.
- **Reach for it when:** you need a sweep you ran earlier, for example the one from before a rebuild to judge a new sweep against.
- **Used with:** `sweep_get`, `sweep`.

#### `sweep_plan_edit`

Shows, or with `save` writes, an edit of a kernel's `[sweep]` points, product axes and `max_points` in the plan text that sets them: its TOML plan file, saved and evaluated as a plan save is, or the `#plan` block of its source, which a save rebuilds once with the version it read. Only the changed keys' lines change, and the edited text must read back as the asked sweep. Never touches a GPU.

- **Takes:** `name`, `function`, `plan` (main or named), `sweep` (`{points?, product?, max_points?}`, a key absent stays and null removes it; `product` is a patch of its axes, `{axis: [values] | null}`, so an axis left out keeps its text byte for byte), `save`, `base_sha256` (the preview's, required with `save`), `version_id` (the preview's, for a block's save) and `inline_artifact`.
- **Returns:** where the edit goes (`where`, `where_words`), `base_sha256`, the sweep before and after, `changed`, the diff rows with the file's own line numbers, and for a block `version_id`, `lines_moved`, `also_applies_to` and `overridden_by_file`; a save adds `saved`, and the evaluation or the build's reply. A save of the source that fails after its build began says what the disk holds (`disk_holds`: `before`, `edit` or `other`, with `source_on_disk` for the last two); a refusal before that says nothing was written and carries no disk fields. A text that moved since the preview refuses `plan_changed`, before any other refusal of the kernel's state, and a source that is not its last build's text `unbuilt_source`.
- **Reach for it when:** a person's Sweep tab changes the sweep; an agent usually rewrites the plan with `plan {source}` instead.
- **Used with:** `sweep`, `plan`.
- **Note:** a Python plan, a project's plan, a twin, a tree source and a block in an included file are refused by name. docs/PLAN_SWEEPS.md has the rules.

#### `climb`

Runs kbox climb ([CLIMB.md](../../studio/kernelbox/docs/CLIMB.md)) on a kernel: each try is a version of it, checked on hidden inputs (correctness, poison, determinism), timed in paired rounds against the incumbent, and kept only when it is right and faster. The serve runs `python -m kernelbox.climb` in a subprocess, so the gates and the journal are kbox climb's own. `init` and `try` run on a GPU, `load` only builds, and the reads (`status`, `log`, `best`, `show`) answer at once on no lane.

- **Takes:** `name`, `action` (`init`, `try`, `load`, `status`, `log`, `best` or `show`), `task` (init: `bench/<board>/<task>` or `examples/climb/<task>` of the repo; an unknown one's refusal lists them), `version_id` (try: default the current version), `note`, `force` (init over an existing climb), `again` (try a version tried before through every gate again), `allow_unverified` (init and try: a candidate whose schedule climb cannot read), `workdir` (load: a shell climb's workdir under the serve's read roots), `candidate` (load and show: a try id; load defaults to the incumbent), `gpu_type`, `wait_s`.
- **Returns:** the try's record without its bulk (`id`, `verdict`, `accepted`, `refused_by`, its gates, per-shape calls and its candidate's registers), the incumbent (with its version when this try is kept), the try's own `launches` resolved on each shape, and a `next`: with `launches`, the `ktime` call that uses the first shape's; else the reads (an accepted init's names `get_version` and `propose_version`, a refused one's how to init again). A read returns kbox climb's own JSON without paths or bulk (one row per try for `log`) and `versions`, which maps each try's id to its version.
- **Reach for it when:** a change should be kept only if it is right on inputs you cannot see and faster on the task's shapes, with a journal of every idea.
- **Used with:** `propose_version` (the version to try), and `ktime`, `sass_trace` or `compare` on a try's version.
- **Note:** a version is tried with its own nvcc flags and defines. One whose bytes climb would not make from its source and flags is refused by name (`not_rebuildable`): a SASS edit or inline-SASS build, a build of a source KernelScope's unroll setting rewrote, a source with `__sass__`, `__clk__` or `__print_cycles__` blocks, one that includes a file beside it, or any include on a serve that sets a header search path such as `CPATH`. A build for another arch than the task's, and a GPU of another arch (named, or the serve's default when `gpu_type` is left out), are refused as `arch_mismatch` before anything is sent, and a version with an nvcc flag past the safe policy as `unsafe_flags`: every repo task is `sm_120a`, so pass the `gpu_type` of such a board. A try's own launch (its `// climb-launch:` line) is not saved into the plan and comes back as `launches`, `{shape: {grid, block, shmem}}`, which `next` spells as a `ktime` call; `run` takes the same keys. init makes the task's baseline the kernel's version, with the task's plan. On a serve that sandboxes its tools (personal, public or `KSCOPE_TOOL_SANDBOX`), the climb's compilers read and write only its candidates, never `climb.json` or another file.

#### `power_get`

Returns a timed run's phased timing detail: either the table of per-interval time, power, clocks and temperature, or the raw power series. It reads what KernelScope already copied and never calls KernelBox. Never touches a GPU.

- **Takes:** `run_id`, optional `name`, `side` (for a compare or a pair), `round`, `part` (`intervals` or `series`), `columns`, `rows`.
- **Returns:** the selected table or series, or where the copy stands if it has not arrived yet.
- **Reach for it when:** a timing looks throttled or noisy and you want the power and clock evidence.
- **Used with:** `run {bench: true}` or `bench_pair` with phased timing, whose replies name the handle.
- **Note:** only runs timed with phased timing have this data. The Timing tab's Power and clocks card reads it.

#### `ref_set`

Pins, reads or clears a kernel's reference, the frozen version that comparisons measure against. The pin holds only what a person or an agent pinned: no build writes it. Pinning `current` (resolving to the runnable promoted patch on inline-SASS builds) or a version freezes it; `version: "stated"` builds the source's stated twin when needed and pins it; `clear: true` leaves nothing pinned. Never touches a GPU, except that pinning `"stated"` may build the twin.

- **Takes:** `name`, `version` (`"current"`, `"current:<other>"`, `"stated"`, a `v_…` id or `patch:…`) and optional `function` to pin, `clear: true` to unpin; neither reads.
- **Returns:** the pinned reference and, when the twin the kernel's source states is built for its current build, that twin as `stated`.
- **Reach for it when:** you want later runs, SASS diffs and `ref_compare` to measure against a fixed baseline.
- **Used with:** `ref_compare`, `run {compare: true, ref: "ref"}`, `sass_diff`, `ref_config`.
- **Note:** a compare against the source's own reference needs no pin: `ref: "stated"`, or `ref_compare` with nothing pinned, builds it on demand. The header's `ref` popover, History, Look mode, and the SASS pane's diff mode use it.

#### `ref_config`

Reads, stores or clears the acceptance predicate for a kernel's `ref: "ref"` comparisons, the rule for how far outputs may differ from the pinned reference and still pass. With nothing stored, or for `"original"`, `"stated"`, or ad-hoc versions, a compare judges outputs with the plan's `atol` and `rtol`, else 1e-5 for both. Never touches a GPU.

- **Takes:** `name`, `acceptance` (the predicate) to store, `clear` to remove it; neither reads.
- **Returns:** the stored predicate and the reference pin it was written against.
- **Reach for it when:** a correct but reordered floating-point kernel fails a compare on bit differences.
- **Used with:** `ref_set`, `ref_compare`, `run {compare: true}`.
- **Note:** the vs-ref strip's settings use it. The predicate grammar is in `studio/kernelscope/docs/ACCEPTANCE.md`.

#### `ref_compare`

Compares the current build against the pinned reference, `"stated"` (this source's reference, the default when nothing is pinned), or an explicit version in one call: outputs and timing, usually from one `bench_pair` on identical inputs (a few requests, such as `bench: false` or `numscope: true`, use a one-run compare instead and say so in `perf.path`), then the SASS diff and the value comparison. Each part answers or refuses on its own. Runs on a GPU.

- **Takes:** `name`, `function`, `gpu_type`, launch keys (`plan`, `shape`, `grid`, `block`), `ref` (`"ref"`, `"stated"`, `"v_..."`, or `"patch:..."`), `expected` (`false` skips plan `[expected]` checks), `bench` (default a short timing, `false` for none), `ref_launch`, and `sass` and `values` to choose those parts.
- **Returns:** an outputs verdict under the acceptance predicate, a perf verdict, the SASS diff, the value comparison, a one-line summary and the stored run id.
- **Reach for it when:** you want the whole "is this better than the reference" answer at once.
- **Used with:** `ref_set`, `ref_config`, `bench_pair`, `sass_diff`.
- **Note:** with no `ref` it takes the pin, else this source's reference, which it builds when needed (and is charged as a build); the reply's `ref.kind` says which. It refuses `no_reference` when nothing is pinned and the source states no reference, or for `ref: "ref"` with nothing pinned, and `ref_moved` (with `ref` naming the new pin) when the pin moved while a one-run compare ran. The header's "vs ref" strip posts it.

### Measuring: ktime, SASS trace, CUDA trace and NCU profiles

These tools measure a built kernel and read the measurements back. Each family has one tool that runs on the GPU and stores what it recorded under a run id (`rn_…`, or `tr_…` for a CUDA trace), and read tools that page, digest, query or diff the stored record without touching the GPU again.

#### `ktime`

Measures per-instruction timing (ktime): it builds an instrumented copy of the cubin that reads the clock around every scoreboard and barrier wait, runs it on the GPU through KernelBox, and stores the per-warp wait timeline. Runs on a GPU.

- **Takes:** `name`, `function`, optionally `patch_id` or `version_id`, `gpu_type`, the launch keys, `quick`, `summary_only`, `points` (which rows or `__mark__`s to time), `warps`, `capture_mode`, and `check` or `plan_only` to stop before the GPU.
- **Returns:** the stored run id, a summary (headline, key metrics, top waits), the per-point table and, unless cut, the warps; past `wait_s` a pending id for `run_status` and `run_result`.
- **Reach for it when:** you need to know where a kernel's cycles go.
- **Used with:** itself with `check: true` first on a big kernel, then `ktime_report`, `ktime_get`, `ktime_diff`.
- **Note:** the Warp timeline tab posts it.

#### `ktime_diff`

Compares a stored ktime run with an earlier one: kernel cycles and every point's cycles on both sides, with the change. The other side is `ref_run_id`, or else the newest earlier run whose launch, GPU and capture settings all match, and a run missing one of those facts is never picked automatically. Never touches a GPU.

- **Takes:** `run_id` or `name` (its newest run), optionally `function` and `ref_run_id`.
- **Returns:** the ktime_diff@1 document, with both sides' facts, the per-point deltas, and a list of earlier comparable runs.
- **Reach for it when:** you edited the SASS and want to see which waits got shorter or longer.
- **Used with:** two `ktime` runs before it.
- **Note:** the result tabs' "vs previous" comparison uses it.

#### `ktime_get`

Reads a stored ktime run back: the newest for a kernel, or one run by id, in pages. A failed run's id (`rf_…`) returns its failure record whole. Never touches a GPU.

- **Takes:** `run_id` or `name`, optionally `function` and `patch_id`, `list_only` for the run list, `summary_only`, `warps_page` to page warps.
- **Returns:** the stored ktime@1 document (summary, point table, warps as columns), or the list of stored runs.
- **Reach for it when:** you lost a `ktime` reply, want the warps a summary left out, or need the list of runs.
- **Used with:** `ktime` before it, `ktime_report` or `ktime_query` after it.
- **Note:** the Warp timeline tab reads stored runs with it.

#### `ktime_marks`

Lists the timeline marks of one kernel from all three sources (`__mark__` statements in the CUDA source, `.mark`, `.begin` and `.end` rows in `__sass__` blocks, and marks set in the SASS pane), each placed on the current listing or given the reason it could not be. It also adds, renames, moves, removes or confirms a SASS-pane mark. Never touches a GPU.

- **Takes:** `name`, `function`, optionally `patch_id`, `op` (`list` by default), `mark` for a write, and `sass_sha256` or `cubin_sha256` to refuse a stale listing.
- **Returns:** the ktime_marks@1 listing, each mark with its status, which is `placed`, `moved` or `check` for a timed mark and `ambiguous`, `orphan` or `not_placed` for one that is not timed.
- **Reach for it when:** you want to time named spans with `points.marks` and check where each mark lands first.
- **Used with:** `ktime` with `points.marks` after it.
- **Note:** the SASS pane's marks column and the launch pane use it.

#### `ktime_query`

Runs one read-only SQL SELECT over a stored ktime run, whose warps, points and loop firings become tables in a database built on first use. Never touches a GPU.

- **Takes:** `sql` (or `".schema"` for the tables and columns), `run_id` or `name`, optionally `function`, `patch_id`, `limit` (1 to 2000 rows) and `timeout_s` (at most 30 seconds).
- **Returns:** the rows as compact tab-separated text.
- **Reach for it when:** the report's fixed views do not answer your question, for example the slowest firings of one point on one SM.
- **Used with:** `ktime` before it, `ktime_report` beside it.
- **Note:** no web pane uses it.

#### `ktime_report`

Digests a stored ktime run into a few kilobytes for an agent: the summary, the per-point table, the median warp's timeline, how many warps are alive and waiting over time, and the occupancy accounting. It can instead return a warp table or per-SM rows. Never touches a GPU.

- **Takes:** `run_id` or `name`, optionally `function`, `patch_id`, `buckets`, `top`, `by`, `bytes` and `roof_gbs` (for a memory-speed line), `warp_table`, `by_sm`, `format`.
- **Returns:** the ktime_report@1 report as text, JSON or both, with no raw warps.
- **Reach for it when:** you have a ktime run and want to read it without pulling the whole document.
- **Used with:** `ktime` before it, `ktime_query` for anything it lacks.
- **Note:** it prints what the `lineinfo-split ktime-report` command prints, and no web pane uses it.

#### `sass_trace`

Records every destination register write of every SASS row for a range of warps, on the GPU, by running an instrumented cubin beside the original in one dispatch and checking that their outputs agree. Runs on a GPU.

- **Takes:** `name`, `function`, optionally `patch_id` or `version_id`, `gpu_type`, the launch keys, `warps` (block 0's first 8 by default), `range`, the filters `dest`, `rows` and `opcode`, `sass_blocks`, `plan_only`.
- **Returns:** the run id, the trace document's summary (records kept and lost), and the first page of one warp's records.
- **Reach for it when:** you need the actual values a SASS edit computes, for example to find the row where a patch first goes wrong.
- **Used with:** `sass_trace_get` for more pages.
- **Note:** the SASS trace tab posts it.

#### `sass_trace_get`

Reads one page of a stored SASS trace: one warp's records for the lanes asked, filtered by destination, row or opcode. Never touches a GPU.

- **Takes:** `run_id` or `name`, optionally `function`, `patch_id`, `warp`, `lanes`, `offset`, `limit`, `dest`, `rows`, `opcode`, `format`, `list_only`.
- **Returns:** the page of records as columns, rows or text, or the list of stored SASS traces.
- **Reach for it when:** a `sass_trace` reply showed only its first page, or you want another warp or lane.
- **Used with:** `sass_trace` before it.
- **Note:** the SASS trace tab reads stored traces with it.

#### `trace`

Records a CUDA source-level value trace of one warp: the source is compiled with probes, run on the GPU, and every probed sub-expression's value is kept per lane. With `scope: "block"` it traces only the boundaries of the `__sass__` blocks against their plain CUDA `else` twin. Runs on a GPU.

- **Takes:** `name`, optionally `kernel` (or `function`), `warp` (`-1` for all), `gpu_type`, the launch keys, `version_id`, `scope` and its block keys.
- **Returns:** one entry per kernel with its trace id (`tr_…`), the record count, and any hang or NaN and infinity flags.
- **Reach for it when:** a kernel gives wrong answers, hangs or produces NaNs and you want to see values at the source level.
- **Used with:** `trace_get`, `trace_explain`, `trace_diff` afterwards.
- **Note:** it traces the source, so it takes no `patch_id`. The CUDA trace tab posts it.

#### `trace_diff`

Aligns two stored CUDA traces and reports where they first diverge, with the dataflow around it and per-thread lines, and stores the result as a tdiff@1 unless `store` is false. Never touches a GPU.

- **Takes:** `a` (the reference trace id), `b` (the trace under test), optionally `threads` and `store`.
- **Returns:** the verdict, the first divergence, and per-thread differences as text.
- **Reach for it when:** an edited kernel's values differ from the original's and you want the first place they part.
- **Used with:** two `trace` runs or `trace_list` before it.
- **Note:** the result tabs' comparison and the pair loop use it.

#### `trace_explain`

Explains a stored CUDA trace without recapturing it: its verdict, the point where a hang stopped making progress, where NaNs or infinities first appear, and the dependency chain behind them, optionally against a reference trace. Never touches a GPU.

- **Takes:** `id`, or `name` with optional `function` for the newest, optionally `against` (a reference trace id) and `sources`.
- **Returns:** the explanation as text. Over MCP the source listings are left out unless you send `sources: true`.
- **Reach for it when:** a trace says the kernel hung, produced NaNs or diverged and you want the cause.
- **Used with:** `trace` before it, `trace_get` for the raw values.
- **Note:** no web pane uses it.

#### `trace_get`

Reads a stored CUDA trace: its verdict and one page of its waveform, which is lanes by recorded instances, filtered by lanes, source lines, sub-expressions or iterations. Never touches a GPU.

- **Takes:** `id`, or `name` with optional `function` for the newest, optionally `warp`, `lanes`, `lines`, `parts`, `iter`, `offset`, `limit`, `format`.
- **Returns:** the verdict and the page as matrix text, objects or per-lane records.
- **Reach for it when:** you want to read the values a `trace` recorded.
- **Used with:** `trace` or `trace_list` before it.
- **Note:** the pair loop uses it.

#### `trace_list`

Lists the stored CUDA traces, trace diffs or both, newest first, one row each. Never touches a GPU.

- **Takes:** optionally `name`, `function`, `kind` (`trace`, `diff` or `all`), `limit`, `offset`, `format`.
- **Returns:** one row per stored trace or diff, as tab-separated text or objects.
- **Reach for it when:** you need the id of an older trace, for example as a reference for `trace_diff`.
- **Used with:** `trace_get`, `trace_diff`, `trace_explain` after it.
- **Note:** the result tabs' comparison and the pair loop use it. The `runs` tool does not list CUDA traces.

#### `profile`

Profiles the original or a patched cubin with Nsight Compute (NCU) on a remote GPU through KernelBox, and stores the parsed profile. Runs on a GPU.

- **Takes:** `name`, `function`, optionally `patch_id` or `version_id`, `gpu_type`, the launch keys, `profile`, `sections` or `metrics`, `source` for the per-instruction stall page, `report` for the `.ncu-rep` file.
- **Returns:** the speed-of-light, occupancy and throughput summary, raw metrics, the stored profile record, and its diff against the reference version.
- **Reach for it when:** timing says a kernel is slow and you want hardware counters on why.
- **Used with:** `profile_source`, `profile_diff`, `profile_get` afterwards.
- **Note:** any KernelBox token may profile on Modal and on a server whose ncu does not run as root. Only a local-GPU KernelBox that runs ncu through sudo (`KBOX_NCU_SUDO=1`) refuses a non-admin token, and a deployment without profiling refuses everyone (its status shows `capabilities.profile_unavailable`). Cooperative launches are refused. The Profile tab posts it.

#### `profile_diff`

Compares two stored NCU profiles: the newest against the reference version, a named run against the reference, or an explicit pair. Never touches a GPU.

- **Takes:** `name`, optionally `run_id`, `ref_run_id`, or `vs: "previous"` for the previous comparable profile.
- **Returns:** the profile_diff document with the metric deltas, or the reasons the two are not comparable.
- **Reach for it when:** you want two profiles side by side after the `profile` reply is gone, or a pair other than the reference.
- **Used with:** two `profile` runs before it.
- **Note:** the Profile tab's comparisons use it. A fresh `profile` reply already carries the diff against the reference.

#### `profile_get`

Reads one stored profile back: its record (metrics, summary, stalls, clock, report details) as `profile` answered it. Never touches a GPU.

- **Takes:** `name`, optionally `run_id` (else the newest), `function`, `patch_id`.
- **Returns:** the stored profile record and its summary.
- **Reach for it when:** you did not keep a `profile` reply.
- **Used with:** `runs {name, kind: "profile"}` to find run ids, `profile` before it.
- **Note:** it does not list profiles, and the pair loop uses it.

#### `profile_source`

Returns a stored profile's per-instruction page: for each SASS row, the warp stall samples by reason and the executed counts. When a profile kept its `.ncu-rep` but the page was never extracted, it runs NCU on the server host to extract it. Never touches a GPU.

- **Takes:** `name`, and either `function` (the newest profile of that kernel) or `run_id` (one stored profile), optionally `sass_sha256` (the newest page of that exact listing), `top`, `min_share`, `reason`, `with_text`, `format`.
- **Returns:** the hottest rows with their stall reasons, as tab-separated text or the whole page.
- **Reach for it when:** you want to know which SASS instructions stall and why.
- **Used with:** `profile` with `source` before it.
- **Note:** the SASS pane's ncu column reads it.

### Reading and editing SASS

These tools read a kernel's SASS (the GPU machine code) through the same models the SASS pane draws, edit it into a patch (a SASS-edited cubin), and move between patches. Most of them work on the artifact (the per-kernel JSON of SASS mapped to source) by `name` and `function`, and only a few dispatch to a GPU.

#### `sass_banks`

Models the register-file bank conflicts of one SASS listing, row by row: the reads per bank, which operands the reuse cache serves, and the stall cycles the conflicts cost with the reuse flags as encoded and with no reuse at all. These are register banks, not shared-memory banks. Never touches a GPU.

- **Takes:** `name` and `function` (and `patch_id` for a retained patch), or a posted listing (`arch`, `ic`, `rw`, `regs`, `blocks`, `edges`); `format` `text` gives one line a row, cut by `rows`.
- **Returns:** per-row bank reads, reuse hits, conflict and stall cycles, the law's arch, or a named refusal when the arch has no bank law.
- **Reach for it when:** you want the bank cost of a listing on its own, including what it would cost without reuse flags.
- **Used with:** `sass_pipe`, `sass_range`, `sass_textedit`.
- **Note:** the SASS pane's bank column now comes from `sass_pipe`, which carries the same bank model, so no pane posts this tool.

#### `sass_pipe`

Runs the SM pipeline model over one SASS listing: a one-warp, straight-line walk that gives each row its issue cycle, the unit it issues to and how long that unit stays busy, when its result is ready, its guard, its barriers and its operand reads by port and bank. Never touches a GPU.

- **Takes:** a listing by `name`, `function` and optional `patch_id`, or a posted listing (`arch`, `ic`, `sass`, `rw`, `regs`, `blocks`, `edges`); `mem_cycles` (a 32-bit global load's cycles, by default the arch's measured L1 hit), `warps` (warps per SMSP, sm_120a), `bank_stall_hides`, `rows` (a `[lo, hi)` window) and `format` (`text`, `tsv`, `rows` or `json`). Use `format="tsv"` for a script and `blocks="sass"` to list source blocks. Use `block_line` and a zero-based `instance` for a single copy, or `src_lines` for an inclusive source range. Set `loop_iters` from 1 to 8 and `perspectives=true` to compare memory and warp settings.
- **Returns:** text by default for a named function. TSV results have one instruction or source block per row. Comparisons have a separate summary table. Large tables spill to a workspace file. `save_tsv` saves a small result too and `tsv_path` selects its location, except on a public or personal serve, which refuses `tsv_path` and writes to its products folder.
- **Reach for it when:** you want to see where a static schedule loses cycles before you time it on silicon.
- **Used with:** `sass_range`, `sass_deps`, `ktime`, `sass_textedit`.
- **Note:** this is the SASS pane's pipeline view and its bank column. An arch with no pipe law is answered as uncalibrated, with a warning.

#### `sass_pane`

Computes the SASS pane's analyses for a posted listing: the B-in-flight column, each row's share of the range readout, or one scoreboard chip's focus. Never touches a GPU.

- **Takes:** `insns`, the listing's rows in order, and `flow`, its control words and flow facts; optional `arch` and `focus` (`kind` `wait` or `set`, `at`, `sbs`).
- **Returns:** `memory` and `range` arrays, or `focus` and `queues_absent` when the scheduler cannot supply the wait queues.
- **Reach for it when:** you need the same analysis as the SASS pane for a listing you already hold.
- **Used with:** `sass_pipe`, `sass_range`, `sass_sb_queues`.
- **Note:** the page posts its listing and keeps the answer. The serve keeps no memo, and the request is subject to the serve's body limit. This tool is in the full profile.

#### `sass_pipes`

Looks up which pipe each SASS form issues to, from the arch's pipe catalog in sass-isa, and where the timing law covers the arch, the physical units and steering order too. A form is the mnemonic with its modifiers, such as `LDG.E.128`. Never touches a GPU.

- **Takes:** `arch` (required) and `ops`, a list of forms; or `name`, which adds every form of that artifact.
- **Returns:** per form its pipe, label, sub-pipe and where that came from, or null when the catalog names no pipe.
- **Reach for it when:** you are choosing instructions for an edit and want to know which pipe one uses, with no kernel built.
- **Used with:** `sass_pipe`, `inline_sass`, `sass_textedit`.
- **Note:** the SASS pane's pipe column posts it.

#### `sass_range`

Sums the SASS footer's range readout over rows `[lo, hi)` of a listing: the instruction count, the stall fields of the control words added up, scoreboard waits split into global loads and others, DEPBARs, and bank-conflict cycles from the pipeline model. Never touches a GPU.

- **Takes:** `name`, `function`, optional `patch_id`; `rows` as `[lo, hi]` (0-based, `hi` exclusive); `opcodes: true` adds a count per mnemonic and lets you leave `rows` out for the whole listing.
- **Returns:** the sums as fields and a short text reading.
- **Reach for it when:** you want a quick size and cost of a loop body or a region, or an opcode mix.
- **Used with:** `sass_pipe`, `sass_deps`, `sass_provenance`.
- **Note:** the summed stall is a floor from the encoding, not a measured time.

#### `sass_deps`

Shows one SASS row's dependencies, the same highlight the SASS pane draws on a click. It names the rows its register reads come from, the rows that read its writes, the scoreboard setters its waits retire (with the in-order queue rows they also cover), and the waits that retire its own barriers. Never touches a GPU.

- **Takes:** `name`, `function`, `idx` (the 0-based row, one less than the pane's #), optional `reg` to follow one register, optional `patch_id`.
- **Returns:** readers, writers, scoreboard setters and waiters for that row, with notes when the control-flow graph is incomplete.
- **Reach for it when:** you plan to move, delete or reorder an instruction and need to know what depends on it.
- **Used with:** `sass_range`, `sass_pipe`, `sass_textedit`.

#### `sass_sb_queues`

Answers, for each SASS form on an arch, which in-order scoreboard queue it belongs to, taken from the scheduler of record. A wait on one queue member also covers earlier members, so this explains why one wait can retire several loads. Never touches a GPU.

- **Takes:** `arch` and `ops`, a list of forms such as `MUFU.RCP`.
- **Returns:** per form a write-completion queue token and an operand-read queue token, or null where no order is proven.
- **Reach for it when:** you are reasoning by hand about scoreboard waits for forms outside a built kernel.
- **Used with:** `sass_deps`, `sass_textedit`.
- **Note:** the SASS pane's scoreboard focus posts it, and `sass_deps` already folds these queues into its answer for a listing. It refuses an arch the scheduler's bundle does not support.

#### `sass_diff`

Diffs the SASS of two builds, function by function, with registers and branch labels renumbered so a register reallocation or code motion does not hide real changes. It also compares each instruction's 128-bit word, so a change only in the control bits shows as `encoding_only`. Never touches a GPU.

- **Takes:** `a` and `b`, each a kernel name (its current build), a version id `v_...` or `patch:<name>:p<n>`; optional `function`.
- **Returns:** per function the changed hunks with a little context, and counts.
- **Reach for it when:** you want to see what a source change, a flag or a patch did to the code.
- **Used with:** `propose_version`, `compare`, `ref_compare`.
- **Note:** the reference-compare panel posts it.

#### `sass_provenance`

Explains where each SASS instruction comes from: its inlined source stack and, at each frame, its rank `k/N` among the rows that share that sub-expression or line. Never touches a GPU.

- **Takes:** `name`, optional `function`; `by` (`part` or `line`), `key` for one group, `rows` for a window or `false` for groups only, `format` `text` with `top`, and `opcodes` for each group's mnemonic mix.
- **Returns:** groups of rows by source part or line with their counts, and the per-row stacks.
- **Reach for it when:** you want to know which source line or expression produced a hot or surprising instruction.
- **Used with:** `artifact_slice`, `sass_range`, `ktime`.
- **Note:** it gives the same answer as the CLI's `lineinfo-split provenance --json`.

#### `library_source`

Returns the text of one library header that the kernel's current build read: a CUB, Thrust, libcudacxx, CUTLASS or toolkit header that a SASS row's inlining chain passes through. Never touches a GPU.

- **Takes:** `name` and `path`, the header as a frame names it (`cub/block/block_scan.cuh`).
- **Returns:** the header's text, the library root it is under, its size and its sha256.
- **Reach for it when:** a row's source stack runs into a library header and you want to read the line it names.
- **Used with:** `sass_provenance`, `artifact_slice`.
- **Note:** it reads only a header the build's own dependency scan read, and only while the file still has the hash the build recorded. The artifact's `library_files_index` lists the ones its rows cite, and `library_symbol` names others the build read.

#### `library_symbol`

Names the library headers that the build of the kernel's version on screen read and that declare one C or C++ name, so a client can open the declaration of a CUB, Thrust, libcudacxx, CUTLASS or toolkit name its own files do not declare. Never touches a GPU.

- **Takes:** `name` and `symbol`, one identifier such as `BlockReduce`; optionally `class`, the class a qualifier names (`BlockReduce` for `BR::TempStorage`), whose headers then come first.
- **Returns:** `headers`, at most 8 `{path, root, sha256}`, best first; `known`, false when the build recorded no list of the headers it read; and `hidden`, the sentence saying why a header that declares the name cannot be shown to this reader, or null.
- **Reach for it when:** you want the declaration of a library name; read the header with `library_source` and find the line in its text.
- **Used with:** `library_source`.
- **Note:** a header under the `host` root (libstdc++, the C library) is never named, and on a person's serve a toolkit header is never named, only flagged in `hidden`.

#### `sass_lint`

Checks edited SASS rows one by one with the sass-isa assembler and returns each row's canonical text or its refusal. It writes, schedules and runs nothing. Never touches a GPU.

- **Takes:** `name`, `lines` as up to 512 `{n, text}` rows, optional `base_sha256` from the dump.
- **Returns:** a verdict per row, or a status line when there is no cubin, schema or assembler.
- **Reach for it when:** you want a fast syntax check of a draft before a full apply.
- **Used with:** `sass_textedit`.
- **Note:** this is the SASS editor's and the atlas pane's live check as you type. A green lint is necessary, not sufficient, because the apply is the real gate.

#### `latency_recompute`

Re-derives the static latency model for one function of the active cubin, or of a chosen patch or capture, so the latency figures describe the code as patched rather than as first compiled. It runs one nvdisasm pass and no compile. Never touches a GPU.

- **Takes:** `name` and `function`. Select a `patch_id` or `capture_file` to inspect other bytes. Use `sections=[]` to skip optional timing, attribution and register tables.
- **Returns:** the cubin's instructions and flow with the requested sections. Use `sass_pipe` for model settings, row windows and comparisons.
- **Reach for it when:** you need the latency pane's numbers after an edit.
- **Used with:** `sass_textedit`, `inline_sass`, `sass_trace`.
- **Note:** the latency pane and the SASS editor post it.

#### `sass_textedit`

Edits a whole function's SASS as text. A dump gives you the editable rows and a stamp, and an apply takes the whole function back (a row you leave out is deleted, so never send only the rows you changed) and reconciles it through the SASS editor, the scheduler of record and the nvdisasm oracle, then saves the result as a new patch. Virtual registers are allowed. Never touches a GPU unless you pass `run`.

- **Takes:** `name`, `function`; `dump_only` to read (the active patch, read only; `base: true` for the edit base and its `base_sha256`), or `text` with the base dump's `base_sha256` to apply; `check_only` for the full verdict without writing; `ctrl`, `sched`, `vsass`, and `run` to run the patched bytes.
- **Returns:** the dump with its stamp, or the apply's verdicts and new patch id.
- **Reach for it when:** you want to change instructions in a built kernel without touching the CUDA source.
- **Used with:** `sass_lint`, `sass_deps`, `run`, `patch_history`.
- **Note:** read `help {topic: "sass"}` first. The SASS editor pane posts it. An apply whose `base_sha256` no longer matches the base is refused with `stage: "stale"` (HTTP 409), and the cure is a fresh `dump_only` read with `base: true`.

#### `inline_sass`

Patches the `__sass__` blocks written in the CUDA source into the compiled cubin, binding each block to the code the compiler left for it, and makes the result the active patch. The byte and oracle checks run in the background after the reply by default. Never touches a GPU unless you pass `run`.

- **Takes:** `name`, `expect` (the working state the patch is for, `{version, patch_version}` as `state` returns it in `working`; a dry run needs none), optional `function` (needed with `run`); `mode` (`nvidia_mimicry`, `conservative` or `exact`), `dry_run` to stop after binding, `verify`, `on_pressure`, `force`, `spans`, `run`.
- **Returns:** the patch id and each block's bind report, or the engine's refusal with its code and stage.
- **Reach for it when:** you edit SASS from inside the source with `__sass__` blocks.
- **Used with:** `propose_version`, `help` (topic `inline_sass`), `run`, `inline_sass_ref`.
- **Note:** the live inline-SASS editor and the stage bar post it.

#### `inline_sass_ref`

Builds the plain-CUDA twin of a kernel's `__sass__` blocks, taking each block's `else` clause, as `<name>__ref`, and records it as this source's reference for the current build, without pinning it. That way you can inspect or compare the hand SASS against what its author said it should compute (`ref: "stated"`). Never touches a GPU.

- **Takes:** `name`, and `inspect: true` to report eligibility without building.
- **Returns:** the reference's name and build result, or a refusal when a block has no `else` clause.
- **Reach for it when:** you want to prove an inline-SASS kernel matches its plain-CUDA meaning.
- **Used with:** `inline_sass`, `ref_compare`, `ref_set`.
- **Note:** no web pane posts it, and an imported binary is refused because it has no source.

#### `inline_sass_words`

Pins the control word each `__sass__` row shipped with in the active build onto the row as an explicit span, or strips every span so the scheduler decides again. It writes nothing: it returns the whole new source and its diff, which you land as one change. Never touches a GPU.

- **Takes:** `name`, `action` (`pin` or `strip`) and optional `line` or `source`. For a pin, `mode="stalls_only"` keeps stall and yield while leaving barrier allocation to the scheduler, and `mode="scoreboards_only"` writes `{S- W R B}` spans, which keep the scoreboards while leaving the stall and yield to the scheduler. `single_instance_only=true` skips a block unless the build shipped exactly one copy.
- **Returns:** the proposed source, diff, counts, block instances and reasons for skipped pins. To get the proposed source directly from an `inline_sass` apply, set `pin_words` to `true`, `"stalls_only"`, `"scoreboards_only"` or `"single_instance"`.
- **Reach for it when:** you want to read or hand-edit the control words the scheduler chose, or see what it chooses with none.
- **Used with:** `propose_version` (with the returned `source`), `inline_sass`, `run`.
- **Note:** a row whose shipped word no span can spell is listed, never pinned to another word. Pinning can still change a block's register allocation and thus its bytes (docs/INLINE_SASS.md §5). The Source pane's Ctrl+. menu posts each pin (*Pin stalls only* / *Pin scoreboards only* / *Pin control words*) and *Strip words* (for this block or all blocks).

#### `inline_sass_optimize`

Runs `kbox_reschedule`'s engine on the kernel's whole shipped SASS but lets it change only one `__sass__` block's rows, and writes the plan back as the block's source: its instruction lines in the new order and its renamed registers. It writes nothing: it returns the whole new source and its diff, which you land as one change. Never touches a GPU.

- **Takes:** `name`, `line` (a line of the block); optional `features` (the optimizer's switches, `{"reorder": false}` and the like; the key's doc names them, and `help {topic: "keys", tool: "inline_sass_optimize"}` gives each one's default and meaning), `force`, `max_threads`, `sched`, and `source`, which must be the active build's text.
- **Returns:** whether the plan applied, the new `source`, its `diff`, how many lines moved and how many registers it renamed, the switches as they ran, the model's makespan, and notes.
- **Reach for it when:** you want the optimizer's order and registers for a block you wrote by hand, as source you can read and edit.
- **Used with:** `propose_version` (with the returned `source`), `run` with `compare`, `inline_sass_words`.
- **Note:** a rename the source cannot spell, such as a binder's register, makes it plan again without renames and say so in the notes. A block that ships in several functions or copies is refused. Only sm_100a, sm_103a and sm_120a have the tables. The Source pane's Ctrl+. menu posts it.

#### `kbox_reschedule`

Renames registers in and reschedules a straight-line SASS region using KernelBox's measured per-arch latency tables, and records the result as a new patch you can run, compare or undo. If the model finds no gain over the compiler's stall sum it applies nothing. Never touches a GPU.

- **Takes:** `name`, optional `function`, `region` as `[lo, hi]`, `features` (the optimizer's switches, as `inline_sass_optimize` takes them), `rename` (the older spelling of `features.rename`), `max_threads` (caps the register count), `sched`, `force` to apply without a modelled gain.
- **Returns:** whether it applied, the modelled gain and the new patch id.
- **Reach for it when:** you want an automatic reschedule to try before editing by hand.
- **Used with:** `run`, `patch_history`, `sass_diff`.
- **Note:** only sm_100a, sm_103a and sm_120a have the tables. The project view and SASS edit panel post it.

#### `sass_atlas`

Returns chapters of the packaged SASS Instruction Atlas (`00_index` through `10_inline_sass_idioms`) covering all 263 mnemonics across 8 architectures, control-word rules, and the 49 hardware tricks, or builds a single-file per-arch cheat sheet. Never touches a GPU.

- **Takes:** optional `chapter` (slug or short alias such as `fp`, `mem`, `tensor`, `idioms`, `cheat_sheet`; default `overview`), `arch` (for `cheat_sheet`), and `format` (`markdown` default or `json`).
- **Returns:** the resolved chapter slug, chapter directory metadata, and the Markdown text.
- **Reach for it when:** you need instruction family semantics, scoreboard rules, or inline-SASS optimization idioms.
- **Used with:** `isa_skim`, `inline_sass`, `sass_textedit`.
- **Note:** also served at `GET /api/sass_atlas.md` and `help {topic: "sass_atlas"}`.

#### `isa_skim`

Queries the prebuilt `sass-isa/isa-skim@1` digest covering all 263 mnemonics across 8 architectures (`sm_75` through `sm_120a`) in under 15 ms using only the standard library. Never touches a GPU.

- **Takes:** optional `kind` (`index`, `family`, `op`, `diff`, `search`), `op`, `family`, `search`, `diff` (two-arch pair or string), `arch` (default `sm_120a`), `arch_b`, `all_arches`, and `format` (`json` default or `markdown`).
- **Returns:** pipes, cadences, RAW dependencies, modifier tokens, operand signatures, architecture availability, and sample disassembly.
- **Reach for it when:** you want fast schema-backed instruction lookup, cross-architecture deltas, or modifier verification without loading full schemas.
- **Used with:** `sass_atlas`, `sass_pipes`, `sass_lint`.
- **Note:** also served at `GET /api/isa_skim`.

#### `sass_diagnose`

Produces a single-call static bottleneck digest for a built kernel on the CPU: register occupancy and cliff headroom, pipe instruction mix, natural loops and 5 KB I-cache checks, top bank-conflict and stall rows, and architecture-specific findings (XU converts, `sm_120a` `ISETP` after float, `Y` in dense ALU, `HMMA` gaps, narrow loads). Never touches a GPU.

- **Takes:** `name`, `function`, optional `patch_id`, `rows` as `[lo, hi]`, `max_hotspots` (1..32, default 6), and `format` (`text` default or `json`).
- **Returns:** occupancy summary, `pipe_mix`, `bank_conflict_cy`, `loops`, `findings`, hotspots, and formatted `text`.
- **Reach for it when:** deciding how to optimize a kernel before writing `__sass__` blocks.
- **Used with:** `sass_check`, `sass_pipe`, `inline_sass`.

#### `sass_check`

Validates candidate SASS instruction lines against `isa_skim` and the ISA atlas before nvcc compilation (<50 ms warm). Never touches a GPU.

- **Takes:** `lines` (array of up to 128 strings) or `text` (newline-separated SASS), optional `arch` (default `sm_120a`), `context` (`inline` default or `listing`), and `format` (`text` default or `json`).
- **Returns:** per-line availability, `pipe`, cadence/RAW timing, exact `verdict`, and suggested canonical head when spelling differs.
- **Reach for it when:** checking a drafted `__sass__` block or `sass_textedit` sequence before submitting a build.
- **Used with:** `isa_skim`, `inline_sass`, `sass_textedit`.

#### `patches`

Lists the artifact's patch stack: which patch is active, the stack of patches from the original, the history tree with its undo and redo choices, and, under `sass_blocks`, the `__sass__` blocks of the active patch that a ktime capture can time one by one. Never touches a GPU.

- **Takes:** `name`.
- **Returns:** the active patch id, the stack entries, the history state.
- **Reach for it when:** you need the patch ids before running, comparing or undoing.
- **Used with:** `patch_history`, `run`, `sass_diff`.
- **Note:** this is a named adapter over `GET /api/patches`, which the SASS panes read.

#### `patch_history`

Moves the active patch without rewriting any cubin. `undo` activates the parent, `redo` a retained child, and `activate` any patch id, with 0 meaning the original cubin. Never touches a GPU.

- **Takes:** `name`, `op` (`undo`, `redo` or `activate`), `child` for an ambiguous redo, and `patch_id` for activate. With activate it also takes `via` (`undo` or `redo`, when the move steps your undo list) and `expect` (the working state you see). Undo takes nothing but `name` and `op`.
- **Returns:** the new patch stack and history, or a refusal such as nothing to undo.
- **Reach for it when:** a patch was slower or wrong and you want to go back, or you want to switch between candidates.
- **Used with:** `patches`, `undo_list`, `run`.
- **Note:** the page's undo and redo buttons post it.

#### `crossval`

Checks KernelScope's own source-level value trace against sass-isa's independent SASS-level value trace, bit for bit, at every point that maps exactly. It recompiles the kernel with probes and runs it. Runs on a GPU.

- **Takes:** `name`, `kernel` (or `function`), `gpu_type` or `arch`, `grid`, `block`, `include_wave` to store the SASS trace too.
- **Returns:** a verdict of ok, issues or unavailable, with the disagreements.
- **Reach for it when:** you doubt that the CUDA trace shows the values the SASS really computed.
- **Used with:** `crossval_rw`, `crossval_asm`, `trace`.
- **Note:** this checks the tool rather than your kernel. The register pane's confidence panel runs it on a click.

#### `crossval_asm`

Checks that sass-isa's assembler reproduces the compiler's own bytes, by re-assembling every instruction of the active cubin from its disassembled text and comparing everything but the control bits. Never touches a GPU.

- **Takes:** `name`.
- **Returns:** a verdict of ok, issues or unavailable, with any mismatching rows.
- **Reach for it when:** you suspect the assembler behind SASS edits on this kernel.
- **Used with:** `crossval_rw`, `crossval`, `sass_textedit`.
- **Note:** a self-check of the tooling, run from the register pane's confidence panel.

#### `crossval_rw`

Checks that KernelScope's per-instruction register read and write model agrees with sass-isa's independent `sass_rw` oracle over the active cubin. Never touches a GPU.

- **Takes:** `name`.
- **Returns:** a verdict of ok, issues or unavailable, with the disagreeing rows.
- **Reach for it when:** a dependency or liveness readout looks wrong and you want to know whether the model is at fault.
- **Used with:** `sass_deps`, `crossval_asm`.
- **Note:** a self-check of the tooling, run from the register pane's confidence panel.

#### `sass_capture`

Runs one immutable version's exact cubin and captures the register values the SASS writes, then stores them as a direct SASS trace that `compare` picks up for that version. It is the only listed tool that gives `compare` its per-instruction values, because `compare` reads only these direct traces (which `crossval` with `include_wave` also stores) and never what `sass_trace` records. Runs on a GPU.

- **Takes:** `version` (a version id or alias), `kernel`, `grid`, `block`, `max_slots`, `classes` (`gpr`, `ur`, `pred`, `none`), `gpu_type`.
- **Returns:** the stored trace's id and file, with its coverage and fidelity.
- **Reach for it when:** you want `compare` to show SASS-level values for two versions.
- **Used with:** `compare` and `ref_compare` after it, on both versions.
- **Note:** without a capture, `compare` simply leaves the SASS values out. No web pane posts it.

### History, versions and comparisons

Every build or SASS edit of a kernel makes a new state, a `v_` version id, and these tools read that history, move the working copy between states and compare two states. None of them runs a kernel, so the measurements they show come from runs made earlier with `run`, `ktime`, `profile`, `trace`, `sass_trace` or, for `compare`'s SASS values, `sass_capture`.

#### `exp_tree`

Returns the experiment forest that the History pane draws, where each node is one build or edit event with its benchmark, profile summary and correctness verdict joined in. With `select` it moves your branch point to a node, so the next experiment hangs off it, but it does not restore any files. Never touches a GPU.

- **Takes:** `name` for one kernel's forest (or nothing for every kernel), `compact: true` and `max_nodes` for an agent-sized reply, `limit` on events, `select` for a node id.
- **Returns:** the nodes with their parents, the `head` the next experiment branches from, and truncation counts.
- **Reach for it when:** you want the shape of the whole experiment tree, branches and merges included.
- **Used with:** `state`, `checkout`, `runs`.
- **Note:** the History pane reads it on every paint. Without `compact` the reply is the page's full one, which is large. `select` only moves the branch point, and `checkout` is what makes a state the working copy.

#### `state`

Lists one kernel's states newest first, the way an agent reads the History pane: each state's label, kind, parent, how many runs of each kind measured it, and which one is the working copy. Never touches a GPU.

- **Takes:** `name`, an optional `limit` on states shown, and `at` (a `v_` state) to list the runs measured at that one state.
- **Returns:** the states, the working copy and who last moved it, your bookmarks, your undo position, and with `at` that state's runs with how exactly each matches it.
- **Reach for it when:** you need state ids to diff, check out or compare, or want to know which states were ever timed or profiled.
- **Used with:** `diff`, `checkout`, `compare`, `runs`.

#### `undo_list`

Returns your own undo list for one kernel, which the page's undo and redo arrows step through. Each entry says whether going there is instant (re-activating a kept patch) or needs a rebuild. Never touches a GPU.

- **Takes:** `name`.
- **Returns:** the entries oldest first, the cursor, where undo and redo go, recent cut-off tips, the working state and your bookmarks.
- **Reach for it when:** you are retracing your own steps and want to know which ones are cheap to go back to.
- **Used with:** `checkout` with `via`, `patch_history`.
- **Note:** the list is per person, and the web page reads it on every load to draw the arrows and the bookmark stars. `state` carries the same cursor and entries without the instant-or-rebuild flag.

#### `checkout`

Makes an earlier state the working copy ("Work from here" in the UI). For a single-file kernel it rebuilds the base from its frozen source and flags and re-applies the state's SASS patch, which is a SASS-edited cubin, and it puts the state's launch plans back where they differ. Any failure rolls everything back. Never touches a GPU.

- **Takes:** `name`, `version_id` (the state), and `expect`, the working state you believe is current, which a person must send and an agent may omit.
- **Returns:** the new working version, whether the rebuilt bytes match the state exactly, and any plans put back.
- **Reach for it when:** you want to build on or re-measure an older state.
- **Used with:** `state`, then `run` or `propose_version`.
- **Note:** an agent's checkout lands on its own copy named `<name>--agent-<id>`, never on the person's kernel, and a project target refuses agents. A patch on the current base comes back faster through `patch_history`.

#### `checkout_repair`

Puts the previous working copy back after a checkout that failed and could not roll itself back. Until then the kernel refuses other work with `checkout_incomplete`. Never touches a GPU.

- **Takes:** `name` and `id`, the `checkout_id` that the `checkout_incomplete` refusal names.
- **Returns:** the working copy restored and what was undone.
- **Reach for it when:** a refusal tells you to, and only then.
- **Used with:** `checkout`, `reset`.
- **Note:** the status bar's repair button calls it. A person may repair any kernel, and an agent only its own copy.

#### `bookmark`

Stars a state of a kernel so you can come back to it, gives the star a name, renames it or removes it. A starred state's runs and traces are kept from retention the way a pinned run's are. Never touches a GPU.

- **Takes:** `name`, `state` (a `v_` id), an optional `label`, `remove: true` to unstar, `rename: true` to change only the label.
- **Returns:** whether the state is now starred, and your full bookmark list.
- **Reach for it when:** you found a good state and want to name it, keep its evidence, or reset to it later by name.
- **Used with:** `state`, `reset`.
- **Note:** bookmarks are per person, so a request with no known principal is refused. The star buttons on History rows and the look bar post it. Shared bookmarks such as a tutorial's `original` cannot be removed.

#### `reset`

Puts a kernel back to a named state in one call, through the same machinery as `checkout`. The state you leave is starred "before reset" and an undo step is pushed, so nothing is lost. Never touches a GPU.

- **Takes:** `name`, `to` (`"original"`, a bookmark's exact name, or a `v_` state), an optional `expect`, and `file` to reset one file of a project target.
- **Returns:** the checkout's reply, or `unchanged` when the kernel is already there, plus any shipped tutorial files put back.
- **Reach for it when:** you want a tutorial back at its original, or a state by its bookmark name.
- **Used with:** `bookmark`, `state`, `checkout`.
- **Note:** an agent's reset lands on its own copy. Rebuilding a tutorial that has no build of its shipped source, and resetting a project target, are refused for agents.

#### `diff`

Diffs two History entries through one lens: `sass`, `ncu` (the NVIDIA Nsight Compute profile), `ktime` (measured per-instruction timing), `time` (benchmark timing) or `trace`. It resolves each state to the run measured there and calls `sass_diff`, `profile_diff`, `ktime_diff`, `bench_ledger` or `trace_diff` for you. Never touches a GPU.

- **Takes:** `name`, `kind`, `a` (a `v_` state, `working` or a run id, default `working`), `b` (default a's parent state or previous comparable run), and `function` for a multi-kernel file.
- **Returns:** both sides as resolved, and the wrapped tool's reply under `result`.
- **Reach for it when:** you want "what changed between these two states" without first looking up run ids.
- **Used with:** `state`, the five wrapped tools.
- **Note:** a lens refuses with `no_run_at_state` when nothing of that kind was measured at a state, and `trace` takes trace ids on both sides.

#### `compare`

Compares two versions of a kernel row by row: it aligns their SASS (the GPU machine code) and joins the values from existing source-level captures (made by `trace`) and SASS-level captures of that exact version (made by `sass_capture`, or by `crossval` with `include_wave`), then stores the result as a comparison. A `sass_trace` run does not feed it, because `compare` reads only the direct SASS traces those two store. The UI's "vs ref" strip uses it for its values verdict. Never touches a GPU, because it only reuses traces captured earlier.

- **Takes:** `a` (the reference) and `b` (the candidate) as a kernel name, `current:<name>`, a `v_` id or a `patch:` alias, optional `trace_a`, `trace_b`, `sass_trace_a`, `sass_trace_b` (`auto`, `none` or an id), and `format` with `limit` and `changed_only` for a first page of rows.
- **Returns:** a `comparison_id`, a summary of how many value series diverged, and with `format` the aligned changed rows.
- **Reach for it when:** an edited kernel gives wrong answers and you need where values first part.
- **Used with:** `trace` and `sass_capture` before it, then `comparison_get` and `correlate`.

#### `comparison_get`

Reads a comparison that `compare` stored, a page at a time, after checking that its file still hashes to what the catalogue recorded. Never touches a GPU.

- **Takes:** `comparison` (the `cmp_` id or file), `offset`, `limit`, `changed_only`, `format` (`text` or `json`), and `series: true` to list the value series instead of rows.
- **Returns:** the comparison's head, a page of aligned SASS rows with their values (or of series), and `next_offset` when more remain.
- **Reach for it when:** you need rows past the first page of `compare`, or series numbers to anchor `correlate`.
- **Used with:** `compare`, `correlate`.
- **Note:** a comparison stored before hashes were kept refuses with `comparison_unverified`, and running `compare` again fixes it.

#### `correlate`

Ranks the value series of a stored comparison against one anchor series, to find which value on one side tracks a given value on the other, for example after registers were renamed. It matches cells by warp, iteration, occurrence and lane, and scores typed values by correlation and raw bits by exact match or Hamming distance. Never touches a GPU.

- **Takes:** `comparison`, `anchor` as `{side, series}`, `against` or an explicit `candidates` list, `top_k`, `min_common`, and `raw_interpretation` for how raw bits decode.
- **Returns:** the top candidates with their scores and how many cells they shared with the anchor.
- **Reach for it when:** two versions disagree and you need to know where a value went.
- **Used with:** `compare`, `comparison_get` with `series: true`.

### Output files and numerical accuracy

Every run saves the buffers it read back into a `.h5` file (the reply's `h5_path`), and these tools read those files, or any `.h5` or `.pt` tensor file under the allowed roots, on the server. None of them touches a GPU. A stored run's `h5_path` (`items/payload/<run_id>.h5.<hash>/<file_id>.h5`, where the file id is the run id except on side a of a `bench_pair`) is a reference to the run's payload item in the serve's data dir, not a file a shell can open: the file sits in a publication folder (`<that id>@<nonce>`) that only the serve's user can read, so pass `h5_path` to these tools as `path` (as `path_a` or `path_b` to `h5_diff` and `h5_accuracy`), and they find the live file from it. A tool's `item_gone` means the run's `.h5` was removed, because a run's `.h5` lasts until two newer runs of its kernel unless a saved plan names its run id. The `h5_` tools also work on a server started with `--no-allow-run`, and the H5 explorer pane is built on them, but `numscope_diff` is refused there because it reads paths on the server host.

#### `h5_list`

Lists the `.h5`, `.hdf5`, `.pt` and `.pth` files under the allowed roots (the data directory, the kernel work directories and any `KSCOPE_H5_ROOTS` directory), capped at 2,000 entries. Never touches a GPU.

- **Takes:** an optional `root`, one allowed directory such as a kernel's work directory, which scopes the listing to it.
- **Returns:** one entry per file with its path, root, size and modification time, and `truncated` when the cap cut the walk. A scoped listing puts the kernel's stored run files first and tags each with its run identity (`run_id`, `function`, `gpu_type`, `mode`, `patch_id`, when it was written).
- **Reach for it when:** you need the path of an older run's file, or want to see which runs a kernel has saved.
- **Used with:** `h5_meta`, `h5_slice`, `runs`.
- **Note:** the H5 explorer pane fills its file list with it. A fresh run's reply already names its own file as `h5_path`, so you rarely need this for the run you just made.

#### `h5_meta`

Describes one file: each dataset's name, role (input, output, reference, difference), dtype and shape, plus the file's attributes. Given a directory instead, it describes a KernelBox test suite, listing its cases and their input and expected-output counts. Never touches a GPU.

- **Takes:** `path`, a file or suite directory, and `fetch`, which defaults to true.
- **Returns:** the dataset list and attributes, the file size, and `full_fetch_failed` or `full_fetch_deferred` naming any buffer still stored only as its first few values.
- **Reach for it when:** you need the dataset names before a slice or diff, or you want every buffer of a run fetched home whole before analysing it locally.
- **Used with:** `run`, `h5_slice`, `h5_stats`, `h5_diff`.
- **Note:** a run file may hold only the head of each buffer until the background fetch completes, and this call waits for that fetch. `fetch: false` reads the file as it is. The output pane and H5 explorer use it.

#### `h5_slice`

Reads a bounded window of one dataset's values, in its true dtype. Never touches a GPU.

- **Takes:** `path` and `dataset` (a run's output is `out_<parameter name>`, and the bare parameter name also works), `offset`, `count` (default 256, at most 65,536), `stride`, an optional `shape` of `[rows, cols]` with `col_count` to view it as a grid, and `exact` for values as exact decimal strings.
- **Returns:** the values with the dataset's shape, dtype, total element count and the window's position, plus a grid description for a 2-D view. Values that are not numbers come back as hex bytes.
- **Reach for it when:** you want to look at actual output values, such as the rows around a wrong element.
- **Used with:** `h5_meta`, `h5_diff`, `h5_stats`.
- **Note:** the H5 explorer's slice tab and the output pane's value view use it.

#### `h5_stats`

Computes summary statistics of one dataset on the server, streaming it in chunks so a large buffer never loads whole. Never touches a GPU.

- **Takes:** `path`, `dataset` and `bins` (2 to 1,024, default 64).
- **Returns:** the minimum, maximum, mean and spread, counts of NaN, infinite and zero values, a linear histogram and a histogram by powers of ten. For integers the minimum and maximum are exact and the rest is marked approximate.
- **Reach for it when:** you want to know whether an output is sane (all zeros, NaNs, a wrong range) without pulling its values.
- **Used with:** `h5_slice`, `h5_diff`.
- **Note:** the H5 explorer's stats tab uses it.

#### `h5_diff`

Compares two datasets element by element, from one file or two, under an absolute and relative tolerance. Never touches a GPU.

- **Takes:** `path_a` and `dataset_a`, then `path_b` and `dataset_b` (with no `path_b`, `dataset_b` must name a different dataset in the same file), `atol` and `rtol` (both default 1e-5), `reference` (`a` or `b`, the side that scales the relative error, default `b`) and `worst_k`.
- **Returns:** whether all elements are close and whether they are bit-identical, the failing count, maximum and mean absolute error, maximum relative error, NaN and infinity mismatches, the worst elements with their indices, an error histogram, a ULP (units in the last place) summary where the dtype allows, and a plain-words reading.
- **Reach for it when:** you need to know how and where two runs' outputs differ, for example a patch against the original or a kernel against a second kernel used as its reference.
- **Used with:** `run`, `runs`, `h5_slice`, `h5_accuracy`.
- **Note:** when a side stores only a prefix of its buffer, `partial` says only that prefix was compared. The H5 explorer's diff tab uses it.

#### `h5_accuracy`

Builds an error picture of a candidate dataset against a reference, meaning a sampled scatter of the signed error that always keeps the worst points, and a heatmap of the largest error in each block of a 2-D view. Never touches a GPU.

- **Takes:** `path_a` and `dataset_a` (the reference), `path_b` and `dataset_b` (the candidate), an optional x-axis input `path_x` and `dataset_x`, `shape` for the 2-D view, and `max_points`, `heat_rows` and `heat_cols` to size the picture.
- **Returns:** the scatter points, the heatmap grid with a mask of NaN or infinity mismatches, the mismatch count, and `partial` when only a stored prefix was measured.
- **Reach for it when:** you want to see where in a matrix the errors cluster, such as one tile, one edge or one row band.
- **Used with:** `h5_diff`, `h5_slice`.
- **Note:** it refuses two datasets of different shapes. The H5 explorer's diff tab draws it beside `h5_diff`.

#### `h5_case_compare`

Compares tensors you post against the expected outputs of one case in a KernelBox test suite directory, one diff report per output. Never touches a GPU.

- **Takes:** `suite_dir`, `case` (a case file name in that directory), `actuals` (a list of tensors, each with base64 data, dtype and shape, in output order), `atol`, `rtol` and `worst_k`.
- **Returns:** the case name, the expected-output count, whether every output is close, and for each output the same numbers `h5_diff` gives.
- **Reach for it when:** you computed outputs yourself, outside a run, and want them judged against a suite's stored expectations.
- **Used with:** `h5_meta` on the suite directory first, to see its cases.
- **Note:** no page uses it. It refuses when the number of posted tensors differs from the case's expected outputs.

#### `numscope_diff`

Runs numscope, the studio's numerical-accuracy analyser, over a run's outputs and a reference, giving its ULP (units in the last place) error and its statistics on numerical pathologies. Never touches a GPU.

- **Takes:** either `diff_h5`, one file that already pairs expected and actual (a run's `.h5` or a KernelBox `dump_diff` file), or `candidate` and `reference`, two `.h5`, `.npz` or `.npy` bundles.
- **Returns:** numscope's report summary, and `html_file`, the path of a saved HTML report, when the input belongs to a kernel or run.
- **Reach for it when:** a run already finished and you want deeper accuracy evidence than a tolerance verdict without running it again.
- **Used with:** `run`, `h5_diff`.
- **Note:** `run` with `compare: true, numscope: true` gives the same evidence at run time. The output pane's numscope button posts this tool. A server packaged without numscope answers `numscope_not_in_package`.

#### `put_artifact`

Stages one dataset of an `.h5` file on the KernelBox server once, as an artifact a later run fills a buffer from on the GPU worker, so a check of many steps stops sending a weight's bytes with every run. Unlike the other tools here it calls KernelBox, so a server started with `--no-allow-run` refuses it.

- **Takes:** `h5`, the file (a run's `h5_path` works), `dataset`, and an optional `elem`, the buffer's element type, which defaults to the dataset's own.
- **Returns:** `artifact`, the handle (64 hex digits, the sha256 of the artifact's manifest), with its `bytes`, `values`, `shards` and `elem`, and `input`, the run input that binds it.
- **Reach for it when:** the same real weight feeds many runs, such as each step of a multi-step check.
- **Used with:** `run`, whose `input.per_buffer {<buffer>: {artifact: <handle>}}` binds it.
- **Note:** the bytes go up in 256 MiB shards, and a shard KernelBox already holds is not sent again. A run's selection of a larger buffer is refused, as a run's h5 binding refuses it. The worker checks each shard's sha256 before it fills the buffer, so every run that binds an artifact reads and hashes all of its bytes again; it zero-pads a longer buffer, and refuses a shorter one or another element type. The client that owns an artifact is the KernelBox client the call goes as, not the person: a serve sends a person as a client of their own only when it runs per person (`KSCOPE_KBOX_TOKEN_NAME`), and then only the first 16 people on each lane worker, while everyone else goes as the serve and shares its one staging directory and its 1 GiB. A put and a run that land on different workers can go as different clients, and then the run answers that the artifact is not staged. KernelBox keeps an artifact for the client that put it alone and evicts it whole, never part of it: past that client's 1 GiB of artifacts (its least recently used go first), 72 h after its last use (each run that binds it is a use), or under the store's 2 GiB limit, which counts every client's staged blobs and shared copies together and takes the store's least recently used first, so another client's staging can evict yours. No eviction takes an artifact while a run that names it is queued or running. When the blobs such runs hold fill the store, the put's own uploads are evicted at once, and it answers `artifact_evicted` rather than a handle. Put it again when a run says it is not staged. A run that needs the bytes on this host (a trace, a profile, an input transform, a packed buffer) refuses an artifact. A personal workspace, a storeless KernelBox and a person-tier token refuse it, and a public serve does not offer it. It is not on the default menu, which has no room for it: a client lists it after it connects to `/mcp?profile=all`, and on any connection it can still call it by name, or post it as `POST /api/put_artifact`.

### CompileIQ (ptxas tuning on the GPU)

NVIDIA CompileIQ is an evolutionary tuner over ptxas "Advanced Controls" (ptxas is the compiler step that turns PTX into SASS, the GPU machine code). A campaign compiles many control sets for the same PTX, times each candidate on a real GPU on a KernelBox server, checks that every output buffer stays byte-identical, and validates the best one on fresh rounds before it can be applied. Every tool here takes `boundary` to pick the KernelBox server and works only on a server where an operator installed CompileIQ. A public serve refuses them, a cpu-only KernelScope server leaves the whole family out of its tool list, and in a personal workspace `compileiq_servers` answers `available: false` while the rest refuse. The web UI drives the same tools from the CompileIQ card on the Output pane's compiler tab.

#### `compileiq_servers`

Probes every KernelBox server this serve knows, in parallel, and says which ones offer CompileIQ. Never touches a GPU.

- **Takes:** `fresh` to skip the five-minute cache.
- **Returns:** one row per server (`name`, `label`, `offered`, `available`, `version`, or a `reason` or `error`), a `suggested` server (the request's own if it is ready, else the first ready one), and a setup `hint` when none is ready.
- **Reach for it when:** you are about to tune and do not know which server can do it.
- **Used with:** `compileiq_start` (pass the suggested name as `boundary`).
- **Note:** the CompileIQ card calls it to fill its server picker.

#### `compileiq_prepare`

Freezes a campaign request without starting it. It takes the selected version's retained PTX, the ptxas flags that reproduce its build, and the kernel's saved launch plan (the TOML launch description), and checks that the version is the kernel's current build. Never touches a GPU.

- **Takes:** `name` (the artifact, meaning the per-kernel JSON of SASS mapped to source), `function`, optional `version_id` and `gpu_type`, and the optional `budget`, `search_space` and `bandwidth` objects.
- **Returns:** the frozen `request` (PTX, arch, ptxas flags, launch case, provenance), the `gpu_type`, the resolved launch and `version_id`.
- **Reach for it when:** you want to inspect the request, or run it yourself with `kbox compileiq start --request`.
- **Used with:** `compileiq_start`.
- **Note:** `compileiq_start` runs the same preparation itself. It refuses a build with `__sass__` blocks, a device-debug build, and a build that forwards ptxas options a campaign cannot reproduce. A seed the serve staged on KernelBox for the launch case is named by a shared copy (`share_blob`), as a `run` with `dry_run: "submit"` names it, because the request runs under your own KernelBox key, which cannot read the serve's staged blobs.

#### `compileiq_start`

Prepares the request exactly as `compileiq_prepare` does, starts the campaign on the KernelBox server, and records it as yours, so only you can read, cancel or apply it later. Runs on a GPU, because every trial is timed there.

- **Takes:** the same keys as `compileiq_prepare`: `name`, `function`, `gpu_type`, and `budget` (`trials`, `seconds`, `holdout_rounds`, `min_speedup`).
- **Returns:** the `campaign_id` (`ciq_` plus 24 hex digits), its `status` (it may be queued behind your other campaign), `gpu_type`, `name` and `version_id`.
- **Reach for it when:** the kernel is built and its plan runs, and you want to try ptxas control tuning before or instead of hand-editing SASS.
- **Used with:** `compileiq_servers` before, then `compileiq_status`.
- **Note:** a request with no verified user is refused (`no_principal`), and a campaign can use up to two hours and 512 candidates.

#### `compileiq_status`

Reads a campaign's progress and the next batch of trials. Never touches a GPU itself.

- **Takes:** `campaign_id`, and `after`, the number of trials already read.
- **Returns:** the campaign record: `status`, the `best` trial so far, up to 64 `trials` after the cursor, `trial_count`, `next_cursor` and `terminal`.
- **Reach for it when:** a campaign is running and you are following it, about once a second or less.
- **Used with:** `compileiq_start` before, `compileiq_result` once `terminal` is true.
- **Note:** the CompileIQ card polls it every 1.5 seconds.

#### `compileiq_result`

Reads a finished campaign's full evidence, including the winner's bytes when a candidate passed validation. Never touches a GPU.

- **Takes:** `campaign_id`, and `include_request` to also get the frozen request back.
- **Returns:** the record plus `validation` and, when one was validated, a `winner` with its ACF (the controls file) and cubin in base64, their SHA-256s, and a `verdict` on the cubin's bytes.
- **Reach for it when:** `compileiq_status` says the campaign is terminal and you want to know whether it found a real gain.
- **Used with:** `compileiq_apply` or `compileiq_validate` next.
- **Note:** "no validated improvement" is a normal outcome, especially for an `-O3` build.

#### `compileiq_cancel`

Stops a campaign, or takes a queued one out of the queue. The server drains its compiler, search and in-flight GPU work. Never starts GPU work.

- **Takes:** `campaign_id`.
- **Returns:** `campaign_id`, its `status` and whether it was `cancelled`.
- **Reach for it when:** a campaign is no longer wanted, for example because you rebuilt the kernel, and it would otherwise keep the GPU busy.
- **Used with:** `compileiq_status`, `compileiq_list`.

#### `compileiq_list`

Lists your recent campaigns on the request's server, newest first. Never touches a GPU.

- **Takes:** `limit`, from 1 to 100.
- **Returns:** `campaigns`, each with `campaign_id`, `label`, `status`, `created_at`, `gpu_type`, `outcome` and `provenance`.
- **Reach for it when:** you lost a campaign id, or want to see what is still running before starting another.
- **Used with:** `compileiq_status`, `compileiq_result`.
- **Note:** it shows only campaigns this serve started for you on this server. Campaigns started from the `kbox compileiq` command line are not listed here.

#### `compileiq_validate`

Starts a fresh A/B validation of a campaign's best candidate on the same server, without rerunning the search. Runs on a GPU.

- **Takes:** `campaign_id`, and `budget` (`seconds`, `holdout_rounds`, `min_speedup`).
- **Returns:** a new `campaign_id` for the validation attempt, which you follow like any campaign.
- **Reach for it when:** a campaign timed out or was interrupted before validating, or you want a stricter or longer check of its best.
- **Used with:** `compileiq_result` before, then `compileiq_status`, `compileiq_result` and `compileiq_apply` on the new id.

#### `compileiq_apply`

Imports a campaign's validated winner, a cubin ptxas compiled with the winning controls, as a new patch in the kernel's patch stack and a new version, then activates it. It checks the winner's SHA-256s and refuses when the kernel was rebuilt since the campaign measured it. Never touches a GPU.

- **Takes:** `name`, `function` and `campaign_id`.
- **Returns:** `patch_id`, `version_id`, `version_alias`, and the updated patch `stack` and `history`.
- **Reach for it when:** `compileiq_result` shows a validated winner you want to keep.
- **Used with:** `compileiq_result` before, then `run` with the patch to confirm the gain.
- **Note:** codes everyone meets are `no_winner` (nothing validated), `rebuilt` (start a new campaign) and `other_kernel`.

### Retired tools

These names are not tools, because each one repeats a listed tool: all but `guest_build` were tools once. No profile
lists them, and a `tools/call` of one is refused as an unknown tool whose error names the tool to call instead
(`studio/kernelscope/src/lineinfo_split/serve/mcp_binding.py:RETIRED`). The ops that the web page posts stay reachable
over HTTP at `POST /api/<op>`.

| Retired name | Call instead | Why |
|---|---|---|
| `recompile` | `propose_version` | it was the raw name of the op behind `propose_version`, which builds the same way and documents more keys |
| `sassrun` | `run` | it was the raw name of the op behind `run`, with the same keys and reply |
| `ktime_check` | `ktime` with `check: true` | it gave the same answer as `ktime {check: true}`, so its op is gone from the server too |
| `artifact_delete` | `kernel_delete` | it was the older name of the same delete for a scratch kernel; the web page's catalog and the owner console still post it |
| `projects` | `list_kernels` | its rows were the raw list of saved project documents, which the web page reads; `project_load` reads one document |
| `list_projects` | `list_kernels` (with `docs: true` for the doc texts and notes), or `project_load {id}` for one project's whole document | it returned the catalog that `list_kernels` flattens |
| `plan_header_clone` | nothing over MCP | it is the Launch pane's clone button, and it writes code, so it was refused for agents with a token anyway |
| `compileiq_capabilities` | `compileiq_servers` | its reply was the row that `compileiq_servers` gives for the request's server, and `compileiq_servers` names that server as `default_boundary` |
| `guest_build` | `propose_version` | it was never a tool: it is the web page's compile-only preview, which builds one file for a visitor and keeps nothing (`studio/kernelscope/docs/VISITOR_PREVIEW.md`, "Compile only") |

## Part 2: KernelBox

The KernelBox server is the GPU-side server of the studio. It compiles CUDA, runs and times cubins (compiled GPU binaries) under a launch plan, profiles them with Nsight Compute, and edits their SASS (the GPU machine code), on Modal or on a local GPU. KernelScope reaches the GPU through it, so KernelScope's `run` calls `run_cubin_batch` or `submit_cubin_batch`, its `profile` calls `profile_cubin`, and its `gpu_queue_cancel` calls this server's `gpu_queue_cancel`. KernelScope's `sass_textedit` and `kbox_reschedule` do not call KernelBox at all, because they run the same SASS editor library (`kerneltools.sassedit`) inside the KernelScope serve. An agent that works through KernelScope therefore rarely needs these tools directly. The tools appear below grouped by what they do.

### Build and disassemble

#### `precompile_kernels`

Compiles up to 512 CUDA sources with NVRTC on Modal CPU workers and stores the cubins in the shared cubin cache, so a later run of the same source skips the compile. It can also return the cubins, PTX or SASS. Never touches a GPU.

- **Takes:** `sources` (strings or objects with `source` and `defines`), `gpu_type`, `math`, and the `return_cubins`, `return_ptx` and `return_sass` switches.
- **Returns:** the workers' summary per source, the math mode, timings and a stored-summary artifact reference.
- **Reach for it when:** you are about to sweep many known sources and want the compiles done up front.
- **Used with:** `run_cubin_batch`, `submit_cubin_batch` after it.
- **Note:** it is admin-only, and a local-GPU server refuses it because it has no CPU compile tier.

#### `disassemble_kernel`

Compiles one CUDA source with NVRTC and returns its PTX and its SASS, with counts of markers such as tensor-core instructions, barriers and local-memory spills. Given a second source, it reports how the marker counts changed between them. Never touches a GPU.

- **Takes:** `kernel_source`, optional `baseline_source`, `defines`, `func_name`, and `target_arch` or `gpu_type`.
- **Returns:** the PTX and SASS text, the marker hints and counts, and `markers_delta` when a baseline was given.
- **Reach for it when:** you want to confirm what the compiler emitted, such as "this refactor dropped one BAR.SYNC", before spending a GPU run.
- **Used with:** `run_cubin` after it, and `sass_analyze` for control bits once you have the cubin itself, for example from `run_cubin`'s `return_compiled: {cubin: true}`, because this tool returns text but no cubin.
- **Note:** it is admin-only on the Modal backend but open on a local-GPU server. KernelScope's `propose_version` builds an artifact (the per-kernel JSON of SASS mapped to source) that covers the same need.

### Help and status

#### `kbox_orient`

Answers in one call everything an agent needs to plan a session: every tool and whether your tier may use it, the GPUs you may select, the limits (batch caps, byte caps, timeouts), the vocabularies (seed patterns, priority classes) and recipes of which tools to call in which order. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** your tier, the tool table, GPUs, limits, `before_you_run` (which GPU an omitted `gpu_type` means, whether you can profile, and what a cold GPU costs in time and money), vocabularies and recipes.
- **Reach for it when:** you start a session, before the first GPU call.
- **Used with:** `kbox_help`, `gpu_catalog`, `run_cubin` after it.

#### `kbox_help`

Returns the long-form documentation of a tool or a concept topic, so tool descriptions can stay short. It takes one topic or several in one call, and with none it lists them all. Never touches a GPU.

- **Takes:** `topic` (a name, a comma-separated string or a list).
- **Returns:** the doc or docs, with the topics that did not fit named in `more`.
- **Reach for it when:** you start (`overview,run_cubin,plan,errors,traps`), before you edit SASS (`sass`), or when a reply names a topic.
- **Used with:** `kbox_orient`.

#### `server_status`

Reports this server's state for your token: uptime, the code version it started from and whether its source changed since, its limits, your tier and the capabilities you can branch on. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** `code_version`, `stale_code`, `config` (rate limit, timeouts, placement wait), `your_tier`, `your_posture` and `capabilities`.
- **Reach for it when:** you need to know whether an optional tool works here, or whether a fix has reached this server.
- **Used with:** any tool whose description says to branch on a capability.

### GPUs and queue

#### `gpu_catalog`

Lists the GPUs this server knows: their labels, SM architectures, which ones you may select as `gpu_type`, and which GPU a run lands on when it names none. On Modal it also gives the price per hour. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** `omitted_gpu_type_runs_on` and the catalog entries.
- **Reach for it when:** you need a valid `gpu_type` or want to know which board an unnamed run would use.
- **Used with:** `run_cubin`, `profile_cubin` after it.
- **Note:** `kbox_orient` carries the same GPU list, so this is the cheap re-check.

#### `gpu_warm`

Reads or changes how long a Modal GPU container stays up after a run, and can boot one ahead of a run you are still building. It works only for the trusted posture on the Modal backend, and anywhere else it answers `supported: false`. A longer window keeps the GPU billed while it idles. Only `boot` starts a GPU container, and it runs nothing there.

- **Takes:** `action` (`status`, `set`, `reset` or `boot`), `keep_warm_s` for `set`, `gpu_type` and `posture`.
- **Returns:** whether a container is alive, the window in force, and the price of one run's idle tail.
- **Reach for it when:** a cold GPU (minutes on a B200) would stall a run you are about to send, or you want to stop paying for idle time.
- **Used with:** `run_cubin`, `submit_cubin_batch`.
- **Note:** KernelScope boots the GPU this way before a ktime run (ktime is measured per-instruction timing).

#### `gpu_queue`

Shows who holds and who waits for this server's GPU right now, across every client: interactive UI runs, agent campaigns and profiling tools. Each row says whether it is a human or an agent, its state and times, and whether you may cancel it. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** one row per piece of work, totals, how many rows were hidden from you, and the priority scheduler's snapshot.
- **Reach for it when:** a run is slow, to tell a busy shared GPU from a slow kernel, or to find the row id of a run to cancel.
- **Used with:** `gpu_queue_cancel`.

#### `gpu_lease_prefetch`

Asks a co-tenant trainer sharing the GPU to step off it now, ahead of a run you are about to send, so the run starts on a quiet GPU. The hold lasts up to 10 s unless a run takes over. Affects the GPU but runs nothing on it.

- **Takes:** `seconds`.
- **Returns:** whether a lease is enabled here and the hold granted.
- **Reach for it when:** you are compiling on a server that shares its GPU with a trainer.
- **Used with:** `run_cubin` right after it.
- **Note:** a no-op (`enabled=false`) on any server without a co-tenant lease, which is most of them.

#### `gpu_queue_cancel`

Cancels one of your own GPU requests, waiting or running, by its `gpu_queue` row id. A waiting request leaves the queue, and a running one has its GPU work stopped where the backend allows. Stops GPU work.

- **Takes:** `id`, `require_subclient`.
- **Returns:** `cancelled`, the state it was in and `freed`, or a refusal code such as `unknown_id` or `not_stoppable`.
- **Reach for it when:** the per-agent GPU cap refuses a new run while old runs of yours hold every slot.
- **Used with:** `gpu_queue` before it.
- **Note:** only rows shown with `cancellable: true` can be cancelled. KernelScope's `gpu_queue_cancel` wraps it.

### Runs and batches

#### `run_cubin`

Runs one cubin, or CUDA source it compiles first, on a GPU under a declarative launch plan, and returns the outputs. It can seed inputs, check expected values, benchmark, repeat, and run numscope or compute-sanitizer. Runs on a GPU.

- **Takes:** `plan`, `outputs`, `cubins` or `kernel_source`, `func_names`, `inputs`, `benchmark`, `sanitizer`, `gpu_type` and `wait_s`.
- **Returns:** one `run_cubin_result@1` with outputs inline up to 64 KiB (else a head, sha256 and size), timings, the check verdict and the queue wait, but a long run answers `pending` with a `submission_id`.
- **Reach for it when:** you want to check or time one build.
- **Used with:** `run_cubin_batch` for several, `batch_result` to collect a pending run, `fetch_blob` for big outputs.
- **Note:** KernelScope's `run` does the same job through `run_cubin_batch` or `submit_cubin_batch`, with the plan taken from the kernel's saved TOML launch description.

#### `run_cubin_batch`

Runs up to 64 independent `run_cubin` items in one call, so an A/B pair or a suite pays the dispatch cost once. On the trusted lane the items run one after another in one worker session (on a local GPU, `session: true` asks for that), but on Modal's untrusted lane each item starts its own single-use container, and `server_status().your_posture` says which lane you are on. Runs on a GPU.

- **Takes:** `items` (each takes the `run_cubin` keys), a default `numscope`, `gpu_type`, `keep_warm_s`, `priority`, `compact` and `wait_s`.
- **Returns:** one result per item, the count, `submission_id`, timings and the queue wait, but a long run answers `pending`.
- **Reach for it when:** you compare two builds or run several shapes, which is most of the optimization loop.
- **Used with:** `batch_result` for a pending reply, `submit_cubin_batch` for long or cold-GPU runs.

#### `submit_cubin_batch`

The asynchronous form of `run_cubin_batch`. It takes the same arguments but returns a `submission_id` at once and runs the batch as a background job, so a cold GPU's wait for a machine is not charged to the run. Runs on a GPU.

- **Takes:** the `run_cubin_batch` keys: `items`, `gpu_type`, `posture`, `keep_warm_s`, `priority`, `compact`.
- **Returns:** `submission_id` and `status: queued`.
- **Reach for it when:** a batch may take minutes, or the GPU type has no machine up.
- **Used with:** `batch_status`, then `batch_result`, and `batch_cancel` to stop it.
- **Note:** a result is kept for 600 s after the job ends by default, and nothing survives a server restart.

#### `batch_status`

Says where a background job is: queued, waiting for a Modal machine, running, finished, failed, timed out or cancelled, with its state history and how many items passed once finished. It can wait up to 30 s for the job to end. Never touches a GPU.

- **Takes:** `submission_id`, `wait_s`, `until`.
- **Returns:** the status, elapsed times, history, a GPU-wait message, and on a finished job the counts of passed and failed items.
- **Reach for it when:** a submitted batch or a pending run has not come back yet.
- **Used with:** `submit_cubin_batch` before it, `batch_result` after it.
- **Note:** "finished" means the run ended, not that its items passed.

#### `batch_result`

Collects a finished background job, or a blocking run, run-batch, harness or profile call that answered `pending`. It returns what the original call would have returned, or selected fields of one item in pages. The reply is compact (one line per item) only when you send `compact: true` here or the submitting call asked for it, because a submission defaults to `compact: false`. Never touches a GPU.

- **Takes:** `submission_id`, `compact`, `wait_s`, and `item`, `fields`, `max_bytes`, `offset` to page a big result.
- **Returns:** the `run_cubin_batch` envelope (or the original call's reply) plus the job's timeline, while a still-running job returns its status with `pending=true`.
- **Reach for it when:** `batch_status` says finished, or any GPU call gave you a `submission_id`.
- **Used with:** `batch_status`, `submit_cubin_batch`, `fetch_blob`.

#### `batch_cancel`

Cancels an unfinished background job by its `submission_id`, stopping the driver and the in-flight Modal call or local worker so no GPU keeps running for nobody. A finished job is left alone. Stops GPU work.

- **Takes:** `submission_id`.
- **Returns:** `cancelled`, the status, and `freed`, which says whether the GPU work had really ended.
- **Reach for it when:** you sent the wrong batch, or a job waits too long for a GPU type Modal has none of.
- **Used with:** `batch_status` before it.
- **Note:** `gpu_queue_cancel` does the same by queue row id.

#### `run_harness`

Runs your own Python test file in a fresh single-use Modal GPU container. The file checks your kernel against a PyTorch reference and times it, in the same shape as `kbox iterate`. Runs on a GPU.

- **Takes:** `test_source` (with `init()` and `run()` or `kernel_mode()`), optional `files`, `benchmark`, `want_plan` and `gpu_type`.
- **Returns:** `passed` (true, false, or null when some output was not compared), the console output, benchmark timings and, with `want_plan`, a plan bundle that `run_cubin` can replay.
- **Reach for it when:** your correctness check is PyTorch code rather than a launch plan.
- **Used with:** `kbox_help('harness')` first, `batch_result` for a pending reply.
- **Note:** it runs only on the Modal backend, and an operator can turn it off or make it admin-only, so check `capabilities.run_harness` before you rely on it.

### Profiles

#### `profile_cubin`

Profiles one cubin with Nsight Compute on a chosen GPU, returning a compact speed-of-light metric set by default or the raw metric names you ask for. Runs on a GPU.

- **Takes:** `cubins`, `func_names`, `buffers`, `args`, `grid`, `block`, `metrics`, `clock_control`, `cache_control`, `return_report` and `gpu_type`.
- **Returns:** the raw metrics (null where Nsight gave none), a friendly summary, a header naming the clock and cache settings, and optionally the raw report as an artifact.
- **Reach for it when:** you need hardware counters, such as memory throughput or occupancy, to find a bottleneck.
- **Used with:** `artifact_read` for a stored report, `batch_result` for a pending reply.
- **Note:** not every deployment offers it (`capabilities.profile_cubin`). KernelScope's `profile` wraps it.

#### `profile_cubin_batch`

Profiles up to 8 `profile_cubin`-shaped items in one GPU dispatch, one after another. A bad item rejects the whole batch, but one item's Nsight failure only fails that item. Runs on a GPU.

- **Takes:** `items` (each with the `profile_cubin` keys), `gpu_type`, `store_artifact`, `priority`, `wait_s`.
- **Returns:** one `profile_cubin`-shaped result per item, in order.
- **Reach for it when:** you profile a before-and-after pair or several shapes at once.
- **Used with:** `profile_cubin`, `batch_result`, `artifact_read`.

### SASS tools

#### `sass_lookup`

Gives one SASS opcode's pipe, its throughput stall and its latency-safe stall on an architecture, with NVIDIA's contract first and the silicon-measured value beside it. It needs no cubin. Never touches a GPU.

- **Takes:** `opcode`, `arch`.
- **Returns:** the `timing` record per dependency (contract `spacing`, `observed` and `floor`), `safe_stall` and where that number came from.
- **Reach for it when:** you are about to set a stall count by hand and need the safe value.
- **Used with:** `sass_analyze`, `sass_textedit`.
- **Note:** `safe_stall` is null when no stall is safe, for example after a variable-latency producer that needs a scoreboard wait.

#### `sass_analyze`

Disassembles a cubin with each instruction's control bits (stall, yield, scoreboards), latency-safe stalls, and the unsafe-dependency hazards that the edit gate's scheduler check finds, each with a suggested fix line. It is read-only. Never touches a GPU.

- **Takes:** `cubin_b64`, `kernel`, `arch`, `max_rows`.
- **Returns:** the rows with control spans, hazards (or `hazards_error`), table hints and predicate advisories.
- **Reach for it when:** you want to read a cubin's schedule or check a hand edit for hazards.
- **Used with:** `sass_textedit`, `sass_resize`, `sass_reschedule`.
- **Note:** it needs nvdisasm on the server (`capabilities.sass_analyze`). KernelScope's `sass_lint` (whether each row assembles) and `sass_deps` (which rows depend on which) read a built artifact in part, but neither runs the scheduler's hazard check, which on KernelScope comes from `sass_textedit` with `check_only`.

#### `sass_reschedule`

Renames registers and reorders every straight-line run of a cubin's kernel in one plan (or only the `region` given), with silicon-measured latency tables, and returns the patched cubin. Renames stay within a register budget that by default keeps the kernel's warps per SM; `regcount` raises it. It answers `applied=false` when the compiler's schedule is already optimal. Never touches a GPU.

- **Takes:** `cubin_b64`, `arch`, `kernel`, `region`, `rename`, `regcount`, `max_threads`, `sched`, `force`.
- **Returns:** the patched cubin in base64 and whether anything changed.
- **Reach for it when:** you want the scheduler to try a better order for a hot loop body.
- **Used with:** `run_cubin_batch` for the A/B it must always get.
- **Note:** KernelScope's `kbox_reschedule` runs the same rename-and-reschedule engine inside the KernelScope serve on a built kernel's cubin, and records the result as a patch, without calling this tool. Renaming needs `capabilities.sass_reschedule_rename`.

#### `sass_resize`

Inserts SASS lines before one instruction index, or deletes one instruction, and reassembles the kernel with branches retargeted and the new rows' control bits set by the scheduler of record. It returns the patched cubin and the verdict store's word on it. Never touches a GPU.

- **Takes:** `cubin_b64`, `kernel`, `insert_at` with `sass` or `delete_at`, and `span` to pin control bits.
- **Returns:** the patched cubin in base64 and a `verdict`, `verified` only when the oracle gate and the redump passed.
- **Reach for it when:** a script makes one small insert or delete by index.
- **Used with:** `sass_analyze` before it, `run_cubin_batch` after it.
- **Note:** `sass_textedit` does inserts and deletes too, and is the usual choice.

#### `sass_textedit`

Edits a whole function's SASS as text. A `dump_only` call gives the editable text, and you send it back edited with its `# base_sha256:` line. Virtual registers get physical ones, new rows get control bits from the scheduler of record, branches are retargeted, and the result must pass the nvdisasm oracle gate or the call refuses. Never touches a GPU.

- **Takes:** `cubin_b64`, `kernel`, `dump_only`, `text`, `vsass`, `ctrl`, `ctrl_mode`, `check_only`, `allow_hazard`, `sched`.
- **Returns:** the patched cubin in base64 and a `verdict`, or `ok: false` with the stage that refused and the error.
- **Reach for it when:** you edit SASS by hand, which is the main SASS-editing path.
- **Used with:** `kbox_help('sass')` first, `sass_analyze`, `run_cubin_batch` for the A/B.
- **Note:** KernelScope's `sass_textedit` does the same edit with the same library inside the KernelScope serve, on a built kernel rather than raw cubin bytes, and stores the result as a patch (a SASS-edited cubin). It does not call this tool.

### Artifacts and blobs

#### `artifact_list`

Lists the debug artifacts the server stored for you, newest first, such as profile reports and compile summaries. Never touches a GPU.

- **Takes:** `limit`, `kind`, and `include_all` (admin only).
- **Returns:** whether the server has a store, and each artifact's id, kind, label, owner, time and size.
- **Reach for it when:** you lost the id a tool returned, or want to see what you stored.
- **Used with:** `artifact_read`, `artifact_delete`.
- **Note:** these are KernelBox's server-side stored results, not KernelScope's per-kernel artifacts.

#### `artifact_read`

Reads one stored artifact by its id, in pages of up to 4 MiB, and parses it as JSON when one page holds it all. Never touches a GPU.

- **Takes:** `artifact_id`, `offset`, `max_bytes`, `decode_json`.
- **Returns:** the metadata, this page's content, the byte counts, `eof`, and `json` when parsed.
- **Reach for it when:** a profile or compile reply referred to a stored artifact instead of carrying it inline.
- **Used with:** `profile_cubin`, `precompile_kernels`, `artifact_list`.

#### `artifact_delete`

Deletes one stored artifact by id. Only its owner or an admin may, and the delete cannot be undone. Never touches a GPU.

- **Takes:** `artifact_id`.
- **Returns:** `deleted` and the id.
- **Reach for it when:** you are tidying stored reports you no longer need.
- **Used with:** `artifact_list`.

#### `stage_blob_status`

Checks whether a blob with a given sha256 is already staged on the server's task-store volume, and how much of a partial upload arrived, so an upload can resume. Never touches a GPU.

- **Takes:** `sha256`.
- **Returns:** whether staging exists, whether the blob is staged, its path and size, the partial byte count and the chunk limits.
- **Reach for it when:** you are about to upload a large input and may have done so already.
- **Used with:** `stage_blob` after it, `run_cubin` with `outputs[].seed` naming the staged file.

#### `stage_blob`

Uploads one chunk of a blob of up to 256 MiB to the task-store volume. The last chunk verifies the sha256 and publishes the file under its hash, and an already staged blob returns at once. Never touches a GPU.

- **Takes:** `sha256`, `total_bytes`, `offset`, `data_b64` (at most about 1.7 million base64 characters per chunk).
- **Returns:** `staged`, the path, the bytes received and the total.
- **Reach for it when:** an input is too big to send inline in a run.
- **Used with:** `stage_blob_status` before it, `run_cubin` after it.

#### `fetch_blob`

Pages a blob home from the task-store volume, either an output a run wrote with `return.mode='volume'` or a staged blob, up to 4 MiB per call. It can wait up to 60 s for a blob the GPU container has not committed yet. Never touches a GPU.

- **Takes:** `path`, `offset`, `max_bytes`, `delete_after`, `wait_s`.
- **Returns:** a compressed base64 chunk, the offsets and total, `eof`, and the sha256 on the last page.
- **Reach for it when:** a run's output was too big to come back inline.
- **Used with:** `run_cubin`, `batch_result`, `compileiq_result`.

#### `promote_blob`

Copies a run's output blob from `returns/` to `staging/` on the server without downloading it, so a later run can name it as an expected value, a seed or an input. Never touches a GPU.

- **Takes:** `file` (the `returns/` path a run reported).
- **Returns:** the staged path, sha256, size and `committed`.
- **Reach for it when:** a reference run's big output should become the expected value of later runs.
- **Used with:** `run_cubin` with `return.mode='volume'` before it, `run_cubin` naming the staged file after it.
- **Note:** `fetch_blob` and then `stage_blob` reach the same result, at the cost of a round trip of the bytes.

#### `share_blob`

Copies a blob this client staged to a `staging/share-<nonce>/` path that anyone it is given to can run on or fetch, because staged blobs are otherwise each client's own. The path is an HMAC of the store's secret, the client key and the sha256, so sharing the same blob again gives the same path and renews the same copy, and the path cannot be revoked while its owner keeps sharing the blob. Never touches a GPU.

- **Takes:** `sha256` (of a blob this client staged).
- **Returns:** the shared path, sha256, size and `committed`.
- **Reach for it when:** one client stages bytes another client must run on, as KernelScope does for the cubins and staged seeds of an item it exports.
- **Used with:** `stage_blob` before it, the other client's `run_cubin` or `fetch_blob` naming the shared path after it.

### CompileIQ

#### `compileiq_capabilities`

Says whether CompileIQ, NVIDIA's search over ptxas compiler controls, is installed on this server and which objectives it supports. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** `available`, and when it is not, a reason and a setup hint.
- **Reach for it when:** before a first `compileiq_start`.
- **Used with:** `compileiq_start`.
- **Note:** CompileIQ is an optional operator install, so many servers report it unavailable.

#### `compileiq_start`

Starts a bounded CompileIQ campaign that tries ptxas control settings on a PTX file and times each candidate on a real GPU, keeping only candidates whose outputs match the baseline byte for byte. Runs on a GPU at background priority.

- **Takes:** `request` (`ptx`, `arch`, `cases` of `run_cubin` items with outputs to compare, `budget`), `gpu_type`, and `validate_campaign_id` to re-validate a kept candidate.
- **Returns:** a campaign id and its status, or `queued` with a queue position.
- **Reach for it when:** source and SASS edits are exhausted and you want the compiler's own knobs tuned.
- **Used with:** `compileiq_status`, `compileiq_result`.
- **Note:** one campaign runs per client and four per server. KernelScope's `compileiq_start` wraps it for a kernel.

#### `compileiq_status`

Reports a campaign's progress and a bounded page of its trial history. Never touches a GPU.

- **Takes:** `campaign_id`, `after` (a trial cursor).
- **Returns:** the campaign's state and up to 64 trials from the cursor on.
- **Reach for it when:** a campaign is running, about once per second.
- **Used with:** `compileiq_start` before it, `compileiq_result` after it.

#### `compileiq_result`

Returns a campaign's full evidence, and the winning compiler settings and cubin only when the improvement was freshly A/B-validated. It can also attach chosen trials' settings and cubins. Never touches a GPU.

- **Takes:** `campaign_id`, `include_request`, and `trials` as a string, which is `all`, `top:K` (the K fastest valid trials) or comma-separated indices such as `"3,7"`.
- **Returns:** the evidence, and the trial artifacts inline or as one bundle file to page with `fetch_blob`.
- **Reach for it when:** a campaign has finished and you want the winner.
- **Used with:** `compileiq_status`, `fetch_blob`, `run_cubin_batch` to confirm the winner yourself.
- **Note:** owner or admin only.

#### `compileiq_cancel`

Stops a campaign, ends its compiler and search processes and cancels its in-flight GPU work, or takes a queued campaign out of the queue. Stops GPU work.

- **Takes:** `campaign_id`.
- **Returns:** the campaign's new state.
- **Reach for it when:** a campaign is no longer worth its GPU time.
- **Used with:** `compileiq_list`, `compileiq_status`.

#### `compileiq_list`

Lists the recent campaigns you may see, including ones from before a server restart, with a queue position for each queued one. Never touches a GPU.

- **Takes:** `limit` (1 to 100).
- **Returns:** the campaigns, newest first.
- **Reach for it when:** you lost a campaign id, or want to see what is running.
- **Used with:** `compileiq_status`, `compileiq_result`.

### Session

#### `session_end`

Does nothing, because this server keeps no separate sessions. It answers `supported=false` and stays only so that a KernelScope serve can end a session an older release recorded. Never touches a GPU.

- **Takes:** nothing.
- **Returns:** `supported: false`, `ended: false`.
- **Reach for it when:** never, as an agent.
- **Used with:** nothing.
- **Note:** only the KernelScope serve calls it.

