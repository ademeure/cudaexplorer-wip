# Searching the text of kernels

The kernel search (the crumb's first segment, the magnifier and the project's name, [CATALOG.md](CATALOG.md)) matches names at
once, as it always has. Content search is off until the **file contents** toggle in the search dropdown's top row is
on (`#ksPickContents`, the setting `picker.contents`, which Settings › Layout shows as "Search file contents"). While
it is off, the page sends no `kernel_text_search` request at all, the dropdown shows name matches only, and the
Contents section takes no room. While it is on, a **Contents** section below the name matches is there from the
dropdown's first paint: it says it waits for 3 or more characters, and then lists the kernels whose source files hold
what was typed, each with its matching lines and their line numbers. A click on a line opens that kernel with the
Source pane at that line. The choice is kept in that browser, so it holds over a reload. A visitor's preview has no
serve to search with, so it hides the toggle. An agent gets the same search through `list_kernels {contains}`, which
the toggle does not change.

The code: `src/lineinfo_split/textsearch.py` (the searcher), `serve/textsearch_ops.py` (the op and the searcher's
keeper), `webui/textsearch.js` (the Contents section), and four small hooks in `webui/picker.js`: the section, each
query, the keys that reach its lines, and the file contents toggle.

## What it finds

- **Whose kernels.** Only the kernels the person's own list shows: their own and the starting kernels, archived
  ones too (marked `archived`). The page sends the names its list holds. The searcher resolves each name with
  `versions.artifact_paths` in the serve's own data dir, which is the reader the page's own open of a kernel uses
  (`GET data/<name>.json`). So a name that only another person's store holds finds nothing, and a person's serve
  sees no other person's home at all (`serve/person_view.py`).
- **What text.** Exactly what the Source pane shows when the kernel opens: each file of the artifact's `files`
  list, else its `orig_source` as `<kernel>.cu` (`deriveFiles` in `webui/app_load.js`). Never the SASS, the PTX, a
  cubin, a run or a build output. Each file is searched up to its first 1 MiB, and a kernel up to its first 256
  files; a file whose path is longer than 1,024 characters is left out. Edits not yet built are not on the
  serve, so they are not searched.
- **How it matches.** A substring of 3 to 200 characters on one line, ignoring ASCII case. The first 50 kernels
  in the list's order are answered, each with its first 3 matching lines and a count of the rest. When more
  kernels match, the section says "Showing the first 50 kernels whose contents match". A list of more than 5,000
  kernels is searched in its first 5,000, and the section says so.

## What it costs, and who pays

The serve process only checks the query, hands it on and waits, so a search costs it no CPU worth counting: the op
names no kernel to the dispatcher (`serve/op_kernels.py` classifies its `kernels` key as naming none, and
`serve/kernel_marks.py` lists it as a read), so it takes no family lock and marks no kernel as touched. The work
happens in the serve's **searcher**, a process of its own:

- The first query starts it, and it ends after two minutes without one. It also ends when its serve ends,
  because its input pipe closes.
- The query reaches it over a pipe of the default size: every person's serve runs as one user, whose pipes share
  one quota, so the searcher reads a long query in as it arrives rather than enlarging its pipe. A query longer
  than the pipe (more than about 2,400 names) to a searcher that gets no CPU answers `search_timeout`, and the rest
  of its line is written in the background, so the searcher and the text it holds stay.
- It answers one query at a time. A newer query, from the page or an agent, stops the older one between two
  kernels or at its next sleep, and the older one answers `superseded`. The page asks only while the file contents
  toggle is on. It waits 300 ms after the last keystroke, or after the toggle is turned on, before it asks, and it
  aborts its own older request, as it does when the toggle is turned off.
- It reads an artifact as a growing decoded prefix and stops at the end of the `files` list. The SASS after it
  is never decoded. The text it read is kept by the payload file's stat (a version's payload never changes), up
  to 64 MiB, and so is which payloads are too big to read, so a second search reads no artifact. Past 64 MiB
  it keeps a fixed part between searches rather than letting each search push out what the next one needs
  first. A kept text is served while its file keeps its device, inode, size, mtime and ctime and is still reached
  from the data dir through real folders only (one `lstat` of each step), so a payload moved out and linked back
  is refused, as the page's open refuses it. A payload that cannot be decoded is kept as such too. Once the store
  moves, the entries whose files went are dropped, so a deleted kernel's text leaves the searcher's memory; each
  query checks up to 512 of them, the least recently used first, and the next goes on from there, so the sweep
  never takes a query's whole time. A move during a sweep lets it finish before another starts.
- It resolves kernel names as it reaches them, 16 at a time (about 4 ms of CPU) through one store connection for
  the whole query, with the pacer between chunks. The resolved paths are kept while the store's database keeps
  its stat, since a kernel's current version changes only by a commit to it, so a query cut short leaves the
  next one less to do, and a query cut at 50 kernels resolved no further.
- It answers within 3 s. When the time runs out it says how many kernels it searched ("Searched 400 of 2,000
  kernels before the time ran out, because the box is busy").

### Idle priority

The searcher sets nice 19, `SCHED_IDLE` and the idle I/O class on itself. A person's serve may do this, because
its system call filter lets a process change its own priority (`_SELF_ONLY` in `serve/personal_backend.py`).

That alone does not keep it off other people's CPUs. Each person's serve runs in a cgroup of its own whose CPU
weight equals every other person's (`serve/person_cgroups.py`). The kernel schedules a cgroup against its siblings
by the cgroup's weight, so a `SCHED_IDLE` task alone in its cgroup gets that cgroup's full share. The idle class
only yields to the same person's own work. Likewise, an NVMe disk with the `none` I/O scheduler ignores I/O
classes.

So the searcher also backs off by itself (`textsearch.Pacer`):

- After every 5 ms of its own CPU time it compares that with the wall time that passed meanwhile. When the wall
  time ran 1 ms or more ahead, it was runnable but not running, so no CPU was idle for it (or the disk kept it
  waiting). It then sleeps 50 ms, doubling to 400 ms while the stalls go on, and it runs at full speed again
  once a check finds none. Under steady contention it therefore takes at most about 5 ms in every 405 ms, about
  1 % of one CPU. What a query used since the last check carries over to the next query, so a stream of queries
  each too short to reach a check (an agent asking in a loop, each answer from the cache) is paced as one long
  query would be; the wait between queries is no stall and is not counted. This needs nothing from `/proc`: a
  person's serve does not let its children open their own `/proc/self/schedstat` (checked in the read jail, and
  the searcher is tested inside it).
- Its reads of artifact files are held to 64 MiB/s, in bursts of up to 8 MiB.
- No sleep runs past the query's 3 s, and the pacer checks the time between kernels, between a kernel's files,
  and at every 64 KiB chunk and gzip member of a payload, so one big kernel cannot hold the searcher past its
  time. Both a payload's file bytes and its decoded bytes are capped at 16 MiB, so gzip members that decode to
  nothing cannot make it read on.

The measurement is in "Measured" below.

## Visitors

A visitor's preview has no serve behind it: the front door answers the reads it recorded and refuses everything
else. So a visitor gets name matches only. The
door refuses the op, so a visitor's search costs the box nothing, and once the preview page defines
`Panes.preview`, the page does not even ask.

A shared public serve, where many people share one serve and one store, has one searcher for all of them, so
one person's newer query stops another's. Personal serves, where each person has their own, are not affected.

## The op

`kernel_text_search {q, kernels}`. `kernels` lists kernel names (`list_kernels`' `artifact_name`) in the order to
answer them, 1 to 5,000 of them. A name that is no kernel name of the store is left out and counted under
`skipped.unreadable`. The answer is

```
{ok, kernels: [{name, hits: [{file, line, text}], more?}], searched, of, cut, timed_out, skipped, ms,
 slept_ms, stalled_ms, cache_bytes}
```

`skipped` counts names with no readable artifact (`unreadable`) and artifacts whose files list does not end
within the first 16 MiB (`too_big`). When the searcher ended on its own before it answered (its two-minute idle
exit racing the query, or it died), the serve asks once more of a new searcher, within the time the request has
left (and only with at least 1 s of it), and only when no newer query was asked meanwhile. A searcher the serve stopped (for 5 minutes while a
query waited, it neither answered nor was seen to read a query: bytes written past the pipe's size show a read, bytes that only fill it do not) is never asked again for that query, which answers `search_timeout`. `slept_ms` is the time the searcher spent backing off, and `stalled_ms` the
time it was runnable but not running. The refusals are `bad_request` (400), `superseded` (409), `search_timeout` (503, the searcher got no CPU in
time; it is left running, so its text stays) and `searcher_ended` (503).

`list_kernels {contains}` runs the same search on the kernels of the rows it lists, in their order, each by the
name its store keeps it under (a scratch row's file, so an import is searched too). It keeps only the matching
rows, gives each its `matches` (`hits`, `more`), and adds `contains` (`searched`, `of`, `cut`, `timed_out`,
`skipped`, and `not_searched` past the first 5,000 kernels). It searches after its sort, so `sort: modified` gets
the newest matching kernels.

## Measured

This was measured on a shared 24-CPU Linux server whose load average was 38 to 45 from other work at the time.
Person A had a store of 2,000 kernels, each a real snapshot with a source file of about 3 KiB, and searched it in
a loop, each query starting as soon as the last answered, through the searcher as the serve runs it. Person B
compiled `demos/starting/gemm/gemm.cu` with `nvcc -cubin -O3`, 15 times in a row per run. Each person ran in a
systemd user scope of their own with `CPUWeight=100`, siblings as the box's per-person cgroups are, and both were
pinned to the same single CPU with `taskset`, so every cycle the searcher took was one the compile did not get.
Each of 6 rounds ran every condition once, in turn, so the box's own load fell on all of them alike, which gives
90 compiles per condition.

| A's searcher | B's compile, median | mean | vs alone (median, mean) |
|---|---|---|---|
| none (B alone) | 0.379 s | 0.399 s | |
| as shipped, 2,000 kernels per query | 0.377 s | 0.389 s | -0.5 %, -2.5 % |
| as shipped, 100 kernels per query (2 ms each, an agent's tight loop) | 0.369 s | 0.410 s | -2.6 %, +2.8 % |
| idle priority, nice 19 and idle I/O, but no pacer | 0.672 s | 0.726 s | +77 %, +82 % |
| normal priority, no pacer | 0.689 s | 0.772 s | +82 %, +94 % |

So the searcher as shipped costs another person's compile nothing that this box's noise (a few percent) can show,
while idle priority alone nearly doubles it, because across sibling cgroups `SCHED_IDLE` does not yield, as "Idle
priority" above says. A's own queries were not starved either: a warm query over 2,000 kernels answered in a
median 38 ms of wall time and searched all 2,000. A warm query over 2,000 kernels costs the searcher about 50 ms
of CPU. The first, cold one resolves every name and reads every artifact once, which takes about 1.5 s of CPU, at
idle priority and paced.

The pacer is what holds the cost there. In a later rerun of B beside A's 100-kernel loop (8 interleaved rounds,
120 compiles each), the loop cost B's compile -1.1 % at the median and +0.2 % in the mean, and of the loop's
122 s, the searcher slept 72 s backing off, in 528 sleeps, after seeing 1.5 s of stalls over 19,727 queries.
