# How code is written here

Agents do most of the work in CUDA Explorer, and people read it. Write so that an agent
arriving cold from a grep hit can find the owner of a concept, understand it from the
code in front of it, and change it without breaking a distant caller; and so that a
person enjoys reading it. When rules pull apart, correctness wins, then clarity, then
brevity.

## Structure

- **One concept, one owner.** Each concept lives in one module. A module is named for what it owns: no `misc.py`, `helpers2.py`, `claims2.py`.
- **Split at real seams**: a phase, a responsibility, a data type. Files stay under ~1,000
  lines and are split past 1,500. A package's `__init__` docstring maps its modules, one
  line each.
- **Functions do one phase of work.** Aim under 50 lines; past ~100, split at the phase
  boundaries. A long function that reads as a straight pipeline of named steps beats a web
  of tiny helpers.
- **Compose, don't mix in.** A large class becomes a few objects with explicit interfaces,
  each owning its state and its lock, not one object assembled from mixins that share
  `self`.
- **Make state machines explicit**: states as an Enum, transitions in one function or table.
- **Pure core, effects at the edges.** Computation takes data and returns data; files,
  subprocesses, clocks and environment variables are touched at the boundary. Pure code is
  tested without patching anything.
- **One source of truth.** A value, table or file list lives in one place and everything
  else derives it. A list of files that feeds a hash, a cache key or a shipped image is
  computed (import closure, package walk) or pinned by a test that fails when it drifts:
  hand-kept lists went stale after every split. A table mirrored in another language is
  generated from the one source or held to it by a parity test.

## Names and imports

- Module-level names are specific enough to grep: `plan_registers`, not `plan`. Short names
  are for small local scopes.
- `_name` is private to its module (its own tests may reach in). A name another module
  imports has no underscore. The cross-package API is each package's documented public surface.
- Import a name from the module that defines it. No re-export layers, aliases or star
  imports; a package `__init__` exports only its declared API.
- Imports go at the top. A lazy import is for a heavy optional dependency or a measured
  startup cost, and says which. An import cycle means a module boundary is wrong: fix the
  boundary.
- No dispatch through constructed names (`getattr(mod, "_op_" + name)`): use an explicit
  table, so a grep for the function finds its caller.
- No new `sys.path` edges in product code (root rule 3).

## Data

- Give data a declared shape: a dataclass (frozen, with slots) for a record passed between
  functions, a TypedDict for a JSON shape built in more than one place, an Enum or Literal
  for a closed set of codes. A dict of ad-hoc keys does not travel through several functions.
- Wire formats are contracts: keys, key order, codes and the words clients match stay
  stable; versioned documents (`artifact@1`) fail closed on a mismatch.
- Annotate the signatures other modules call. Name a complex type instead of nesting
  generics.
- Output is deterministic: sort where order is not meaning (never `variants`: order is
  routing).

## Errors and state

- Fail closed. An unknown state refuses with a stable code and one sentence that names the
  input and says what to do.
- Catch the narrowest exception. A broad catch says why it is safe; nothing is swallowed
  silently.
- No mutable module globals except caches. A cache states its key and how it is
  invalidated, and keys on content (a hash of the true inputs), never on a hand-kept list.
- State shared between threads has one lock, declared next to the state, and a comment on
  what it guards.
- Importing a module only defines things: no I/O, threads or environment-dependent effects.

## Algorithms and performance

Speed matters: agents and people wait on these tools in tight loops (build, run, inspect,
edit), so a slow path taxes every iteration. Look for the big, cheap wins and take them.

- A refactor makes nothing noticeably slower (the call overhead of a split function is
  fine). A path whose cost grows faster than its input (a scan inside a loop over
  instructions, rows or requests) is a bug to fix; easy wins are worth taking on the way.
- Profile first (`py-spy`, `cProfile`, timing the real command), then optimise what
  dominates: loops per instruction, per row and per request; process start-up; subprocess
  round trips; parsing or hashing the same bytes twice.
- Prefer wins that cost no clarity: the right data structure (index once with a dict or set
  instead of scanning inside a loop), doing work once (parse or hash once and pass the
  result on; cache by content), batching (one subprocess or request for many items), and
  skipping work nobody reads.
- Keep it simple while making it fast. A speed-up that adds a layer, a second code path or a
  cache earns its place with a measured gain on a real input, or it stays out.
- Record the measurement (input, before, after) in the commit message, or in a comment
  where the code looks odd for speed.
- Native (Rust) code is for proven hot loops; the Python reference stays as its test oracle.

## Tests

- Test behavior at the boundary a caller sees, and name the test as a sentence:
  `test_a_draft_save_takes_the_req_id_the_page_adds`.
- Pass collaborators in (a clock, a runner, a root directory) instead of patching module
  globals. A test that must patch patches the module that owns the name.
- Never assert on source text, comment wording or line numbers. Architecture lints parse
  the AST.
- Wall-clock bounds only under the `timing` marker, with generous margins. Wait on a
  condition, never on a sleep.
- Test what a new mechanism does that the old code did not (state that outlives a call, a
  reused object, a crossed process boundary), not only the property it was built for. A
  fake takes an explicit signature, never `**kwargs`, so that it can fail.
- Code that arms a timer or thread around a hook that tests replace (an exit, a clock, a
  Modal call) copies the hook into a local when it arms, or a later test's stand-in runs
  when it fires.
- Process-global state gets an autouse fixture that resets it in every test file that
  writes it, because the cpu tier runs many files in one worker.
- A test that runs a subprocess starts it in its own session and kills the group on
  timeout, and never plants an endless device (`/dev/full`, `/dev/zero`) as a file the code
  reads.
- Before installing a parser or walker of real files, run it once over the real inputs
  under `timeout`, printing only counts. Write a walk up a parent chain as "until it stops
  changing", never "until it equals /".

## Comments and docstrings

Code says what; a comment says why.

- Keep a comment for what the code cannot say: an invariant, a hazard, an ordering or
  concurrency constraint, a unit, a measured hardware fact, a refusal reason, or why the
  obvious alternative is wrong. One or two plain sentences.
- Point at evidence instead of retelling it: a test's name, `Law Z3`, `D16`, a doc anchor. No
  history (who found it, which review round, when), no CAPS, no banners, no commented-out
  code.
- A module docstring says what the module owns, where to start and the invariants that
  matter. A public function gets one line when its name and signature do not already say
  it; a private helper gets none unless something about it surprises.
- A stale comment is worse than none: when code changes, fix or delete the comments around
  it.
- Docstrings read at runtime are product text: MCP tool descriptions (`fn.__doc__` in
  `studio/kernelbox/python/kernelbox/mcp/tools/registry.py`), `kbox_help` module docs and argparse
  `description=__doc__`. Change them on purpose, with their goldens.

## Text people read

- Tooltips, labels and messages are short, plain and concrete: what the thing is and what
  to do with it. A tooltip is one sentence, at most two. One vocabulary across the UI, the
  CLI and the docs.
- Machine-read strings (wire keys, refusal codes, words a client matches) change only on
  purpose: grep every reader, JS and tests included, first.

## Format

- Python: PEP 8 names, four-space indents, lines up to 110 columns, one statement per line.
  No style linter is gated: `make lint` runs no ruff or flake8, and the repo has no root
  `ruff.toml`.
- JavaScript: ES modules with explicit imports; `const` by default, `let` when reassigned,
  never `var`. What tests and other pages call is put on `window` in one place.
- Rust: `rustfmt`.
- No formatter rewrites the tree. Match the surrounding code; dense is fine when it reads
  well.

## What to change, and what to leave

When rewriting, spend effort in this order: behavior and contracts stay identical (tests
prove it); structure (owners, seams, no god functions or classes); explicit data and state;
canonical names and imports; measured performance; local tidiness. Not worth a change on
their own: quote style, `%` formatting versus f-strings, `Optional[X]` versus `X | None`,
blank-line nits. Fix those only in code you are rewriting anyway.
