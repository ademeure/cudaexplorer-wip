# The assembler engine template

Use [`sass serve`](../../docs/assembler.md#try-a-manual-control-word) to assemble
or decode many instructions from a terminal or a program. It loads a schema
once, accepts one JSON request per line and exits when you close its input.

`sass template` is an optional Linux x86-64 command for a process supervisor
that manages several assembler sessions. It loads one schema, then forks a
child per session so the children can share the tables. The personal launchers
need no extra template process.

The supervisor starts the template with an empty environment, passes an open
schema file descriptor of 3 or higher with `--schema-fd` and supplies an
accepted SHA-256 digest with `--sha256`. It waits for `ready <digest>`.
If the schema fails validation, startup fails before any session is available.

The supervisor sends `fork` and `reap <pid>` commands over pipes. Each child
handles the same JSON requests as `sass serve` on its own pipes. The
[implementation](../regen-rs/crates/bin/src/bin/sass/template.rs)
defines the child handoff and lifecycle. Run `sass template --help` for the
request size, CPU time and memory limits.
