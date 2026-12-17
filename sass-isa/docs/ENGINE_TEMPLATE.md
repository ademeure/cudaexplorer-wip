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

## Fuzzing

`sass-isa/regen-rs/fuzz` holds two cargo-fuzz targets. They sit outside the
workspace because they need a nightly toolchain and libFuzzer.
`handle_request` feeds one request line to the serve protocol, as a child
receives it, and fails on a panic, on a request that runs past 10 seconds,
and on an answer that is not one line of JSON with an `ok` field. `assemble`
feeds any text to the assembler. Both run against
`schemas/sm_120a/schema.json`, or the file `SASS_FUZZ_SCHEMA` names. The
checked build they run also panics on integer overflow, which the shipped
build does not.

```sh
cargo install cargo-fuzz
cd sass-isa/regen-rs
mkdir -p /tmp/corpus && split -l 1 fuzz/seeds/requests.jsonl /tmp/corpus/seed   # texts.txt for `assemble`
cargo +nightly fuzz run handle_request /tmp/corpus -- -dict=fuzz/serve.dict -max_total_time=600 \
  -timeout=25 -rss_limit_mb=10000 -max_len=8192
```

Ten minutes is a first run, not a campaign. `cudaparsers/fuzz` holds the
matching target for the cubin, fatbin and DWARF parsers.
