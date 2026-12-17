# kg-check

The repository's secret judge, which `scripts/secret_lint.py` runs. It is written in Rust so that a scan of
the whole tree, or of the whole history, takes seconds rather than minutes.

- `kg-check secrets ...` is the judge (`src/secrets.rs` lists its subcommands): one table of patterns
  (`src/secrets/table.rs`) renders the pattern `git grep` runs and judges each match, and the tree and
  history scans read the repository through git. Every answer ends in an end mark that counts its records,
  so the caller refuses an empty or cut one, and every text arrives on stdin. A refusal's kind is its exit
  status alone (`REFUSED` in `src/secrets/scan.rs` and in `secret_lint.py`), and on any failure the caller
  prints only its own words, never anything the binary wrote. Each git child is started with
  `PR_SET_PDEATHSIG` set to SIGKILL on Linux, so it dies with the binary.
- `kg-check source` prints the source identity `make kg-check` built it with.

The stamp check that `scripts/kg_check.py` runs before every call is a freshness check, not an attestation:
the stamp is the binary's own statement of the sources it was built from, so a stale build is refused, but a
binary that states the right stamp and answers falsely is not.

## Build

`make kg-check` builds it. Its one dependency, the `regex` crate, is locked at the versions
`sass-isa/regen-rs/Cargo.lock` locks, so it builds offline from a Cargo cache that has built the assembler.
The build is stamped with `python3 scripts/kg_check.py --source`, the sha256 of Cargo.toml, Cargo.lock,
build.rs when there is one and every .rs file under src/, and `python3 scripts/kg_check.py --check` says
whether the binary secret_lint runs is built from the sources now.

## Environment

`KG_CHECK_BIN` names another binary, which must be built from these sources too.
