# Viewer server reference

The server behind the ISA viewer: `serve.py` (a 30-line entry script) and `server/`. Start with
[../README.md](../README.md) for how to run it; this file is reference, so grep it by topic. Paths:
`server/` and the pages are in `viewer/`, and `tools/` means `sass-isa/tools/`. A test named here
without a folder is one of the viewer's tests.

## Modules

| Module | Owns |
|---|---|
| `app.py` | the composition root: `App(cfg)` (all state), `_GET_ROUTES` / `_POST_ROUTES`, `_arch_ctx` (primary and sibling contexts), the boot warm, `main` |
| `http.py` | `Handler` (one GET/HEAD dispatcher, `_dispatch_post`), `ThreadingServer`, request parsing, ETag/304, gzip, CORS, `_resolve_bind` |
| `config.py` | the frozen `Config`, `KNOBS`, `load` (the only environment reader); `serve.py --check-config` prints it |
| `cache.py` | `LRU(maxsize, ttl, weigh/maxweight, on_evict)` and `FileMemo` (keyed by device, inode, size, mtime_ns, ctime_ns); every server cache is one of them |
| `discover.py` | `--corpus auto`: fills unset corpus knobs from the data roots covering the most arches (the helper: the first root holding one) |
| `corpus.py` | `CorpusIndex` (packed Rust helper or the v1 blobs), `CorpusFederation` (per-arch members in one id space; a member whose helper dies is demoted and retried), the source join, and a shared studio's idle stop of the helpers |
| `search.py` | `/api/search`, `/api/kernel`, `/api/corpus_meta`, `/api/corpus_names`, `/api/isa_search`; the dependency filter's R/W model (`_load_rw`) |
| `kernel_labels.py` | the kernel label store: each corpus kernel's branch-label map, made once where nvdisasm runs, read by a shared studio's `/api/kernel` |
| `disasm.py` | nvdisasm paths, the cubin root, per-function disassembly, `/api/disasm`, `/api/upload`, `word_texts` (every word through `rsi_core.nvdisasm.words`, shared with cross-decode and the witness certifier) |
| `decode.py` | decode, assemble, cross-decode, flag compat, modcombo, complete, suggest, modifier order, sample lines, F2FP, value diff |
| `explain.py` | `/api/explain` over `viewer/explain_core.py` |
| `atlas.py` | `/api/atlas*`: `tools/isa_atlas.py` documents, inputs resolved through the families so the atlas never reads evidence another route would refuse; one cached Inputs bundle per arch keyed by schema sha and input identities |
| `witness.py` | the witness index and its runtime overlay, `/api/variant_sample`, `/api/witness`, modifier witnesses, sampleable keys, certified defaults; the offline tools' library (`tool_app`, `load_ctx`, `pin_modifier_order`, ...) |
| `evidence.py` | attestation, legality, coverage freshness, PTX presence, the pipeline reference |
| `measured.py` | the measured-silicon census (`/api/measured`, from `measured/data/isa/<arch>/`) |
| `timing_law.py` | `/api/timing_law*` ([../../docs/TIMING_LAW_PAGE.md](../../docs/TIMING_LAW_PAGE.md)) |
| `assets.py` | per-arch asset resolution and the `/api/archs` manifest |

Outside `server/`: `explain_core.py`, and the maintainer scripts in `tools/` (memory calibration,
"Memory" below).

Couplings worth knowing: `timing_law.py` loads `timing/table.py` by path. `search.py` and `discover.py`
import the scheduler (`tools/stall`: `sass_rw`, `analyze_deps`, `ArtifactBundle`).

## Settings

The viewer is configured by environment names, and this table is that interface. Precedence:
command line, then environment, then the default. A malformed value or an out-of-range number
refuses startup. There is no configuration file: a leftover `--config` or `VIEWER_CONFIG` refuses
startup with a sentence that points to [docs/local.md](../../../docs/local.md), because ignoring it would
serve different settings from the ones the operator wrote. CLI flags: `--port --host --corpus
auto|explicit --corpus-expected 0|1 --tailnet --local --access-log --keep-requests --memory-max
--check-config --reference-only --reference-sass PATH`, and `--build-labels` ("Kernel label store").
`uv run local.py --viewer` starts it with `--reference-only` (no NVIDIA tool runs), or with
`--reference-sass PATH` when given `--sass PATH`, so that decode and the static check use the local
assembler; see [docs/local.md](../../../docs/local.md).

The attribute column is where the code reads a setting, as `app.cfg.<attribute>`.

| Env name | Attribute | Default | What |
|---|---|---|---|
| `VIEWER_ARCH` | `arch` | from the schema's `arch` | primary arch; must agree with the schema or startup refuses |
| `VIEWER_PORT`, `VIEWER_HOST` | `port`, `host` | 8765, `127.0.0.1` | `host` wins over `tailnet` |
| `VIEWER_TAILNET` | `tailnet` | off | bind the tailnet IP only (falls back to local-only) |
| `VIEWER_NVDISASM_ARCH` | `nvdisasm_arch` | `SM103a` style from `arch` | |
| `VIEWER_SCHEMAS_DIR`, `VIEWER_SCHEMA_MAP` | `schemas_dir`, `schema_map` | `sass-isa/schemas`, `{}` | map = arch → schema path (JSON or `A=P` list); map entries beat discovery |
| `VIEWER_SIBLING_CTX_MAX` | `sibling_ctx_max` | 3 | sibling contexts kept; 0 unbounded |
| `VIEWER_ABSENT_ARCH_NOTE` | `absent_arch_note` | unset | the reason a fleet arch without a shipped schema gives |
| `VIEWER_CORPUS_EXPECTED` | `corpus_expected` | 1 | 0: no corpus by design; the page drops the build-one note |
| `VIEWER_CORPUS` | `corpus` | `explicit` | `auto` runs discovery |
| `VIEWER_ACCESS_LOG` | `access_log` | off | write each request line (client address, path, query) and a handler exception's message to stderr; off keeps no request in the log |
| `VIEWER_KEEP_REQUESTS` | `keep_requests` | off | off: every API request runs as one that keeps nothing it sent (`rsi_core.serve_mode.request_scope`), so the shared nvdisasm store on disk and the tools' notes (the assembler's F2FP, legality and UR lines) hold none of it; on: they keep it, which makes repeated corpus disassembly faster |
| `VIEWER_MEMORY_MAX` | `memory_max` | 0 | the memory this process and its engines may hold ("Memory" below); 0 is no ceiling, because what a viewer needs depends on its corpus and arches; a hosted deployment sets it a few GiB under the hard cap of the process's cgroup |
| `VIEWER_IDLE_RELEASE_S` | `idle_release_s` | 600 s | under a `memory_max`, what nobody has used for this long goes back: each idle `sass serve` engine, each sibling no request holds, the primary's atlas inputs (kept on a shared viewer) and lab index, and on a shared studio each corpus member's `corpus-index serve` helpers ("Memory" below); 0 keeps everything |
| `VIEWER_MAX_CONNECTIONS` | `max_connections` | 64 | connections served at once; one more is answered 503 and closed |
| `VIEWER_SHARED` | `shared` | 0 | 1: a studio many people share, so the viewer starts no nvdisasm run, no Followed-by search and no speculative Encoding-lab warm (the lab builds its index on first use); each route that would answers `{"ok": false, "off": true, "error": <sentence>}` with HTTP 200, the page shows that sentence as plain text, and `/api/archs` says `"shared": true` with the sentences the page shows in `"shared_sentences"`, so the page keeps no copy of them. `/api/kernel` reads a corpus search hit's words from its cubin's `.text` bytes, as search does, so its reply has no label map and the page cannot resolve a branch target written as a label (see "Kernel disassembly"), and a kernel whose bytes give no words says so in `ic_error`. Behind the routes, `main` shuts nvdisasm's one door for the whole process (`rsi_core.nvdisasm.refuse_runs`), so a path whose own check is missing raises `Unavailable` with the nvdisasm sentence and starts no run. A shared studio starts no NVIDIA tool at all. Besides the command it runs at start-up under `--tailnet` to find the address it binds, the only processes it starts are its own `sass serve` engines, the corpus index's `corpus-index serve` helper, `rg`, `c++filt`, the `zstd` command, and this Python for the assembler's reserved-override build. `test_shared_studio.py` checks that `main` shuts the door, and that the routes which would reach a process (cross-decode, modifier synthesis and witness) start none outside that list. The witness index still binds certified defaults to this host's nvdisasm through `rsi_core.nvdisasm.binary_sha256`, which hashes the binary's file and runs nothing |
| `VIEWER_PUBLIC` | `public` | 0 | 1: a viewer served to the public, so `/api/archs` says `"public": true` and the page shows no corpus-audit headline (the arch picker's rate and the About page's) and no stale-artifact warning. Every table it sends, and any API answer that passes a table's `_meta` through, leaves out how the table was derived: `_meta` keeps only the identity the page binds tables by (arch, format, version, status, completeness and sha256 keys, scalar values only), and `_prov`, `_layer_provenance`, `_gen1_provenance` and, in table files, `note`, `notes`, `*_note` and `*_notes` are removed (`http._public_json`, built once per file version and at start by `warm-public-tables`). |
| `VIEWER_HEAVY_SLOTS` | `heavy_slots` | 2 | concurrent heavy requests |
| `VIEWER_WARM_AT_BOOT` | `warm_at_boot` | 1 | 0 skips the warm threads' work (the manifest gate still opens) |
| `VIEWER_SEARCH_CACHE_TTL` | `search_cache_ttl` | 30 s | `/api/search` memo; 0 off |
| `RG_BIN`, `VIEWER_RG_THREADS` | `rg_bin`, `rg_threads` | `rg` on PATH, min(16, CPUs) | ripgrep fallback search |
| `CORPUS_INDEX_BIN` | `corpus_index_bin` | `regen-rs/target/{fast,release,debug}/corpus-index`, PATH | packed-index helper |
| `VIEWER_PACKED_START_TIMEOUT`, `_HELPER_NICE`, `_SHARED_HELPER`, `_POINT_HELPER`, `_SEARCH_HELPERS`, `_LOAD_WORKERS` | `packed_*` | 180 s, 4, 1, 1, 1, 4 | helper processes per member (below) |
| `SRC_CORPUS_INDEX`, `SRC_CORPUS_INDEXES` | `src_corpus_index(es)` | unset | the split source index (legacy) |
| `VIEWER_CORPUS_ROOT` | `corpus_root` | unset | cubin root for kernel disassembly and live sampling |
| `VIEWER_WHOLE_DISASM_MAX_BYTES` | `whole_disasm_max_bytes` | 32 MiB | largest cubin disassembled whole (fallback) |
| `VIEWER_DISASM_MAX_OUTPUT_BYTES`, `VIEWER_FUNC_DISASM_{MAX_OUTPUT_BYTES,NEG_TTL,PER_CUBIN}` | `disasm_max_output_bytes`, `func_disasm_*` | 1 GiB, 256 MiB, 120 s, 2 | per-function disassembly limits |
| `VIEWER_PROX_IC_WORKERS` | `prox_ic_workers` | 8 | control-word recovery for search examples |
| `VIEWER_WITNESSES`, `VIEWER_WITNESSES_MAP` | `witnesses`, `witnesses_map` | unset | explicit witness files (single pre-federation file; arch → file) |
| `VIEWER_SAMPLE_*` | `sample_neg_ttl`, `sample_cubin_budget`, `sample_deadline_s` | 300 s, 20, 25 s | live variant sampling |
| `SASS_SILICON_LEGALITY` | `silicon_legality` | unset | legality file for the primary arch only |
| `VIEWER_PIPELINE_REFERENCE_DIR` | `pipeline_reference_dir` | unset | `/api/pipeline_reference` |

Declared cross-unit names, read as they are: `SASS_ISA_SCHEMA` (then `NV_SCHEMA`,
then `sass-isa/schema.json`), `CORPUS_INDEX` (`/var/tmp/corpus_index`), `CORPUS_INDEXES`
(`os.pathsep` list; `''` is a federation of one empty entry, which disables corpus search),
`SASS_SCHED_DATA` (`rsi_core.paths.default_sched_data_dir`), `WIKI_ISA_DATA`, `CORPUS_BUILD_DIR`
(stripped, empty is unset, `~` expanded), `VIEWER_DATA_ROOTS`, `KSCOPE_ALLOWED_HOSTS` (KernelScope's
comma list of the names its serve answers besides loopback, which the viewer answers too: "Host" and "CORS"
under "Requests"). Blank values keep
each old reader's meaning (`test_config_fidelity.py`). Ignored with a warning:
`VIEWER_WITNESS_AUTOBUILD`, `VIEWER_WITNESS_AUTO_DIR`, `VIEWER_WITNESS_AUTO_ROWS`.
Not viewer settings but read underneath: `SASS_SERVE_BIN`, `SYNTH_RUST_PROBE_BIN`, `NVDISASM`,
`F2FP_INDEX_DIR`, `SASS_PINNED_FROM` (`tools/pinned_engine.py`).

The schema store (`tools/viewerstore.py`, "Memory" below) reads two names of its own:

- `VIEWER_NATIVE_STORE` — which schema store the viewer runs (unset: the native one).
  Unset or 1: the native store, which needs `libviewerstore` (`make viewerstore-native`) and
  raises at the first schema load when the library is missing or stale; 0: the legacy Python
  store, plain dicts from `json.loads`, which `uv run local.py --viewer` runs because it needs no build; shadow: both, each native
  answer compared with Python's and a difference or a file loaded through Python told on stderr;
  shadow-strict: either raises.
- `VIEWER_NATIVE_STORE_LIB` — the path of another build of `libviewerstore` to load.
  Unset: `sass-isa/native/viewerstore/target/release/libviewerstore.so` (`.dylib` on macOS).

## Requests

- With `VIEWER_PUBLIC=1`, `/api/f2fp_search` matches `q` as plain text and echoes the original
  text in `pattern`. Private viewers accept regular expressions.
- Dispatch order (`Handler._dispatch`): flat `/coverage_by_variant.json`
  and `/schema.json` (the primary's, from the schema the process decodes); a flat arch asset
  name (primary); `/schemas/<arch>/<name>.json` (`AS._ARCH_ASSET_NAMES`, the served rows of
  `tools/served_assets.py`); `/schemas/<arch>/schema.diff.json` (the Compare ISA Versions projection,
  built lazily from the served schema, gzipped, ETag over file identity); `/examples/trivial/...`
  (an allowlist); the GET route table; then the static allow-list
  (`_STATIC_PATH_RE`): only `/` and a `.html`, `.js`, `.mjs`, `.css` or `.json` file of the viewer's
  root, `app/` or `atlas/` goes on, and every other path is a 404, so the server's source, `tests/`,
  `docs/`, `db/`, scripts, notes and folder listings are never served; `.json` with a `.gz` sibling;
  static files.
- `schema.json?pack=1`, on the flat address and on `/schemas/<arch>/`, sends the same schema packed for
  the wire (`server/schema_pack.py`, `sass-isa/schema-pack@1`): each table of a bit field's value names
  (`modifier_groups[].values` and the like, 94 to 99 % of a schema's bytes) once, as runs. It is what the
  page asks for (`app/nav.js:fetchPackedSchema`, unpacked by `app/schema_pack.js`), built once per file version
  from what the plain address sends (the public form on a public viewer), gzipped, under an ETag of its
  own. The packer checks every table it writes against the one it read, and a schema it will not pack
  goes out plain, which the page reads as well. Measured for the public form at gzip level 6:
  sm_120a 4,579,653 bytes plain and 480,119 packed. The plain address is unchanged. Test:
  `test_schema_pack.py`.
- `/schemas/<arch>/ptx_correlation.json?lean=1` sends the PTX ↔ SASS table with its examples apart
  (`server/ptx_lean.py`): each pair example cut to the one row the page's suspicion badge reads, each
  triple list cut to its length, and the table's mark as `"$lean"` (a hash of the plain document).
  `?examples=<PTX key>&of=<mark>` sends that key's whole examples, which the page asks for when a person
  goes to open one (`app/nav.js:ensurePtxExamples`) and puts back in the cut ones' place. Both are built
  once per file version from what the plain address sends (the public form on a public viewer), gzipped,
  under an ETag of their own, and at start on a public viewer. Every key's examples put back into the lean
  document give the plain document. A table the split refuses goes out plain, which the page reads as
  well; a key with no examples is a 404, and a mark that is not this table's is a 409, so a page never
  mixes two tables. Measured on 2026-12-06 over the stored tables at gzip level 6: sm_120a
  5,042,477 bytes plain and 834,714 lean, with 917 keys' examples of 2,617 bytes at the median and
  102,228 at the largest; sm_100a 6,204,058 and 940,557. The plain address is unchanged, and the flat
  `/ptx_correlation.json`, which the page asks for when it has no manifest, always sends the plain table.
  Test: `test_ptx_lean.py`.
- Handlers return a dict; `_status` sets the code; `_guarded` turns an exception into a logged
  500 `{"ok": false, "error": "internal error: <Type>"}`. Without `access_log` the log line is
  the exception's type and frames (`http.py:log_exception`), because its message can quote the request. A refusal is `ok: false` with an
  `error`; "nothing found" is `ok: true` with `found: false` and a `reason`.
- POST: the route's body cap is checked before reading (413, and a declared giant body is never
  drained); a heavy route takes a slot before reading the body. Caps: 1 KB for `decode`,
  `disasm`, `assemble`, `cross_decode`, `witness`; 4 KB `modcombo_synth`, `suggest`; 8 KB
  `decode_batch`; 64 KB `flag_compat`; 1.5 MB `assemble_lines`; 32 MB `value_diff`.
  `assemble_lines` takes no heavy slot but one of its own, so only one runs at a time (PAGES.md, "SASS Checker").
  `app.asm_lock`, which every assembler call holds, is a `FifoLock`: its waiters get it in the order they asked.
- Heavy routes: GET none by flag (`variant_sample` takes a slot only for a live scan; a cold
  atlas build takes one); POST `upload`, `cross_decode`, `witness`, `modcombo_synth`, `suggest`,
  `value_diff`. No slot within 20 s answers 503 "server busy".
- Every reply carries `Cache-Control: no-cache`. Static files and schema payloads get a weak ETag
  over file identity, and a 304 needs an `If-None-Match` match (`Last-Modified` has one-second
  resolution, so a same-second replacement could look unchanged). HEAD answers like GET without a
  body and never runs an API route (`test_head_parity.py`).
- Every reply the handler writes carries `X-Content-Type-Options: nosniff` and `Referrer-Policy:
  same-origin`, and every one but the atlas page's (`/atlas.html`) carries `X-Frame-Options:
  SAMEORIGIN`, each once (the bare 503 the server writes when it is at its connection cap, which has no
  body, carries none). So a
  browser takes each file as the type it is sent as, sends a viewer page's address to the viewer alone,
  and lets only the viewer's own pages frame a viewer page (`app/nav.js` frames `arch_diff.html`).
  The referrer policy is `same-origin` rather than `no-referrer`, because under
  `no-referrer` a browser sends a form's POST with `Origin: null`, which the POST rule below refuses.
  Pinned by `test_static_allow_list.py`.
- Every page (`/` and each `.html` the static rule serves) also carries one `Content-Security-Policy`
  (`http.py:_page_policy`): scripts only from the viewer's own files and the page's own inline scripts, each
  named by its sha256 (`inline_script_hashes`), taken after each CR LF and lone CR becomes LF, as the browser's
  parser makes them, so a CRLF checkout's pages run too. The server reads a page into memory once (`_page_bytes`) and
  hashes, sends and compresses those very bytes, and its ETag is the file identity that held before and after the
  read, also for a 304; a page whose own file fails to open or read for a moment (an I/O error, no file
  descriptor left), comes back another length or meets a change of the file's identity answers 503 and leaves
  nothing cached, and so does a page over `_PAGE_MAX` (4 MiB), with a line on stderr (only a path with no file to
  read, none there, a folder or one the server may not read, goes the stdlib's way, for its 404 or a folder's
  redirect, and a page's compressed copy that fails to open gives way to the page itself);
  styles from its files and inline; requests, frames and images from the viewer alone (`data:` and `blob:`
  images too); no plugin, `<base>` or worker. So a script that another site or a proxy puts in a page does
  not run, unless the proxy names its hash in the policy it passes on, as the studio's door does for the one
  script it adds to a visitor's page (the visitor retry script, `studio/cloud/_frontdoor_proxy.py`). Its
  `frame-ancestors` is `'self'`, except on the atlas page (`/atlas.html`): KernelScope frames the
  atlas from its own origin (`studio/kernelscope/webui/atlaspane.js`), on loopback at another port, on a name
  `KSCOPE_ALLOWED_HOSTS` lists, or behind the studio's door on the viewer's own origin, so the atlas's list
  adds `http://<name>:*` and `https://<name>:*` for loopback and each name the viewer answers by its settings
  ("Host" below; an IPv6 address is left out, `[::1]` too, because Chromium refuses such a source expression,
  so KernelScope on `[::1]` frames the atlas only as `localhost`; nothing of the request goes in, so a 421,
  which carries no page policy at all, repeats nothing a request chose), and the atlas carries
  no `X-Frame-Options`, which cannot name a list. The studio's door relays the atlas with `frame-ancestors
  'self'` alone, so it hands nobody the owner's names. A page of another site gets a frame its browser refuses. To let a page on another name frame
  the atlas (KernelScope reached by a LAN name, say, or a tailnet name the viewer was not started with
  `--tailnet` for), list that name in `KSCOPE_ALLOWED_HOSTS`, a
  comma list, in the environment the viewer is started with, and start it again: for example
  `KSCOPE_ALLOWED_HOSTS=box.lan,box.example.net python3 viewer/serve.py`. The same setting lets that name's pages
  read the viewer's replies and send it requests ("Host" and "CORS" below). Behind a proxy that serves the viewer
  under a mount, the page's own `mount.js` keeps its absolute requests (`/api/...`, `/schemas/...`) under the
  mount, because the policy runs none of the proxy's fetch shim (the studio's door adds
  its own only to a page with no policy, or one that allows inline scripts). Pinned by
  `test_static_allow_list.py` and, in a browser, `test_atlas_embed_ui.py`.
- CORS: a viewer that is not public (`VIEWER_PUBLIC` off) answers a page on a name it serves with that
  page's own origin in `Access-Control-Allow-Origin`, and a page on any other name with none, so that
  page's browser keeps the reply from it. Every reply that names an origin, or could name one, carries
  `Vary: Origin`. The names it serves are
  loopback (`127.0.0.1`, `localhost`, `[::1]`), those that `KSCOPE_ALLOWED_HOSTS` lists, the comma
  list of names KernelScope's serve answers (`studio/kernelscope/src/lineinfo_split/serve/principal.py`),
  read the same way (`server/config.py:host_of`), and the full tailnet name `--tailnet` starts it for
  (`http.py:ThreadingServer.page_names`), which reaches only this computer. The address it listens on is
  not among them, though the Host check answers it: on the browser's network that address can be another
  device's, as when a tunnel brings a LAN viewer to a laptop on another network. So a KernelScope page on a
  LAN name or address needs that name in the viewer's environment too, and one on the tailnet name does
  not. A public viewer's data is public, so it answers every page
  with `*`. A preflight names only a page on a name the viewer serves. A reply carries at most one `Access-Control-Allow-Origin`, never with credentials. A
  preflight names only what the path takes (`GET, OPTIONS` or `POST, OPTIONS`, `Content-Type` only for
  a JSON body).
- Host: every request, on any viewer, public or not, is first checked for the name it was made for
  (`http.py:_host_answered`, in `Handler._dispatch` and `do_OPTIONS`). The viewer answers a `Host` that is an
  IP address (a browser sends one only when it was sent to that address itself), `localhost`, a name
  `KSCOPE_ALLOWED_HOSTS` lists, or a name the server is reached by (`http.py:_own_names`): the address it
  listens on (unless that is every address, `0.0.0.0`) and the full tailnet name it binds for. Nothing is
  derived from them: a short name (MagicDNS's first label) or this computer's own name is answered by whatever
  resolver the browser's network gives it, which a page of another site on that network can answer first, so
  such a name is answered only when listed. One trailing dot is ignored on a listed or own name (`box.lan.` is
  `box.lan`, in a request and in the list), but loopback is answered only as spelled: `localhost.` and
  `127.0.0.1.` get 421, because a browser may ask DNS for them (`config.py:name_answered`, KernelScope's rule too). A request with no `Host` (a tool) is answered too. Any other request, and one with two `Host` headers, gets 421 `host_not_allowed`, before a route
  runs or a body is read, and its connection closes; the reply never repeats the `Host`. A page of another site
  whose name was made to resolve to this computer asks with its own name, so it reaches nothing, though its
  browser would take the replies for that site's own. KernelScope's serve checks `Host` the same way
  (`serve/principal.py:foreign_request`). The studio's door relays a request with `Host`
  set to the viewer's own loopback address, so they are answered. To reach the viewer by a DNS name of your
  own, or through a reverse proxy that passes on the browser's Host, add that name to KSCOPE_ALLOWED_HOSTS in
  the environment the viewer is started with. Pinned by `test_viewer_cors.py`.
- POST from a page: a browser sends a form's POST to another site without asking first, so a viewer that
  is not public answers a POST whose `Origin` is a page on a name it does not serve with 403
  `origin_not_allowed`, before it reads the body, and runs nothing. A POST runs when it carries no
  `Origin` (a tool, not a browser), comes from the viewer's own origin (its `Origin` names the request's
  `Host`, which the Host check above has taken), came through a proxy that names itself (a `Forwarded` or
  `X-Forwarded-*` header: the studio's door, which judges the page itself), or comes from a page on a name
  the viewer serves. A page on another name can still send a GET, whose reply its browser keeps from it.
  Pinned by `test_viewer_cors.py`.
- The `/api` endpoints run nvdisasm and the engine on request input: 16-byte words, a 30 s budget
  per nvdisasm run, capped output. `assemble_lines`, and `assemble` with `offline: true`, run only the
  engine, never nvdisasm. Expose the server to other people only through the studio's door, or as a
  shared (`VIEWER_SHARED=1`) or public viewer.

## Boot and lifetime

- `App.__init__` loads the primary's assembler and schema (refusing a schema whose `arch`
  disagrees with `VIEWER_ARCH`), pins its modifier order, discovers sibling schemas, then builds
  each family's `State`. Coverage is not loaded at import or in `__init__` (its freshness check
  may hash the row cache); the warm loads it.
- `main`: bind (a taken port exits naming `--port N+1`), print `Serving on ...`, print the F2FP
  dark-index line if no index resolves, start `warm_manifest` and `warm-engines` (and `warm-public-tables` in public mode), handle SIGTERM
  by running the atexit hooks and exiting.
- `warm_manifest`: answers `/api/archs` and `/api/atlas_index?arch=<primary>` once (the page gives
  up on `/api/archs` at 12 s) and gzips the primary's schema into the cache `/schema.json` reads
  (`http.warm_schema_gz`, about 4.4 MiB for sm_120a) and builds the packed form the page asks for
  beside it (about 0.5 MiB; public mode's warm does the same for every arch), computes corpus stats, probes coverage,
  attestation and witnesses for every arch, sets `app.warm_done` (until then `/api/archs` reports
  `corpus_warming: true`), answers the first-visit questions again, then starts the packed
  helpers' extra channels.
- `warm-engines`: loads every sibling context unless `sibling_ctx_max` is below the sibling count
  (warming past the cap only evicts what it loaded), so the first `/api/cross_decode` does not
  pay 10-20 s. Grep the log for `boot warm:`. Tests: `test_viewer_warm_boot.py`,
  `test_first_visit.py`, `test_first_start.py`.
- nvdisasm: every run goes through `rsi_core.nvdisasm` (its store, slots and fork server); the App
  holds no nvdisasm process of its own.

## Caches

- Sibling contexts: `app.siblings` LRU; eviction calls `schema_decode.invalidate_schema`,
  `modcombo.invalidate` and drops the assembler entry.
- `/api/search`: TTL memo keyed on the parsed query (order-free); a hit adds `cached: true`.
- `/api/flag_compat`: per (schema, vk, bit); the page also caches per (arch, vk, bit).
- `/api/cross_decode`, `/api/modcombo_synth`: memoize verdicts only; a reply with an operational
  error (oracle down, timeout) is answered and never stored. `/api/suggest` caches per (arch,
  schema sha and object, text, k, control).
- Per-function disassembly: `app.disasm.func` LRU with single flight and a negative cache
  (`func_disasm_neg_ttl`).
- `schema_sha256` stamps are memoized on file identity (re-hashing a schema per keystroke is too
  slow).
- The coverage corpus's raw sha256 (`evidence.py:_rowcache_stale_reasons` with `verify_raw_sha`):
  a cache whose size differs from the record is stale without a hash. Otherwise a full hash that
  began at most a day ago (`_RAW_SHA_MEMO_MAX_AGE_S`) is served from a disk memo, an
  `rsi_core.identity.Store` in `rowcache-sha256/` under identity's root (`RSI_IDENTITY_DIR`,
  default `~/.cache/rsi_identity`, `off` turns it off), keyed by the cache's path and full stat
  (`rowcache_io.physical_sha256_stable`, `memo_max_age_s`). So a restart over unchanged corpora
  within a day of their last full hash hashes none of them, which took 143 s of the 172 s warm-up
  in batch 64. A verify trusts an entry only while its full hash is at most 24 hours old, and after
  that it hashes in full and refreshes the entry. Nothing schedules a hash: a viewer that stays up
  keeps its in-process verdict (`coverage_freshness`), as before this memo. An entry that is
  missing, malformed or over a day old, and any change of stat, mean a full hash, whose sha256 is
  compared with the record as before. A request that keeps nothing neither reads nor writes the
  memo, and a failed hash stores nothing.
- Atlas: one Inputs bundle per arch, keyed by schema sha and input identities; its documents
  live and leave with it.

## Memory

`server/memory.py` keeps the process and the engines it started under `memory_max`, when it is set.

- What grows with use is per arch. A request that names an arch loads its schema (a sibling
  context) and, for the atlas, its inputs and documents. An assemble, a decode or the Encoding lab
  starts the arch's `sass serve` engine, which holds its own parsed copy of the schema, and the lab
  builds its index (`modcombo.support_index`). Words route on the assembler's engine
  (`decode.py:route_on_assembler`), except on an arch whose `reserved_overrides.json` holds
  overrides, today sm_75 and sm_80. Overrides change `reserved_bits`, which the router ranks on, so
  on the assembler's copy 38 (sm_75) and 31 (sm_80) of a million bit-flipped corpus words route
  elsewhere, though none of a 2 million sample of real corpus words does (the build box, 2026-11-02). Those
  arches keep a second engine on a spill of the loaded schema. A spill also takes over when a
  loaded schema's file changes, so routing keeps answering for the schema in memory. The atlas warms the
  lab only for a page that opens it in place, which asks with `lab=1`; the KernelScope atlas pane
  never does, since its lab opens in a tab of its own.
- A loaded schema is its file's bytes (`tools/viewerstore.py`): the native library checks the
  file and indexes where each member and each variant starts and ends, Python parses a variant
  when a request reads it and keeps the last 2 MiB of variant JSON parsed, and the scans over every
  variant (`/api/isa_search`, one field of each variant) run in the library.
  The atlas holds `ptx_correlation` the same way. The lab's index reads every variant once, when it
  is built, with each value table of 256 values or more left in the file (`viewerstore.slim`). It
  keeps every carrier, so no query reads a variant to find its hits, and a query's reading of such
  a table is one scan of it in the library (`modcombo.TableCarrier`), which gives back only the
  values the query's tokens name. Every dict and list the store gives is read-only: a
  write raises TypeError naming `viewerstore.plain()`, which gives a mutable copy, and `copy`,
  `pickle` and `json` treat them as plain ones. A variant still held anywhere reads as that same
  object, so copies keep it shared. One known limit: a value nested inside a variant keeps its
  identity only while its variant is alive, so a caller that holds only the nested value, after
  the variant was evicted and read again, holds an equal object, not the same one, and a copy of a
  structure holding both does not share it. The legacy store never evicts; keeping nested identity
  would cost a pointer on every container or a walk per load. A file Python's `json` could read
  otherwise than the library (NaN or Infinity, a byte-order mark, a lone surrogate, nesting past 64 levels, a
  duplicate key, an int of more than 640 digits, bytes that are not UTF-8) loads through
  `json.loads` as the legacy store loads it, with one stderr line naming the file and the reason; it
  counts in `viewerstore.STATS` and fails a shadow-strict run.
- `memory.py` admits a file the native store holds with the `NATIVE_*_PER_BYTE` estimates
  (measured by `viewer/tools/memory_steps.py`, which reads `/proc` and so runs on Linux only: on sm_120a the schema costs 3.1 bytes per byte where
  the legacy store's costs 6.4; the atlas costs the same in both), a file that loads through Python
  and every load under `VIEWER_NATIVE_STORE=0` with the legacy store's `*_PER_BYTE` ones, and a load
  under a shadow mode, which holds both copies, with their sum. The lab's estimate is its index and
  eight cold queries at once (measured by `viewer/tools/lab_memory.py`, Linux only too: 0.5 bytes per byte on
  sm_120a and 0.7 on sm_89, where the legacy store's lab costs 17.1 and 19.2); a native index keeps
  2 to 4 MiB and grows no more once it is built. A native lab index is also admitted with the room
  its confirmed pages need (`NATIVE_LAB_PAGES`, 115 MiB, about the same for every arch): a page
  reads each hit's variant whole while it works on that hit, 75 to 99 MiB for the largest, and
  gives it back as it moves to the next. One request at a time holds a variant whole
  (`modcombo._WHOLE`), so pages at once need the room of one, on however many arches; they lose
  little by taking turns, because most of a page's work is this process's own Python (a turn also
  covers the hit's calls to its engine). That room stays reserved, once for the process, while
  any native lab index lives, so a page never grows the process past its admission.
- Every memo has a count bound (`test_viewer_memory.py` checks each), a per-arch one sized
  by `cache.py:PER_ARCH`.
- An arch is the unit. A request holds each arch it resolves (`memory.py:hold`, from
  `app.py:_arch_ctx`, through which every route reaches an arch) until `http.py:_guarded` returns,
  and the lab warm-up holds the arch it warms. Nothing a request holds is given back under it,
  neither by the ceiling nor by the sibling count bound (`sibling_ctx_max`), so a request never
  loses a context, an index or the schema file its engine reads. The count bound waits for a held
  sibling and trims again when the request ends, if it can take the sibling lock at once; when it
  cannot, the next request that resolves a sibling trims instead. The inline decode ops, which ship their variant, run on an engine
  of their own on an empty schema (`schema_decode.set_any_client_own`, set in `main`), not on the
  most recent schema's, so releasing a sibling never takes an engine from under one. A route that
  walks every arch (`/api/cross_decode`,
  the attest routes, the modifier witnesses) holds each one for its own step only, in a nested
  `memory.request`, so the bounds hold across the walk.
- Before a load or an engine start, room for it is made first, estimated from the arch's schema
  file's size: `memory.py:admitted` for a sibling context, the atlas inputs and the lab index, and
  `memory.py:engine_check`, which `sass_client` runs before it starts an engine. Room is made
  cheapest first: the memos (with the rw_synth tiers `artifact_io` keeps for the atlas), then the
  siblings no request holds, least recently used first (each
  with its engines, atlas inputs and lab index), then the primary's atlas inputs and lab index when
  no request holds the primary, then the idle engines. A load that still does not fit raises
  `memory.py:Refused`, which `_guarded` answers with `{"ok": false, "code": "memory_limit"}` and
  status 503, and nothing it would have loaded is loaded. `Refused` derives from `BaseException`, so
  the `except Exception` a route keeps for its own errors never turns it into an answer or a memo.
- A refusal names what holds the memory, so the person who reads it can tell whether waiting
  helps: the live engines by arch with their measured size, the siblings and the arches with
  Atlas data loaded, and which of them other requests are using now (`memory.py:_holding`).
- After a request (`memory.py:after_request`, at most once a second), a process found over the
  ceiling gives memory back in the same order. The primary's schema always stays. Each step drops
  only what is rebuilt from the same files on the next request, and a stopped engine replays its
  sessions (its modifier order) when it starts again, so every answer stays the same.
- An engine start runs under its engine's entry lock, and perhaps under the sibling lock, which
  another thread's room-making or sibling reload may be waiting for. So it never waits for the
  sibling lock, and it waits for room-making's lock for at most `memory.py:_ENGINE_ROOM_WAIT_S`
  (5 s): a thread making room usually finishes inside that, and the start then makes room itself,
  only trying the sibling lock and never releasing the sibling whose engine it starts. Past the
  wait, as when the room-making waits on this very engine, the start fits or is refused on what is
  in use then, and lets go of its locks, so such a cycle lasts at most the wait. Engine starts decide one at a time, and a load's last check and its reservation
  join them (`memory.py:_start_engine`, `make_room`), so the two never count the same room. An admitted engine's room stays reserved until its process holds it, for at most
  `memory.py:_ENGINE_LOAD_S`, and no longer once the start failed or the engine stopped, because
  `sass_client` tells the check when the start has ended. A start that fails or is refused leaves
  no schema spill behind (`schema_decode._spilled_client`).
- A ceiling has to hold the largest arch in use, with its decode and assembler engines. Set too
  low, the two engines stop each other on every request: on the largest arch, 100 decodes and
  assembles took 367 s under a ceiling 1 GiB too small, against 7 s with no ceiling.
- What the running requests load can still pass the ceiling for a moment, because an estimate can
  be short and a build can peak above what it keeps. So set a hosted viewer's hard cap (a systemd
  scope's `MemoryMax`, say) about 3 GiB above the ceiling: four users in full use at once peaked
  2.06 GiB over an 8 GiB ceiling.
- Under a ceiling, a serving viewer also gives back what nobody uses (`memory.py:release_idle`,
  run every 60 s by the `memory-idle-sweep` thread that `main` starts and its atexit hook stops):
  each sibling that no request holds and none has held for `idle_release_s` (10 minutes by
  default), with its engines, atlas inputs and lab index; the primary's atlas inputs and lab
  index on the same rule, except that a shared viewer (`VIEWER_SHARED=1`) keeps the primary's atlas
  inputs, so no visitor pays their rebuild after a quiet spell (2.84 s of CPU and 0.99 GiB of growth; keeping them costs about 0.6 to 1.0 GiB at rest), while a squeeze still drops them; and
  each `sass serve` engine that no request has used for as long
  (`sass_client.park_idle(idle_s=...)`, which leaves one mid-request alone and keeps its
  sessions). When anything went, it also empties the rw_synth tiers `artifact_io` keeps
  (`memory.py:_forget_synth_reads`): the atlas reads one per arch, the last two stay there, and
  they held 1.59 GB long after both arches were given back. If no
  request scope (`memory.request`) is open, it then runs one full collection
  (`memory.py:_collect_if_no_request`), because those tiers are held in cycles that no automatic
  collection frees while the viewer is idle, since only allocation starts one: it took 4.574 s for
  8,520,163 objects at load 24.67 and brought the viewer from 2,992,733 to 689,049 KiB. A request that opens its scope meanwhile waits at its start until the
  collection ends; work in no request scope (some routes, and a reply being written after its
  scope closed) does not wait there but stalls too, as the collection holds the interpreter while
  it runs. A collection put off because a request scope was open stays owed, and the next sweep
  with none open makes it up once; a sweep with nothing given back since the last collection runs
  none, and the pressure step never collects. Then the sweep hands the freed heap back to the system
  (`malloc_trim`). Without it, nothing
  went back until a load needed the room, so one person's arches stayed loaded against everyone
  else's. The primary keeps its schema and its smaller caches, such as its witness index,
  evidence and memos. Its atlas inputs and lab index are about 1.4 to 1.9 GB on sm_120a (an
  estimate from the per-byte sizes in `memory.py`), and the first Atlas or lab visit
  after a quiet spell builds them again: the atlas index takes about 5.5 s and the lab index
  about 10 s, cold.
- On a shared studio (`VIEWER_SHARED=1`) the same sweep also stops each corpus member's
  `corpus-index serve` helpers that no request has used for `idle_release_s`
  (`corpus.py:State.stop_idle` and `_PackedSearch.stop_idle`), and its answer and log line name
  each one, as `corpus-index sm_90a` (`source corpus-index sm_90a` for the source corpus). In one measurement the
  eight members' helpers held about 2.9 GiB of a viewer's 4.0 GiB at rest, and that memory is
  their own and anonymous (about 0.3 MiB of file pages each, from `smaps_rollup`, measured in
  2026-11), so only stopping them gives it back. They are other processes, so their stop
  empties no rw_synth tiers and asks for no collection. A stop is no death: it marks no
  `respawn_failed`, demotes nothing, and the next start is not held to the 60 s respawn limit and is
  checked against the manifest the member was admitted with. The sweep runs only under a
  `memory_max`, like every idle give-back. A request in flight keeps its helper, because each
  request counts itself in use under the member's lock before it reads a channel, and the sweep's
  check and stop are one step under that lock. The next use starts the helper again. Before any of
  it reads through a helper, `/api/search` starts those it may read, of the members its scope covers
  and of the source corpus, in the background (`corpus.py:State.wake`) and answers at once
  `{"ok": false, "starting": true, "error": <sentence>}` (`corpus.py:HELPER_STARTING`), which the
  page shows as a plain status line and asks again until the answer comes
  (`app/results.js:searchStartingRetryMs`). Every other read through a helper starts it and waits,
  within `packed_start_timeout`: `/api/kernel` (SASS, PTX, line and source maps), `/api/witness`'s
  runtime sample, and the source join that `/api/corpus_meta` may build once. `/api/corpus_names`
  reads only the kernel list in this process. Each start makes room first, cheapest first, for what
  the helpers held when they stopped (`memory.py:make_room`), because other loads may have taken the
  memory their stop gave back; it starts even when the room cannot be made, as a helper that never
  stopped would have held it. A restarted shared helper serves its socket from a new directory,
  because another viewer's sweep (`_sweep_stale_helper_sockets`) may be removing the old one, whose
  socket nobody answered while it was stopped; its point and extra channels attach to the new socket
  once it is up. A private viewer stops none.
- `max_connections` is a count cap set at the server's start.

## Corpus search backends

With `VIEWER_PUBLIC=1`, the viewer reads only the members listed in `CORPUS_INDEXES`. It skips discovery,
the `CORPUS_INDEX` fallback, source twins and raw cubin lookups. Each member's `meta.json` must say
`redistributable_filter: true` and `redistributable_keep_arr: false`. Public corpus results contain SASS,
kernel names and cubin basenames. The viewer omits directories and build paths, never reads source or PTX
from packed or loose auxiliary data, and refuses to fall back to `index.tsv`. A release member has no
build-host corpus stamp. It can join other members without a stamp on the same install.

The page lists each refused member and its reason. On `/api/archs`, `corpus_refusals` lists permanent
refusals alongside other members, while `corpus_degraded` lists members the server will retry. If every
member was permanently refused, `corpus_absent` is true and `corpus_error` lists all the reasons.

- An index member is a packed per-arch directory (`<root>/sm_*/meta.json` plus `kernels.jsonl`
  or `index.tsv`), built as [docs/corpus.md](../../../docs/corpus.md) describes. `CORPUS_INDEXES` federates members
  into one kernel-id space; a single `CORPUS_INDEX` is the older form.
- The Rust `corpus-index` helper serves a member: searches draw from a FIFO channel pool
  (`packed_search_helpers`), point operations (kernel, aux) get their own channel
  (`packed_point_helper`, one more resident process per member) so opening a kernel never queues
  behind a scan; `packed_shared_helper` lets channels share one process. A private viewer can also use
  ripgrep over a legacy `index.tsv`.
- A member whose helper dies is demoted (`corpus_degraded` in `/api/archs`) and retried in the
  background. A shared studio's idle stop is no death ("Memory"). Saturated packed search answers
  "retry shortly".
- Witness files are read from the arch's owning member: `witnesses.json` (single-arch member) or
  `witnesses.<arch>.json` (grouped); `_meta.arch` is required. The owning member's fingerprint
  (kernel mapping plus packed index and SASS hashes) gates kernel links: a mismatch drops the
  `[kid, addr]` links and keeps the row-cache encodings. `VIEWER_WITNESSES` is the explicit
  single-file override (global ids, works without a corpus).
- `/api/variant_sample` answers in this order: the witness index file, the runtime overlay
  (rows earlier live scans found, re-routed through the live schema before serving), a
  coverage-0 or unknown-key refusal, the negative-scan cache (`retry_after_s`), then a bounded
  live scan (one flight per (arch, vk), `sample_cubin_budget` cold cubins, `sample_deadline_s`,
  the only part holding a heavy slot; needs `VIEWER_CORPUS_ROOT`).
- The dependency filter (adjacent read-after-write) uses the scheduler's classifier
  (`analyze_deps.classify_cached`), with `$SASS_SCHED_DATA/learned_rw_v3.json` for exact register
  widths when present; without the scheduler the filter goes inert, never wrong.

## Kernel disassembly, one function at a time

The corpus index stores SASS text, not encodings. `/api/kernel` ships the raw 128-bit words as a
parallel `ic` array, recovered by disassembling the kernel's own function:
`nvdisasm -c -hex -fun <symbol index>` (`disasm.py:_disasm_function`). Whole-cubin disassembly
does not scale (a 100 MB libtorch chunk: 49.6 s and 3.2 GB of text); one function of it took
1.17 s and 36 MB. A shared studio (`VIEWER_SHARED=1`) runs no nvdisasm here: it reads the words from the
function's `.text` bytes (`disasm.py:_section_ic_words`), which give no label map. The corpus text writes a
branch target as a label, and the page matches a target written as a name only by that name (below; a hex target it
matches by address), so on a shared studio the kernel view cannot draw its branch edges, the block splits at branch
targets or the BSSY/BSYNC pairing, and liveness over that graph would be wrong. A kernel whose text names any
target in backticks (`` `(.L_x_1)` ``, or a call's `` `($k$helper)` ``, since a subroutine's name may be one only the
listing's label map resolves) therefore carries `search.py:KERNEL_LABELS_OFF` as its `off_note`, unless the label
store below holds its map. The page shows that sentence as plain text and keeps the "blocks + CFG" and "live
registers" layers off for that kernel
(`app/kernel.js:kernelVizFor`). A kernel past the 60,000-row transfer cap is the one exception to the sentence: its
view has no layer bar ("capped — analysis off") and draws neither layer. The "dependencies" layer follows program
order and stays on. A reply where some rows got no word is not cached there.

- `_parse_elf_function_symbols` reads the symtab and keys off the uniquely named `.text.<fn>`
  section, which is what `-fun` selects. Whole-cubin disassembly is only a fallback for an
  unresolved symbol, up to `whole_disasm_max_bytes`.
- nvcc packs nested device helpers and intrinsics into the kernel's `.text` section, so
  `_disasm_function_uncached` merges every symbol group in the output; otherwise `ic` stops at
  the first nested symbol.
- `-fun` numbers local labels from `.L_x_0` per function while the corpus text numbers them per
  cubin, and the page matches branch targets by name: `_corpus_label_names` respells them
  through the branch operands and drops what it cannot prove (BRX jump-table targets).
- A kernel with no encodings says so: `hasIc` false, the control gutter is omitted and its toggle
  shows `n/a`. Pinned by `test_viewer_func_disasm.py`.

## Kernel label store

The corpus is static, so the label map a private viewer gets from nvdisasm for each corpus kernel can be made once
and read by a shared studio, which then draws a kernel's branch edges, blocks and liveness without running nvdisasm.
`server/kernel_labels.py` holds the format, the read and the builder (`main`).

- **Format.** One SQLite file per corpus member, `kernel-labels.v1.sqlite`, beside the member's `kernels.jsonl`.
  Its `labels` table holds, per cubin and function, the map a private viewer's reply carries as `labels`
  (`_corpus_label_names`, already respelled into the corpus's names), keyed by the cubin's logical sha256 as the
  member's `cubin_digests.json` records it, with the sha256 of the kernel's corpus SASS rows. Its `meta` table
  names the format and the nvdisasm that made it. A kernel whose listing failed, or which is past the 60,000-row
  cap, has no row. The maps also depend on the viewer's own parse and respelling (`_parse_disasm_full`,
  `_corpus_label_names`), which the file does not record, so a change to either needs a new build.
- **Read.** On a shared studio only, `/api/kernel` looks its kernel up in the member's file: one read-only open and
  one indexed lookup per uncached reply, with no process started. It uses a row only when the member records the
  same cubin digest and the kernel's rows hash the same, so a changed cubin or corpus text is a miss, never a wrong
  map. A row gives the reply the private viewer's `labels`, and no `off_note` (an empty map means nvdisasm found no
  label either). A miss, or no file, keeps the reply described above, and so does a file it cannot read as the
  store. A query still running after 100,000 SQLite steps is stopped, so no file can hang a request. Without
  `VIEWER_SHARED` nothing reads the file. A file copied in while a viewer runs serves each kernel reply that viewer
  has not cached yet, and a restart serves it for all.
- **Build.** On a host that runs nvdisasm, with `VIEWER_SHARED` unset, `NVDISASM_CACHE=0`, a usable cubin root
  and every selected member loaded (the builder refuses otherwise, so it adds nothing to the shared nvdisasm store
  and never leaves a whole selected member out):
  `python3 viewer/serve.py --build-labels --out-dir DIR [--member NAME ...] [--ids FILE]
  [--stop-file PATH]`. It writes `DIR/<member folder name>/kernel-labels.v1.sqlite`. It refuses a DIR that would
  put any of those files inside a folder of any served member, and a `--member` that names no member or one that
  failed to load. It lists each kernel by the private viewer's own route (`_disasm_function_uncached`, one
  nvdisasm run), so a stored map is the private viewer's map, and it commits once per cubin, so a rerun into the
  same DIR goes on where a stop left it and lists again a cubin the corpus has changed since. A cubin stays open
  for the rerun when it could not be read, when it changed while it was listed, or when one of its kernels could
  not be read or its nvdisasm run failed. A kernel whose nvdisasm run fails every time is therefore counted as
  failed again after each rerun. The one nvdisasm failure that is final is a listing past the output cap
  (`func_disasm_max_output_bytes`): the private route gives no listing for it either, so it is counted as "gave no
  listing" and does not keep its cubin open. A cubin the member records no digest for, or whose bytes differ from it, gets no
  rows. If nvdisasm's file changes during the build, the builder stops without keeping that cubin's rows.
  `--ids` takes kernel ids, one per line, for a sample, which marks no cubin done. stdout gets one line per stored
  kernel (id, rows, labels, the map's bytes, wall seconds, the CPU seconds of its child processes, which are
  nvdisasm and, for a `.zst` cubin, the zstd command, and the builder's own CPU seconds). stderr ends with counts:
  the kernels selected, those stored, and those left out by reason. A build that stopped early did not reach the
  rest, which is the difference.
- **Installing a build.** Build into scratch space, with a memory cap, and write a sha256 manifest of the files.
  Then copy each member's file into that member's folder on the serving host, as the user the viewer runs as:
  under a temporary name first, checked against the manifest, then renamed into place, so that a viewer never
  reads half a file. A later corpus or nvdisasm needs a new build into a new folder (the builder refuses a file
  that another nvdisasm made) and a copy made the same way.

## Discovery: `--corpus auto`

`server/discover.py:discover`, called from `config.load`. Roots: `$VIEWER_DATA_ROOTS` (an
`os.pathsep` list that replaces the defaults; set but empty means none), else `DEFAULT_ROOTS`.
Under each root it counts corpus members, a scheduler bundle (`<root>` or `<root>/scheduler`
holding `tables_v10.json` or `tables_v8.json`, validated through `ArtifactBundle.validate`), and an
executable `<root>/bin/corpus-index`. The corpus comes from the root with the most members and the
bundle from the candidate covering the most arches (a tie keeps the earlier root); the helper
comes from the first root holding an executable one. A member needs its kernel list, not just
`meta.json`. It never overwrites a variable already set, even to
empty, and never emits `SASS_SCHED_ARCHES`. `main` exports what it found to its children.
Pinned by `test_viewer_data_discovery.py`.

## Checking a running viewer

`tools/verify_viewer_arches.py --url http://127.0.0.1:<port> [--arches A,B]` checks that the
server loaded a schema declaring each arch, renders real `(ic, sass)` pairs from that arch's row
cache (`--corpus-build-dir`, default `$CORPUS_BUILD_DIR`) through the live `/api/decode`, and runs
an arch-scoped corpus search that must return only that arch's kernels. It compares with
`rsi_core.sass_text.norm_sass`, counts PC-relative targets separately (a word has no address),
prints counts, never a percentage, and exits 0 only when every listed arch has schema, decode and
corpus search. Attestation, coverage and witnesses are reported, not required. Run it on the
viewer's own host, because it reads the schema file the viewer names. An arch with no row cache,
or a viewer started with `--reference-only`, which decodes nothing, gives PARTIAL.

`tools/audit_witness_endpoint.py --base-url http://127.0.0.1:<port> [--arches A,B]` sends every
variant key of each arch's schema to `/api/witness` and requires the witness found to decode back to
the same variant. It writes the misroutes to `--output-dir` and exits 1 when there is one. A full
arch is a few thousand requests.

`tools/export_static_viewer.py --url http://127.0.0.1:<port> --primary A [--arch B] --out PAGE.html`
bakes a running viewer into one self-contained HTML file: the real `index.html`, `app.js` and its
modules (inlined through an import map, so `node` must be on PATH), and a snapshot of every GET the
page makes, replayed through a `fetch` shim. Browse, variant detail, the encoding view, the modifier
catalog, search by mnemonic, the attestation and the atlas work offline. Decode of a new word,
assemble, nvdisasm, corpus search and witness sampling need a server and say so in the page.
`--expect-sha A=SHA256` refuses to write a page whose schema is not those bytes, and
`--attest-file A=PATH` adds the attestation's gold check to the page's banner only when the
attestation names the served schema. The page also carries the measured latency of each arch from
`measured/data/isa/<arch>/latency.jsonl.gz` (`--latency-root`). The tool fails when the page passes
`--max-bytes` (16 MB by default).
