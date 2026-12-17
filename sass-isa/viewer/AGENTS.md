# ISA Viewer

## What it is

The web app over the schemas: a standard-library Python HTTP server (`serve.py`, then `server/`) and a
plain JavaScript page (`app.js` and `app/*.js`, the atlas `atlas.js` and `atlas/*.js`). One process
browses, decodes, assembles, explains and searches every arch's ISA. [README.md](README.md) says how to
run and check it. Below, `tools/` and `schemas/` are in `sass-isa/`, and every other path is in `viewer/`.

## Commands

- **Run a scratch viewer.** `uv run local.py --viewer --viewer-port <free port>` from the repository root.
  Port 8765 may be someone else's viewer, so never point tests or tools at it unless you started it. Keep a
  scratch viewer on `127.0.0.1`.
- **Test a server or route change.** `uv run tests/unit.py`, then `uv run tests/extra.py` for the rest.
- **Test a page change.** `uv run tests/viewer.py` against a running scratch viewer, and the page's
  `js_*.mjs` logic tests with `node`.

## Rules

- Never add a decoder or renderer in JS or Python, because the Rust engine is the only one.
- **Everything names its arch**: every API call, cache, asset and deep link. A per-arch asset is exactly
  `schemas/<arch>/<name>`, with no search order, primary default or sibling fallback.
- **Serve only bound evidence.** Serve variant-keyed evidence, and turn on a capability in `/api/archs`, only
  while its artifact is present, fresh and bound to the served schema sha256. Otherwise suppress it with a
  reason. Variant keys belong to one schema generation, so never hardcode one, and key a cache on the schema's
  sha.
- Write a JS function that the tests extract as plain `function name(...) {...}`, because the extractor
  (`_extract_app_fn.mjs`) matches braces naively and truncates other forms silently.
- A change to `elapsed.js`, `inline_copy.js`, `tooltips.js`, `vreg_names.js` or `atlas_embed.js` is a
  KernelScope change too, because KernelScope links or speaks to them.

## Docs

- [docs/SERVER.md](docs/SERVER.md) and [docs/FRONTEND.md](docs/FRONTEND.md): the server and the page.
- [docs/PAGES.md](docs/PAGES.md) and [docs/EVIDENCE.md](docs/EVIDENCE.md): each page, and the evidence rules.
