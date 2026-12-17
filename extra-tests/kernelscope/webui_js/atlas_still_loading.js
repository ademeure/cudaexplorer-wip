"use strict";
// The ISA Atlas pane tells a slow atlas from an older viewer: a viewer that says it is busy (a 429, or a 503 that says
// when to come again, as the door's "busy with other visitors" does) is there, and the pane keeps waiting; a page the
// pane can read is an older viewer only when it mounts the atlas with no bridge.
const assert = require("assert"), path = require("path");
const P = require(path.join(__dirname, "../../../studio/kernelscope/webui/atlaspane.js"));

const said = (h) => ({ get: (k) => h[k] || null });
assert.deepStrictEqual(P.probeVerdict({ ok: false, status: 503, type: "basic", headers: said({ "Retry-After": "5" }) }),
                       { down: false, busy: true });
assert.deepStrictEqual(P.probeVerdict({ ok: false, status: 429, type: "basic", headers: said({}) }),
                       { down: false, busy: true });
assert.deepStrictEqual(P.probeVerdict({ ok: false, status: 503, type: "basic", headers: said({}) }),
                       { down: true, words: "did not answer (HTTP 503)" });                    // a proxy's own 503
assert.deepStrictEqual(P.probeVerdict({ ok: false, status: 404, type: "basic" }),
                       { down: true, words: "did not serve its atlas page (HTTP 404)" });

assert.strictEqual(P.pageVerdict("<script type=module>import { startEmbed } from './atlas_embed.js';</script>"), "bridge");
assert.strictEqual(P.pageVerdict("<!-- talking sass-isa/atlas-embed@1 --> mountAtlas"), "bridge");
assert.strictEqual(P.pageVerdict("<script type=module>import { mountAtlas } from './atlas.js';</script>"), "old");
assert.strictEqual(P.pageVerdict("<form action=/login>Sign in</form>"), "other");          // a sign-in page is no atlas
assert.strictEqual(P.pageVerdict(null), "other");
