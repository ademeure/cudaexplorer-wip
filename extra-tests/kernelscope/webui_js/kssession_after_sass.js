"use strict";
// A read off the SASS listing's path (launch_spec, a sass_textedit dump, power_get, profile_get, readback_preview)
// waits for the page's first listing (app_sass.js SassFirst), so on a cold serve it cannot hold one of the browser's
// six connections while the listing's own asks wait for one. A press, a write, a page with no listing and the caller's
// abort never wait.
const assert = require("assert"), path = require("path");
const KSession = require(path.join(__dirname, "../../../studio/kernelscope/webui/kssession.js"));

const OK = () => ({ status: 200, headers: { get: () => null }, json: async () => ({ ok: true }), clone: () => OK() });

// first: the page's first-listing signal as app_sass.js makes it, or null for a page with no listing
function page(first) {
  const sent = [];
  const win = {
    fetch: async (input) => { sent.push(String(input).replace(/^.*api\//, "")); return OK(); },
    location: { href: "http://door.test/lineinfo/index.html", reload() {} },
    document: { addEventListener() {}, removeEventListener() {} },
    indexedDB: { open() { throw new Error("no storage in this check"); } },
  };
  if (first) win.SassFirst = first;
  KSession.install(win);
  return { win, sent };
}
function firstListing() {
  let done = false;
  const waiting = [];
  return { open() { done = true; waiting.splice(0).forEach((go) => go()); }, done: () => done,
           wait: () => (done ? Promise.resolve() : new Promise((go) => waiting.push(go))) };
}
const ask = (win, op, body, init = {}) => win.fetch("api/" + op, Object.assign({ method: "POST", headers: {},
                                                                                  body: JSON.stringify(body) }, init));
const tick = () => new Promise((go) => setTimeout(go, 30));

const OFF_PATH = [["launch_spec", { name: "k" }], ["launch_spec", { name: "k", function: "f", req_id: "ui_1" }],
                  ["sass_textedit", { name: "k", function: "f", dump_only: true, base: true }],
                  ["sass_textedit", { name: "k", function: "f", text: "NOP", base_sha256: "0", vsass: { dry_run: true } }],
                  ["power_get", { run_id: "r1", side: "a", round: 0 }], ["profile_get", { run_id: "r1" }],
                  ["readback_preview", { name: "k", function: "f" }]];

(async () => {
  // each read off the listing's path waits for the first listing, then goes
  {
    const first = firstListing(), t = page(first);
    const replies = OFF_PATH.map(([op, body]) => ask(t.win, op, body));
    await tick();
    assert.deepStrictEqual(t.sent, []);
    first.open();
    await Promise.all(replies);
    assert.deepStrictEqual(t.sent.sort(), OFF_PATH.map(([op]) => op).sort());
  }
  // the listing's own asks go at once
  {
    const t = page(firstListing());
    await Promise.all([["sass_pipe", { arch: "sm_120a" }], ["sass_pane", { name: "k" }],
                       ["sass_pipes", { arch: "sm_120a", ops: ["NOP"] }], ["profile_source", { name: "k" }],
                       ["status", {}]].map(([op, body]) => ask(t.win, op, body)));
    assert.strictEqual(t.sent.length, 5);
  }
  // a press, a write and an edit go at once
  {
    const t = page(firstListing());
    await Promise.all([ask(t.win, "launch_spec", { name: "k", build: { unroll: "4" }, req_id: "ui_2" }),
                       ask(t.win, "sass_textedit", { name: "k", function: "f", edits: [] }),
                       ask(t.win, "power_get", { run_id: "r1", cancel_id: "c1" })]);
    assert.deepStrictEqual(t.sent.sort(), ["launch_spec", "power_get", "sass_textedit"]);
  }
  // on a page with no listing, or after the first one, nothing waits
  {
    const none = page(null);
    await ask(none.win, "launch_spec", { name: "k" });
    assert.deepStrictEqual(none.sent, ["launch_spec"]);
    const first = firstListing(), t = page(first);
    first.open();
    await ask(t.win, "profile_get", { run_id: "r1" });
    assert.deepStrictEqual(t.sent, ["profile_get"]);
  }
  // the caller's abort ends the wait
  {
    const t = page(firstListing()), ac = new AbortController();
    const reply = ask(t.win, "readback_preview", { name: "k" }, { signal: ac.signal });
    await tick();
    assert.deepStrictEqual(t.sent, []);
    ac.abort();
    await reply;
    assert.deepStrictEqual(t.sent, ["readback_preview"]);
  }
})().catch((e) => { console.error(e); process.exit(1); });
