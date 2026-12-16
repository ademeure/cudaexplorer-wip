"use strict";
// bootreplies.js — window.KBootReplies: the visitor preview's page answers the first read of each of its boot's
// requests from replies its HTML carries, with no round trip (lane PAGE-LOAD-GB).
//
// A visitor's page asks the door for about thirty reads before its panes are ready, and on the SASS pane's path they
// come one round trip after another (the kernel list, the kernel, its patches, the patched rows, their pipes and
// columns). The door answers every visitor the same recorded replies, so the preview builder writes them into the
// page itself (studio/cloud/preview_build.py with_boot_replies): one <script type="application/json"
// id="ks-boot-replies"> just before </body>, never run. A far visitor's SASS rows then paint about 1.2 s sooner
// (2026-12-07, kit/pl_inline.py).
//
// The rule: only on a page the builder stamped (data-kg-preview="1"), only GET and POST reads of this origin whose
// method, path with query and JSON body (less the door's volatile keys, door_preview.VOLATILE) match a carried reply,
// each reply once, and only in the page's first 30 s. A read that comes before the block is parsed (the body's pack
// runs before the parser reaches it) waits until the parser is done (readyState "interactive"), which the pack's
// run holds up anyway. After any request that could write (a POST that is not one of the builder's reads,
// preview_build.py POST_READS, or a method other than GET, POST, HEAD and OPTIONS), it answers nothing more, so a visitor's own
// build is never answered with the snapshot's state. index.html loads it right after kssession.js and kboxlink.js,
// so every net after them (readshare.js, knet.js, preview.js, line.js) sees its answers as replies.
(function () {
  const stamped = document.documentElement.getAttribute("data-kg-preview") === "1";
  const network = window.fetch;
  const until = performance.now() + 30000;
  let table = null;                 // "METHOD path body" -> reply, once the block is parsed
  let volatile = new Set();
  let reads = {};                   // POST op -> null (any body) or the only keys its body may have
  let open = stamped;
  let answered = 0;

  // JSON with its object keys sorted, so two bodies that differ only in key order are one key, as the door's are
  const canonical = (v) => Array.isArray(v) ? "[" + v.map(canonical).join(",") + "]"
    : v && typeof v === "object"
      ? "{" + Object.keys(v).sort().map((k) => JSON.stringify(k) + ":" + canonical(v[k])).join(",") + "}"
      : JSON.stringify(v);
  const bodyKey = (body) => {
    if (body == null) return "";
    const kept = {};
    for (const k of Object.keys(body)) if (!volatile.has(k)) kept[k] = body[k];
    return canonical(kept);
  };

  function readBlock() {
    table = new Map();
    const el = document.getElementById("ks-boot-replies");
    if (!el) return;
    let doc = null;
    try { doc = JSON.parse(el.textContent); } catch (e) { return; }
    el.remove();                    // read once; its text is no longer needed
    if (!doc || !Array.isArray(doc.replies)) return;
    volatile = new Set(Array.isArray(doc.volatile) ? doc.volatile : []);
    reads = doc.reads && typeof doc.reads === "object" ? doc.reads : {};
    for (const r of doc.replies) table.set(`${r.method} ${r.path} ${bodyKey(r.body)}`, r);
  }
  // the parser is done with the page, so the block, its last element, is there (before module scripts run)
  const parsed = new Promise((resolve) => {
    const done = () => {
      if (document.readyState === "loading") return;
      document.removeEventListener("readystatechange", done);
      resolve();
    };
    document.addEventListener("readystatechange", done);
    done();
  });
  // Whether a POST is one of the reads the builder takes (POST_READS), so it changes nothing the block says.
  function isRead(path, body) {
    const op = path.split("?", 1)[0].split("/api/").pop();
    if (!Object.prototype.hasOwnProperty.call(reads, op)) return false;
    const keys = reads[op];
    return keys === null || Object.keys(body).every((k) => volatile.has(k) || keys.includes(k));
  }

  // The request this call makes, as the block keys it, or null for one it never answers.
  function keyOf(input, init) {
    if (typeof input !== "string" && !(input instanceof URL)) return null;    // a Request object goes out as is
    const method = String((init && init.method) || "GET").toUpperCase();
    let url;
    try { url = new URL(String(input), location.href); } catch (e) { return null; }
    if (url.origin !== location.origin) return null;
    if (method === "GET") return { method, write: false, key: `GET ${url.pathname}${url.search} ` };
    if (method === "HEAD" || method === "OPTIONS") return null;
    if (method !== "POST") return { method, write: true, key: null };
    let body = null;
    try { body = typeof init.body === "string" ? JSON.parse(init.body) : null; } catch (e) { body = null; }
    if (!body || typeof body !== "object" || Array.isArray(body)) return { method, write: true, key: null };
    return { method, write: true, body, path: `${url.pathname}${url.search}` };
  }

  // A carried reply as the network's would be: its body is read only when asked for, and an abort before then fails
  // that read (AbortError), as it fails a body still on its way.
  function respond(r, signal) {
    const bytes = new TextEncoder().encode(r.text);
    const body = new ReadableStream({
      pull(c) {
        if (signal && signal.aborted) c.error(signal.reason || new DOMException("aborted", "AbortError"));
        else { c.enqueue(bytes); c.close(); }
      },
    }, { highWaterMark: 0 });
    return new Response(body, { status: r.status, headers: r.headers });
  }

  function answer(req, input, init) {
    const signal = init && init.signal;
    if (performance.now() >= until) open = false;
    if (!open || (signal && signal.aborted)) return network.call(window, input, init);    // it rejects an abort
    if (!table) readBlock();
    const key = req.key !== undefined && req.key !== null ? req.key
      : req.body ? `POST ${req.path} ${bodyKey(req.body)}` : null;
    const r = key ? table.get(key) : undefined;
    if (!r) {
      // a request that may change what the carried replies say ends the answers
      if (req.write && !(req.body && isRead(req.path, req.body))) open = false;
      return network.call(window, input, init);
    }
    table.delete(key);
    answered++;
    return Promise.resolve(respond(r, signal));
  }

  // A read sent before the parser reaches the block waits for it, and goes on at once if aborted or past the window.
  function afterParse(req, input, init) {
    const signal = init && init.signal;
    if (signal && signal.aborted) return answer(req, input, init);
    return new Promise((resolve) => {
      let done = false;
      const go = () => {
        if (done) return;
        done = true;
        if (signal) signal.removeEventListener("abort", go);
        clearTimeout(timer);
        resolve(answer(req, input, init));
      };
      const timer = setTimeout(go, Math.max(0, until - performance.now()));
      if (signal) signal.addEventListener("abort", go, { once: true });
      parsed.then(go);
    });
  }

  if (stamped) {
    window.fetch = function (input, init) {
      if (open && performance.now() >= until) open = false;
      if (!open && table) table.clear();          // the replies no read will take
      const req = open ? keyOf(input, init) : null;
      if (!req) return network.call(window, input, init);
      if (table || document.readyState !== "loading") return answer(req, input, init);
      return afterParse(req, input, init);
    };
  }
  window.KBootReplies = { answered: () => answered };
})();
