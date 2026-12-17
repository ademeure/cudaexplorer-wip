"use strict";
// browserkernel.js — window.KBrowserKernel: the kernel that lives only in this page (docs/VISITOR_PREVIEW.md
// "Compile only"). A visitor's compile-only build (preview.js KPreview.builds) and an opened share link show a view
// (src/lineinfo_split/artifact_view.py view_of: the files, the split's parts, and each function's rows, attribution
// and flow) that no serve keeps. The page loads it under one reserved subject, NAME, which the serve's name check
// refuses (names.py RESERVED_NAMES), so any request that names it can only be about this page's kernel: this file
// answers each one here, quietly, and none leaves the page. A view is never remembered as the person's last kernel,
// and the URL keeps naming the kernel the person came from.
//
// The API, for the compile-only preview and for the share view:
//   NAME, FILE, MAIN           the reserved subject, its file, and the one file a guest build compiles (its compiler
//                              messages name it: serve/guest_build.py MAIN)
//   show(view, opts)           paint `view` as the kernel on screen -> a promise of whether it painted. opts:
//                                subject   the kernel or link the view's source is kept under (keepSource), by
//                                          default the last kernel the page loaded before it
//                                label     the name the breadcrumb shows for it (label()), by default the one
//                                          given before, else its subject
//                                source    a text to put in the editor as an unbuilt edit over the view's own
//                                editable  whether the editor takes edits (a visitor's compile-only page: true)
//                                strip     a line shown above the source, as text, or a node; null shows none, and
//                                          none given keeps the one shown (a visitor's build of a link keeps its strip)
//                                navigation  the KSubject navigation the view belongs to, when its caller began one
//                                          before an await (share.js): a newer one takes the screen and the view
//                                          paints nothing. By default one begins here.
//   strip(line)                the same line on its own (share.js: a link that is gone), until the next kernel loads
//   active()                   whether the kernel on screen is this one (app_load.js loadedFile)
//   editable()                 whether its editor takes edits (show's `editable`)
//   compile(source, split, arch, pick, stillHere, opts)  POST api/guest_build -> a promise of {status, reply}; `arch`
//                              one of GUEST_ARCHES, or null for the serve's own; `pick` the compiler and CUDA release,
//                              {compiler, cuda}, or null for auto on the pinned release; `stillHere()` false ends
//                              a retry's wait with the refusal; `opts` {unroll, share, label}, as compile says
//   GUEST_ARCHES               the arches a guest build may name
//   status()                   POST api/guest_status -> a promise of {starting, loading}: whether the compiler is
//                              starting after an update, and the arches whose scheduler loads for a build, which a
//                              build waits for
//   keepSource(text), storedSource(subject)   the visitor's source, kept in this tab per subject (sessionStorage,
//                              since every visitor of a browser is the same one to personstore.js), never on the
//                              server
//   putEdit(text)              write `text` into the editor's main file as an unbuilt edit, if it differs
//   NO_PTX                     what the PTX pane says on such a kernel
// index.html loads it after preview.js and line.js, so its net is outside theirs and a read of this kernel never
// reaches them.
(function () {
  const NAME = "in_browser", FILE = NAME + ".json", MAIN = "kernel.cu";
  const NO_PTX = "Not part of a compile-only build";
  const SOURCE_KEY = "ks:guest-source:";
  let canEdit = false, subject = null, lastOther = null, lastReady = null, stripEl = null, label = null;
  // An older release kept the source in localStorage, where the next visitor in this browser could read it (keepSource)
  try {
    if (!window.PersonStore || PersonStore.mine()) {
      for (const key of Object.keys(localStorage)) if (key.startsWith(SOURCE_KEY)) localStorage.removeItem(key);
    }
  } catch (e) { /* no storage: nothing was kept */ }

  const stem = (file) => String(file || "").replace(/\.json$/, "");
  // The last kernel the page loaded that is not this one: a view's source is kept under it, unless the view's show
  // named a subject of its own. On a compile-only page each time another kernel comes on screen, it gets back, as an
  // unbuilt edit, the source the visitor kept for it.
  document.addEventListener("kscope:subject", (e) => {
    const d = (e && e.detail) || {};
    if (d.phase !== "ready" || !d.file || d.file === lastReady) return;
    lastReady = d.file;
    if (d.file === FILE) return;
    lastOther = stem(d.file);
    subject = label = null;              // a later build is of this kernel, not of a link left behind
    paintStrip(null);
    document.querySelector(`#kernel option[value="${FILE}"]`)?.remove();
    if (!(window.KPreview && KPreview.builds && KPreview.builds())) return;
    const kept = storedSource(lastOther);
    if (kept === null || !window.SrcView) return;
    // the kept text replaces the file's once Monaco is ready, so the Source pane's early view (srcearly.js), which
    // shows the file's, steps aside until then rather than change under the visitor
    if (window.SrcEarly) SrcEarly.stayAway();
    SrcView.onReady(() => setTimeout(() => putEdit(kept), 0));
  });

  // ------------------------------------------------------------------ the net
  // The keys a request names a kernel by (serve/lanes.py _lane_keys_for reads the same ones, and a URL's query too).
  const NAMING = ["name", "file", "a", "b", "artifact", "candidate", "reference", "kernel", "subject"];
  // the kernel, its file, and the name its editor builds as (liveedit.js names a kernel's working copy <name>_live)
  const isThis = (v) => v === NAME || v === FILE || v === NAME + "_live";
  function namesThis(input, init) {
    const K = window.KSession;
    const isRequest = !!(K && K.isRequest(input));
    const url = new URL(isRequest ? input.url : typeof input === "string" ? input
      : String((input && input.href) || input), location.href);
    if (/(?:^|\/)data\/in_browser(?:\.|\/|$)/.test(url.pathname)) return true;
    for (const k of NAMING) if (isThis(url.searchParams.get(k))) return true;
    const text = init && typeof init.body === "string" ? init.body : "";
    if (!text || text.indexOf(NAME) < 0) return false;        // a body naming none is not parsed
    let body = null;
    try { body = JSON.parse(text); } catch (e) { return false; }
    return !!body && typeof body === "object" && NAMING.some((k) => isThis(body[k]));
  }
  // A visitor's page answers as the door does for a read it does not hold (preview.js), so its panes say the quiet
  // line; any other page in words of its own.
  function quietReply() {
    const preview = window.Panes && Panes.preview && Panes.preview() && window.KPreview;
    const body = preview ? { ok: false, code: "preview_sign_in", error: KPreview.QUIET }
      : { ok: false, code: "browser_only", error: "Not part of a view that lives in this browser." };
    return new Response(JSON.stringify(body), { status: preview ? 401 : 404,
                                                headers: { "Content-Type": "application/json" } });
  }
  (function installNet() {
    if (typeof window === "undefined" || typeof window.fetch !== "function") return;
    const handle = (inner, input, init) => {
      let mine = false;
      try { mine = namesThis(input, init); } catch (e) { mine = false; }
      return mine ? Promise.resolve(quietReply()) : inner(input, init);
    };
    if (window.KNet && typeof window.KNet.use === "function") {
      window.KNet.use("browserkernel", handle);
      return;
    }
    const inner = window.fetch.bind(window);
    window.fetch = (input, init) => handle(inner, input, init);
  })();

  // ------------------------------------------------------------------ showing a view
  function paintStrip(strip) {
    if (strip == null) { if (stripEl) stripEl.hidden = true; return; }
    if (!stripEl) {
      stripEl = document.createElement("div");
      stripEl.id = "ksBrowserStrip";
      stripEl.className = "ks-browser-strip";
      stripEl.setAttribute("role", "note");
      // under the Source pane's header, above its file tabs
      const pane = document.getElementById("srcPane"), tabs = document.getElementById("origTabs");
      if (pane && tabs && tabs.parentNode === pane) tabs.before(stripEl);
      else (pane || document.body).prepend(stripEl);
    }
    stripEl.hidden = false;
    stripEl.textContent = "";
    if (strip instanceof Node) stripEl.appendChild(strip); else stripEl.textContent = String(strip);
  }
  async function show(view, opts) {
    opts = opts || {};
    subject = opts.subject || subject || lastOther;
    label = opts.label || label || subject;
    canEdit = !!opts.editable;
    // the hash keeps the kernel the person came from (reflect off), so a reload opens that one again
    const navigation = opts.navigation || (window.KSubject ? KSubject.acceptHash(location.hash, true) : undefined);
    const painted = await loadKernel(FILE, view, { navigation, browserOnly: true });
    if (!painted) return false;
    if (opts.strip !== undefined) paintStrip(opts.strip);
    if (typeof opts.source === "string") putEdit(opts.source);
    return true;
  }
  function putEdit(text) {
    const key = window.LiveEdit && LiveEdit.mainDocKey ? LiveEdit.mainDocKey() : null;
    const now = key && window.SrcView ? SrcView.textOf(key) : null;
    if (now == null || typeof text !== "string" || now === text) return false;
    return SrcView.writeIf(key, { text: now }, text).ok;
  }

  // ------------------------------------------------------------------ the guest build
  // the arches a guest build may name (serve/guest_build.py GUEST_ARCHES, which refuses any other)
  const GUEST_ARCHES = ["sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_107a", "sm_120a"];
  // A build the preview's compiler could not start for this moment, while the template it starts from still stops,
  // is refused with a Retry-After (serve/guests.py START_RETRY_S, START_RETRY_CODES), and is sent again after it, at
  // most GUEST_RETRIES times, so the visitor sees a slower build rather than that moment's refusal. Each try counts
  // among the network's builds at the door, so a refusal without Retry-After is shown at once, and a build whose
  // visitor has left its kernel during the wait (compile's `stillHere`) is not sent again.
  const GUEST_RETRIES = 1, GUEST_RETRY_MAX_S = 30;
  function retryAfter(res, reply) {
    const said = res.headers.get("Retry-After");
    if (res.status !== 503 || !reply || reply.code !== "guest_serve_unavailable" || said === null) return null;
    const s = Number(said);
    return Number.isFinite(s) && s >= 0 ? Math.min(s, GUEST_RETRY_MAX_S) : null;
  }

  // `arch` null builds for the serve's own arch, as a body naming none does. `pick`, {compiler, cuda} or null, names the
  // first compile's compiler and CUDA release; a part that is null (auto, the pinned release) is left out of the body.
  // `stillHere`, when given, says whether the build is still wanted after a wait; when it is not, the refusal stands.
  // `opts`: {unroll} names the forced-unroll mode of this build (serve/guest_build.py _unrolled), none when null;
  // {share: true, label} also stores a 7-day public share link on the people front when shares are enabled.
  async function compile(source, split, arch, pick, stillHere, opts) {
    const body = arch ? { source, split, arch } : { source, split };
    if (pick && pick.compiler) body.compiler = pick.compiler;
    if (pick && pick.cuda) body.cuda = pick.cuda;
    if (opts && opts.unroll) body.unroll = opts.unroll;
    if (opts && opts.share) {
      body.share = true;
      if (opts.label) body.label = opts.label;
    }
    for (let tried = 0; ; tried++) {
      let res = null, reply = null;
      try {
        res = await fetch("api/guest_build", { method: "POST", headers: { "Content-Type": "application/json" },
                                               body: JSON.stringify(body) });
        reply = await res.json();
      } catch (e) {
        return { status: res ? res.status : 0, reply: { ok: false, stage: "unreachable",
                                                        error: "The preview's compiler did not answer." } };
      }
      const answer = { status: res.status, reply: reply && typeof reply === "object" ? reply : { ok: false } };
      const wait = tried < GUEST_RETRIES ? retryAfter(res, reply) : null;
      if (wait === null) return answer;
      await new Promise((done) => setTimeout(done, wait * 1000));
      if (stillHere && !stillHere()) return answer;
    }
  }

  // Whether the preview's compiler is starting after an update, which a build that must start it waits for, at most
  // 60 s (serve/guests.py STATUS, GuestServe.starting), and the arches whose scheduler loads for a build of inline SASS
  // for another arch (GuestServe.loading), and the CUDA releases a guest build may pick as the serve has them now
  // (guest_build.cuda_releases_now, null until it has read them), which the page's snapshot holds only as the build
  // box had them; none of these when the ask fails.
  async function status() {
    try {
      const res = await fetch("api/guest_status", { method: "POST", headers: { "Content-Type": "application/json" },
                                                    body: "{}" });
      const reply = await res.json();
      return { starting: !!(reply && reply.starting === true),
               loading: reply && Array.isArray(reply.loading) ? reply.loading : [],
               releases: reply && reply.cuda_releases && typeof reply.cuda_releases === "object"
                 ? reply.cuda_releases : null };
    } catch (e) {
      return { starting: false, loading: [], releases: null };
    }
  }

  // ------------------------------------------------------------------ the visitor's source, kept in this browser
  // Each edit is kept at once, under the kernel it was made in, so a visitor who opens another kernel right after an
  // edit loses none of it. It is kept for this tab alone: personstore.js takes the storage over for a person, but
  // every visitor is the same one to it, so the next visitor in this browser would read what localStorage kept.
  const guestSubject = () => subject || lastOther;
  function keepSource(text) {
    const at = guestSubject();
    if (!at || typeof text !== "string" || (window.PersonStore && !PersonStore.mine())) return;
    try { sessionStorage.setItem(SOURCE_KEY + at, text); } catch (e) { /* no storage: nothing is kept */ }
  }
  function storedSource(at) {
    try { return sessionStorage.getItem(SOURCE_KEY + (at || guestSubject())); } catch (e) { return null; }
  }

  window.KBrowserKernel = { NAME, FILE, MAIN, NO_PTX, GUEST_ARCHES, show, strip: paintStrip, putEdit, compile, status,
                            keepSource, storedSource, active: () => loadedFile === FILE, editable: () => canEdit,
                            subject: guestSubject, label: () => label };
})();
