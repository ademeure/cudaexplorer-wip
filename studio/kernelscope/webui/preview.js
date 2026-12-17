"use strict";
// preview.js — window.KPreview: the page a visitor with no account sees (docs/VISITOR_PREVIEW.md). The door shows a
// visitor the default kernel from a recorded snapshot: it answers the reads the snapshot holds and refuses every other
// request with 401 {code: "preview_sign_in"}. It stamps the shell (<html data-kg-preview="1">) and its status says
// `preview: true`; Panes.preview() is the page's one test of either.
// No serve stands behind a visitor, so in preview this file keeps the page from asking anything that would act:
//   * the net: a request that is not a GET and not one of the reads in READ_FORMS never leaves the page. It gets the
//     door's own 401 here, and when a visitor's press sent it, the sign-in dialog opens. A say (SAYS) never leaves it
//     either, and gets the answer of a serve that noted nothing;
//   * the dialog (ask): what this page is, and the door's Sign in and Register pages;
//   * the marker: "Preview" in the top bar with the same two links;
//   * the quiet line a pane shows for a read the door refused (refused, quietHtml);
//   * a preview the browser restores from its back-forward cache loads again, so the door sees it (pageshow).
// The modules that poll ask Panes.preview() themselves and stay still. Outside preview nothing here acts: the net
// passes every request as it came, and the marker stays hidden.
// A door that lets visitors compile one file stamps the shell data-kg-preview-builds="1" too (builds): then the net
// lets out a guest build and its ask whether the compiler is starting (GUEST_POSTS), the editor takes edits and Build compiles
// the file there (liveedit.js, browserkernel.js), the marker says "Preview · compile only" and the dialog says what
// still needs an account.
// A door whose sign-up needs an invite stamps data-kg-registration="invite" (byInvite): then the dialog, the marker
// and the Welcome's note offer Sign in alone and say that registration is not publicly available right now. While
// such a door's public invite is open ("the public sign-up", below), they offer Register again, as its link.
// A visitor whose tab holds an invite signs up in the Welcome (signUpHere), and every Register reopens it there.
// A signed-in person who waits for a seat gets the same demo, its shell also stamped data-kg-line="1" (line.js,
// window.KLine). There the marker shows their place and opens the line's box, and an action opens that box, which
// says the door's words, in place of the sign-in dialog. Everything else here is as for a visitor.
// index.html loads it after readshare.js and before app_load.js, so the look-mode net wraps it, and its net is in place
// before any module sends anything.
(function () {
  const SIGN_IN_CODE = "preview_sign_in";
  // The sign-in dialog's words, which the owner writes in webui/first_words.md (first_words.js), as the door reads
  // them for what it refuses (studio/cloud frontdoor.py FIRST_WORDS)
  const words = (k) => (window.KFirstWords ? KFirstWords.get("sign-in", k) : "");
  // the door's own words for what it refuses...
  const SIGN_IN = words("refused");
  // ...and where sign-up needs an invite (byInvite), with no registration offered
  const SIGN_IN_INVITE = words("refused-invite");
  // the same for a person who waits for a seat, who is signed in already
  const LINE_SIGN_IN = "This opens in your own workspace once you have a seat. " +
    "Until then you are looking at an example.";
  // what a pane says, in place of its own error, for a read the snapshot does not hold
  const QUIET = "Not part of the preview. Log in to see this.";
  // before panes_base.js loads, only the door's stamp can say
  const on = () => (window.Panes && Panes.preview ? Panes.preview()
    : document.documentElement.getAttribute("data-kg-preview") === "1");
  // The door's stamp that visitors may compile one file here, read once as the preview's own stamp is.
  const BUILDS = document.documentElement.getAttribute("data-kg-preview-builds") === "1";
  const builds = () => BUILDS && on();
  // The door's stamp that share links are enabled here (studio/cloud door_preview.py SHARES_MARK).
  const SHARES = document.documentElement.getAttribute("data-kg-share-links") === "1";
  const shares = () => SHARES && on();
  // The door's stamp of what a visitor can do about registering (studio/cloud door_preview.py REGISTRATION_MARK). With
  // "invite", sign-up needs an invite: a visitor whose tab holds none (the join page keeps one in kg_invite) is offered
  // Sign in alone and told so in the door's words (frontdoor.py NOT_PUBLIC), with the owner's line on how to ask for
  // an invite, if any, as text. "open" and "closed" keep both links, as before the stamp.
  const REGISTRATION = document.documentElement.getAttribute("data-kg-registration") || "";
  const CONTACT = document.documentElement.getAttribute("data-kg-registration-contact") || "";
  const NOT_PUBLIC = "Registration is not publicly available right now. To get an account, ask the studio's owner " +
    "for an invite.";
  // The door's stamp that it offers a visitor a temporary account (studio/cloud door_preview.py
  // TEMPORARY_MARK, frontdoor.py Door._temporary): the dialog then leads with that button.
  const TEMPORARY = document.documentElement.getAttribute("data-kg-temporary") === "1";
  // What a temporary account is, in the one text that Welcome's Temporary Account section, the Create account dialog
  // and the "Login to do this" dialog all show: a paragraph each. The hours are door_temporary.py IDLE_S and
  // POLLING_IDLE_S. Where the studio makes share links, they outlive an account that expires by itself (door_erase.py
  // "expire", 7 days after each was made), so the words say so.
  function temporaryParagraphs() {
    const gpu = !!document.documentElement.getAttribute("data-kg-preview-gpu") &&
      !(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
    return [
      "A temporary account gives you a private workspace straight away, with no sign-up. You can build, edit and " +
        "save your own kernels" + (gpu ? ", and run and profile them on the studio's GPU." : "."),
      "It lasts 1 hour after your last action, or 2 hours while a tab of it stays open, and is then deleted with " +
        "everything in it.",
      "You can make it permanent at any time: press Make my account permanent, at the top of Welcome or in your " +
        "account menu, and choose a username and a password. Your kernels stay where they are, and you can then " +
        "log in with them in any browser.",
    ].concat(shares() ? ["Share links you make stay open for 7 days after each is made, even once the account is " +
      "gone, unless you delete the account yourself."] : []);
  }
  const temporaryHtml = () => temporaryParagraphs().map((p) => "<p>" + esc(p) + "</p>").join("");
  const heldCode = () => { try { return sessionStorage.getItem("kg_invite") || ""; } catch (e) { return ""; } };
  const heldInvite = () => !!heldCode();
  // The door's public invite as its last answer said ("the public sign-up", below). While it is open, registration
  // is offered to every visitor through its link, so the page is then not one whose sign-up needs an invite.
  const PUBLIC_OFF = Object.freeze({ state: "off" });
  let publicNow = PUBLIC_OFF;
  const publicOpen = () => publicNow.state === "open";
  // Is this tab's Register the public invite's link? Yes while it is open, unless the tab holds an invite of its own.
  const publicJoin = () => publicOpen() && !heldInvite();
  // What a visitor reads about the open public invite: the register link's words, and the places
  // left, said approximately and never exactly. "Fewer than N places left" names the smallest multiple of ten above
  // the places left, so it is true at every count (25 and 20 give 30, 10 gives 20, 9 and 1 give 10). The sign-in
  // dialog says the places at every count (`places`). The Welcome says them only once fewer than ten are left
  // in its guest bar and in the sign-up block of a tab that holds the public invite
  // (`few`, fewLeft, invite): "Fewer than 10 places left", or "" from ten places up and for a count that is no
  // whole number above zero. The link promises a GPU only where the door marks one for its box, as the Welcome's
  // own text does (welcome.js gpuText). null unless the invite is open.
  const PUBLIC_REGISTER = "Register free" +
    (document.documentElement.getAttribute("data-kg-preview-gpu") ? " for GPU access" : "");
  const fewerThan = (left) =>
    "Fewer than " + ((Math.floor(left / 10) + 1) * 10).toLocaleString("en-US") + " places left";
  const fewLeft = (left) => (Number.isInteger(left) && left > 0 && left < 10 ? fewerThan(left) : "");
  const publicSays = () => (publicOpen()
    ? { register: PUBLIC_REGISTER, places: fewerThan(publicNow.left), few: fewLeft(publicNow.left) } : null);
  const byInvite = () => REGISTRATION === "invite" && !heldInvite() && !publicOpen();
  // The door's words and the owner's line as paragraphs at the end of `el`: the dialog's and the Welcome's.
  function appendNotPublic(el) {
    for (const [cls, words] of [["ks-visitor-invite", NOT_PUBLIC], ["ks-visitor-contact", CONTACT]]) {
      if (!words) continue;
      const p = document.createElement("p");
      p.className = cls;
      p.textContent = words;
      el.appendChild(p);
    }
  }
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // the line (line.js) on a page whose person waits for a seat, else null
  const line = () => (window.KLine && KLine.on() ? KLine : null);
  // The marker's word before the person's place in line. It is the design's word, not the door's: the door sends the
  // place, and every other word of the line itself (frontdoor.py LINE_*).
  const IN_LINE = "In line:";
  // The quiet line's words: a visitor's, or for a person in line, who is signed in already, the door's, which it puts
  // on the line's page (frontdoor.py LINE_QUIET, door_preview.Snapshot.in_line), so they hold from the first pane.
  // line.js loads right after this file, before any module asks anything.
  const quiet = () => (line() && document.documentElement.getAttribute("data-kg-line-quiet")) || QUIET;

  // The door's pages beside its /lineinfo/ mount, as the workspace popover finds its account page (wsdata.js).
  const doorUrl = (page) => (window.OwnerLink ? OwnerLink.doorRoot() : location.origin) + "/_kg/" + page;

  // ------------------------------------------------------------------ signing up in the Welcome
  // An invite's link lands here (studio/cloud frontdoor.py invite_opens "preview"): the door's join page takes the code
  // out of the address bar, keeps it in this tab's sessionStorage (kg_invite) when the door says it is good, and keeps
  // the door's word on it beside it (kg_invite_note: {state, left, uses, by, public}, never the code). The Welcome then holds
  // the sign-up form (welcome.js :::register), and every Register on this page reopens the Welcome there rather than
  // leave the page. That is so only in a visitor's tab (the door's stamp, not a person's tab whose session ended) that
  // holds an invite: on a door open to everyone, Register stays the plain link to the join page, so a visitor who
  // only looks makes no frame and arms no sign-up claim at the door. Nothing on this page reads the code:
  // only the join page, in the Welcome's frame, does.
  const STAMPED = document.documentElement.getAttribute("data-kg-preview") === "1";
  const signUpHere = () => STAMPED && !line() && heldInvite();
  const FEW_PLACES = 5;
  const INVITE_GONE = { used: "This invite has been used up.", expired: "This invite has expired.",
                        withdrawn: "This invite was withdrawn.", invalid: "This invite link is not valid." };
  // The door's word on this tab's invite, in the words the Welcome and the Register button's tip say: for a good one
  // {ok: true, text: "You've been invited by ann.", places: "3 places left."}, the maker named where a person made it
  // (its username, which the door tells only the holder of its code: frontdoor.py Door._join_preview) and the places
  // only where it was made for several people and few are left, or, for the door's public invite, approximately and
  // only once fewer than ten are left ("Fewer than 10 places left.", fewLeft); for one the door said is used,
  // expired, withdrawn or not valid {ok: false, text}; else null.
  function invite() {
    let note = null;
    try { note = JSON.parse(sessionStorage.getItem("kg_invite_note") || "null"); } catch (e) { note = null; }
    if (!note || typeof note !== "object") return null;
    if (note.state === "ok" && heldInvite()) {
      const by = typeof note.by === "string" && /^[A-Za-z0-9_-]{3,32}$/.test(note.by) ? note.by : "";
      const left = Number(note.left);
      // The door's public invite, which the door marks for the tab that holds it (note.public, frontdoor.py
      // Door._join_preview) and which its answer about the public invite names by this tab's code: its places are
      // said as the Welcome's guest bar says them (fewLeft), approximately and only once fewer than ten are left,
      // and never as the exact count.
      const ours = publicOpen() && heldCode() === publicNow.code;
      const few = ours ? fewLeft(publicNow.left) : note.public === true ? fewLeft(left) : null;
      const places = few !== null ? (few ? few + "." : "")
        : Number(note.uses) > 1 && left > 0 && left <= FEW_PLACES
          ? (left === 1 ? "1 place left." : left + " places left.") : "";
      return { ok: true, text: "You've been invited" + (by ? " by " + by : "") + ".", places };
    }
    // how to get an account then is the Welcome's preview note's to say (appendNotPublic), once
    return INVITE_GONE[note.state] ? { ok: false, text: INVITE_GONE[note.state] } : null;
  }
  // A Register press reopens the Welcome at its form where this tab can sign up there, and opens the join page, as
  // the link says, where the Welcome turns out to hold no form. A press with a modifier key, or another button, opens
  // the join page at once.
  document.addEventListener("click", (e) => {
    const a = e.target instanceof Element ? e.target.closest('a[data-pv="join"]') : null;
    if (!a || !signUpHere() || !window.KWelcome || !KWelcome.openSignUp) return;
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    close();
    KWelcome.openSignUp().then((shown) => shown || location.assign(a.href), () => location.assign(a.href));
  });

  // One of the two links, "login" (Login) or "join" (Register): the dialog, the marker, the quiet line and the
  // Welcome's preview note (welcome.js) all draw them here. While the door's public invite is open, Register is that
  // invite's link for a tab that holds no invite of its own: the join page with the code after "#", as `kernelgod
  // invite` prints a link, and no data-pv, so the press is a plain visit to the join page.
  const linkHtml = (page, cls, label) => (page === "join" && publicJoin()
    ? '<a' + (cls ? ' class="' + cls + '"' : "") + ' href="' + esc(doorUrl("join") + "#" + publicNow.code) + '">Register</a>'
    : '<a' + (cls ? ' class="' + cls + '"' : "") + ' data-pv="' + page + '" href="' +
      esc(doorUrl(page)) + '">' + (label || (page === "login" ? "Login" : "Register")) + "</a>");
  // The same Register for a link another file has made (share.js): its address, and data-pv unless it is the public
  // invite's link.
  function joinLink(a) {
    a.href = doorUrl("join") + (publicJoin() ? "#" + publicNow.code : "");
    if (publicJoin()) a.removeAttribute("data-pv");
    else a.setAttribute("data-pv", "join");
    return a;
  }
  const linksHtml = (cls) => linkHtml("login", cls) + (byInvite() ? "" : linkHtml("join", cls));

  // ------------------------------------------------------------------ the net
  // The reads a visitor's page may send, each with every key its read form may carry (besides the per-request
  // req_id and cancel_id). A POST to /api/<op> leaves only when the op is here and every key of its JSON body is on
  // its list; anything else is a write. The lists follow the serve's own read predicates
  // (serve/op_reads.py READ_REQUESTS, admission.acts, the op handlers): the keys that make a write are on none of
  // them, as a plan's source, update and copy_from, a run's run_id, an exp_tree select, a ref_set version or clear, a
  // ref_config acceptance or clear, or a launch_spec launch. readshare.js READS is not this list: it says which
  // replies may be shared between reads, judged by the few bodies that write, while this one must name the reads
  // exactly, key by key.
  const READ_FORMS = {
    projects: ["loading_ok"],
    sass_pipes: ["arch", "name", "ops"],
    // keys, not strings: "insns" is the API's field, and the page's word guard (tests/test_inst_word.py) reads every
    // string literal as something the page may show
    sass_pane: Object.keys({ arch: 0, flow: 0, focus: 0, insns: 0 }),
    sass_pipe: ["arch", "bank_stall_hides", "blocks", "edges", "format", "function", "guard_off", "guard_on", "head",
                "ic", "mem_cycles", "name", "patch_id", "regs", "rows", "rw", "sass", "switch", "warps"],
    launch_spec: ["name", "function"],
    plan: ["name", "function", "format", "comments", "project", "target", "plan_name"],
    plan_header: ["name", "function", "project", "target", "scope"],
    runs: ["name", "function", "kind", "kinds", "format", "history", "limit", "offset", "rows_limit", "version_id"],
    exp_tree: ["name", "compact", "limit", "max_nodes"],
    undo_list: ["name"],
    state: ["name", "at", "limit"],
    ref_set: ["name"],
    ref_config: ["name"],
    readback_preview: ["name", "function", "patch_id", "version_id", "gpu_type", "own_gpu", "args", "block", "grid",
                       "shmem", "dims", "shape", "input", "plan", "ref", "compare", "capture", "readback",
                       "readback_storage", "readback_elements", "stored_launch"],
    profile_source: ["name", "function", "sass_sha256", "boundary", "format", "min_share", "top", "with_text"],
    profile_get: ["name", "function", "boundary", "patch_id", "run_id"],
    ktime_get: ["name", "function", "list_only", "patch_id", "run_id", "summary_only", "warp_format", "warps_page"],
    sass_trace_get: ["name", "function", "list_only", "patch_id", "run_id", "as", "collapse_uniform", "dest",
                     "document", "format", "lanes", "limit", "offset", "opcode", "rows", "warp"],
    latency_recompute: ["name", "function", "arch", "capture_file", "gpu_type", "patch_id", "sections"],
    comparison_get: ["comparison", "changed_only", "format", "limit", "offset", "series"],
    power_get: ["name", "run_id", "columns", "part", "round", "rows", "side"],
    bench_ledger: ["name", "function", "format", "gpu", "gpu_type", "limit", "pair", "side", "since", "vs"],
    sweep_list: ["name", "function", "limit", "before"],
    sweep_get: ["name", "sweep_id", "offset", "limit", "reference"],
    h5_list: ["root"],
    h5_meta: ["path", "fetch"],              // only with fetch: false (READ_VALUES)
    h5_slice: ["path", "dataset", "offset", "count", "stride", "exact", "shape", "col_count"],
    h5_stats: ["path", "dataset", "bins"],
    library_source: ["name", "path"],
    library_symbol: ["name", "symbol", "class"],
  };
  // A key a read form may carry only with this value: h5_meta's fetch defaults to true, which pages a run's buffers
  // home from KernelBox (serve/h5_ops.py), so the page sends fetch: false in preview (h5view.js api).
  const READ_VALUES = { h5_meta: { fetch: false } };
  // The ops the page reads with that are not part of the preview: answered in the page as a read the door refused
  // (the quiet line, no dialog, nothing sent), never as an action. Each is a read by the serve's own lists
  // (admission.READ_OPS, or an op that neither builds nor acts), checked by tests/test_visitor_preview_ui.py.
  // compileiq_servers asks the CompileIQ servers on a GPU host, so it is here and not above.
  const QUIET_READS = ["compile_advisor", "compileiq_servers", "defines_list", "h5_accuracy", "h5_diff", "profile_diff",
                       "project_entries", "project_load", "sass_diff", "sass_lint", "source_preprocessed", "trace_list"];
  const PER_REQUEST = ["req_id", "cancel_id"];
  // The posts a compile-only preview lets out, with the keys each may carry: a guest build (serve/guest_build.py), with
  // the compiler and CUDA release the visitor picked (liveedit.js guestPick) and the forced unroll (app_source.js
  // guestUnroll), and the ask whether the compiler is starting after an update, which carries none (serve/guests.py
  // STATUS).
  const GUEST_POSTS = { guest_build: ["source", "split", "arch", "compiler", "cuda", "unroll", "req_id"],
                        guest_status: [] };
  const GUEST_SHARE_KEYS = ["share", "label"];
  function guestPost(op, text) {
    if (!builds() || !Object.prototype.hasOwnProperty.call(GUEST_POSTS, op) || typeof text !== "string") return false;
    let body = null;
    try { body = JSON.parse(text); } catch (e) { return false; }
    const allowed = op === "guest_build" && shares() ? GUEST_POSTS[op].concat(GUEST_SHARE_KEYS) : GUEST_POSTS[op];
    return !!body && typeof body === "object" && !Array.isArray(body) &&
      Object.keys(body).every((k) => allowed.includes(k));
  }
  // A guest build, or the SASS pane's read of a big link's listing, whose JSON is over what the door reads of one on the
  // wire (studio/cloud/door_preview.py MAX_BUILD_BODY, 96 KiB) goes gzipped from the door's own page
  // (data-kg-preview="1"), and the door unpacks it to at most its MAX_UNPACKED_BUILD (PACKED_PATHS), so the box's front
  // and gateway let it through (2026-12-16: a 244 KiB Llama megakernel link could not be built, and its 206 KB listing
  // left its SASS columns empty). The gzip may be up to the door's MAX_PACKED_BODY (960 KiB) on the wire, which any link
  // the store keeps fits. A smaller one, another page's, or a browser without CompressionStream sends it as it is, and
  // the door says one too big for it is "Too big to build here."
  const DOOR_BUILD_MAX = 96 << 10;
  async function packBody(init) {
    const text = init && init.body;
    if (typeof text !== "string" || typeof CompressionStream !== "function" ||
        document.documentElement.getAttribute("data-kg-preview") !== "1") return init;
    const plain = new Blob([text]);
    if (plain.size <= DOOR_BUILD_MAX) return init;
    const body = await new Response(plain.stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer();
    return Object.assign({}, init, { body, headers: Object.assign({}, init.headers, { "Content-Encoding": "gzip" }) });
  }
  // The door's own posts a visitor may send: the captcha's ask for a picture and its click, for a temporary account or
  // a login; the temporary account's request, which carries the pass in a header; and the Login dialog's username and
  // password, as the door's own login page posts them (openLogin), with the door's 4 KB limit.
  function doorPost(input, init) {
    if (typeof input !== "string" || String((init && init.method) || "GET").toUpperCase() !== "POST") return false;
    const url = new URL(input, location.href).href, body = init.body;
    if (url === doorUrl("challenge")) return (TEMPORARY || logsIn()) && typeof body === "string" && body.length <= 4096;
    if (url === doorUrl("login")) return logsIn() && typeof body === "string" && body.length <= 4096 && loginBody(body);
    return TEMPORARY && url === doorUrl("temporary") && (body || "{}") === "{}";
  }
  function loginBody(text) {
    let body = null;
    try { body = JSON.parse(text); } catch (e) { return false; }
    return !!body && typeof body === "object" && !Array.isArray(body) && Object.keys(body).length === 2 &&
      typeof body.username === "string" && typeof body.password === "string";
  }
  // The live visitor-state read (askVisitorState): each is new, so a box opened again never waits behind an earlier
  // read that stalls.
  function visitorStateRead(input, init) {
    if (!TEMPORARY || typeof input !== "string" || String((init && init.method) || "GET").toUpperCase() !== "GET")
      return false;
    return new URL(input, location.href).href === new URL("api/visitor_state", location.href).href;
  }
  // Whether a POST to /api/<op> with this body is one of the reads above. A body that is not a JSON object's text (a
  // Blob, FormData, a buffer or a stream) is never one.
  function readForm(op, text) {
    const keys = Object.prototype.hasOwnProperty.call(READ_FORMS, op) ? READ_FORMS[op] : null;
    if (!keys || (text != null && typeof text !== "string")) return false;
    let body = null;
    try { body = text ? JSON.parse(text) : {}; } catch (e) { return false; }
    if (!body || typeof body !== "object" || Array.isArray(body)) return false;
    const values = READ_VALUES[op] || {};
    return Object.keys(body).every((k) => keys.includes(k) || PER_REQUEST.includes(k)) &&
      Object.keys(values).every((k) => body[k] === values[k]);
  }
  // The op of a POST to /api/<op> (not a Request object, whose body the net does not read), else null.
  function postOp(input, init) {
    const K = window.KSession;
    if (!K || K.isRequest(input) || String((init && init.method) || "GET").toUpperCase() !== "POST") return null;
    const url = typeof input === "string" ? input : String((input && (input.url || input.href)) || input);
    const rest = K.apiPath(url, location.href);
    return rest == null ? null : K.opOf(rest, "POST");
  }
  // Whether a request is a POST to one of QUIET_READS.
  function quietRead(input, init) {
    const op = postOp(input, init);
    return !!op && QUIET_READS.includes(op);
  }
  // The page's says, by API path: GETs that tell a serve something and read nothing. kernel_open says which kernel a
  // tab shows (app_load.js sayKernelOpen: on load, when the tab is shown again and every 5 minutes), which a serve's
  // workspace rules count as that kernel's use. A visitor has no workspace, so in preview a say is answered here, as a
  // serve answers one it notes nothing of, and never leaves the page: an idle tab asks the door nothing, and the
  // snapshot builder, which records the page in preview, never sees one.
  const SAYS = ["api/kernel_open"];
  function isSay(input, init) {
    const K = window.KSession;
    if (!K || K.isRequest(input) || String((init && init.method) || "GET").toUpperCase() !== "GET") return false;
    const url = typeof input === "string" ? input : String((input && (input.url || input.href)) || input);
    return SAYS.includes(K.apiPath(url, location.href));
  }
  const sayReply = () => new Response(JSON.stringify({ ok: true, noted: false }),
                                      { status: 200, headers: { "Content-Type": "application/json" } });
  // Does the net stop this request (asked in preview only)? Never a GET: the page's files and the reads the door answers.
  function stops(input, init) {
    const K = window.KSession;
    const isRequest = !!(K && K.isRequest(input));
    const method = String((init && init.method) || (isRequest ? input.method : "GET")).toUpperCase();
    if (method === "GET" || method === "HEAD") return false;
    if (isRequest || !K) return true;
    const url = typeof input === "string" ? input : String((input && (input.url || input.href)) || input);
    const rest = K.apiPath(url, location.href);
    const op = rest == null ? null : K.opOf(rest, method);
    return !(method === "POST" && op && readForm(op, init && init.body));
  }
  function refusal() {
    const words = line() ? LINE_SIGN_IN : byInvite() ? SIGN_IN_INVITE : SIGN_IN;
    return new Response(JSON.stringify({ ok: false, error: words, code: SIGN_IN_CODE }),
                        { status: 401, headers: { "Content-Type": "application/json" } });
  }
  // A read the preview does not hold, answered in the page as the door would, in the quiet line's words.
  const quietReply = () => new Response(JSON.stringify({ ok: false, error: quiet(), code: SIGN_IN_CODE }),
                                        { status: 401, headers: { "Content-Type": "application/json" } });
  // A visitor's press: the last pointerdown or keydown outside the dialog. A write the net stopped opens the dialog
  // once per press, and only within PRESS_MS of it, so a write a timer or a load sent later is refused quietly.
  const PRESS_MS = 1000;
  let pressAt = -Infinity, pressSpent = true;
  function notePress(e) {
    if (e.target instanceof Node && ((dlg && dlg.contains(e.target)) || (loginDlg && loginDlg.contains(e.target)) ||
                                     (e.target instanceof Element && e.target.closest("dialog.nvlink")) ||
                                     (line() && KLine.holds(e.target)))) return;
    pressAt = performance.now();
    pressSpent = false;
  }
  addEventListener("pointerdown", notePress, true);
  addEventListener("keydown", notePress, true);
  const fromPress = () => !pressSpent && performance.now() - pressAt <= PRESS_MS;
  // A write a press sent asks to sign in; one a timer or a load sent is refused quietly (the net, kboxlink.js).
  function askIfPressed() { if (fromPress()) ask(); }
  // A read the door refused because its snapshot does not hold it: the reply's words become the quiet line's, so every
  // pane that prints a failed read's error says it calmly, and never "do this" of a read. The door's reply carries no
  // `ok`; it gains `ok: false`, as the serve's own refusals carry, so every reader takes it for a refusal in words.
  // The snapshot never changes, so a refusal is final: the same read again (by its method, address and body less its
  // per-request ids) is answered here, and never reaches the door twice, whichever pane asks. One sent while the first
  // is out waits for its answer. Any other reply goes to its caller untouched.
  const kept = new Map();              // key -> the refusal kept, {status, statusText, headers, text}
  const readsOut = new Map();          // key -> a promise that settles once the first is answered
  function readKey(input, init) {
    const K = window.KSession;
    const isRequest = !!(K && K.isRequest(input));
    const url = new URL(isRequest ? input.url : typeof input === "string" ? input
      : String((input && input.href) || input), location.href).href;
    if (!K || K.apiPath(url, location.href) == null) return null;        // the page's own files: not kept
    let body = init && typeof init.body === "string" ? init.body : "";
    try {
      const b = body ? JSON.parse(body) : null;
      if (b && typeof b === "object" && !Array.isArray(b)) {
        for (const k of PER_REQUEST) delete b[k];
        body = JSON.stringify(b);
      }
    } catch (e) { /* kept as sent */ }
    return String((init && init.method) || (isRequest ? input.method : "GET")).toUpperCase() + " " + url + " " + body;
  }
  const NO_BODY = new Set([204, 205, 304]);
  const replay = (a) => new Response(NO_BODY.has(a.status) ? null : a.text,
                                     { status: a.status, statusText: a.statusText, headers: a.headers });
  // A refusal is the door's 401, or that 401 as a gateway with a Basic login sends it on: a 403 with
  // X-Gw-Backend-Status: 401. Either is kept, so its read is not sent again.
  async function keep(res, key) {
    if (res.status !== 401 && !(res.status === 403 && res.headers.get("X-Gw-Backend-Status") === "401")) return res;
    let j = null;
    try { j = await res.clone().json(); } catch (e) { return res; }
    if (!(j && j.code === SIGN_IN_CODE)) return res;
    const a = { status: 401, statusText: "", headers: [["Content-Type", "application/json"]],
                text: JSON.stringify(Object.assign({}, j, { ok: false, error: quiet() })) };
    kept.set(key, a);
    return replay(a);
  }
  function askOnce(inner, input, init, key) {
    if (kept.has(key)) return Promise.resolve(replay(kept.get(key)));
    const first = readsOut.get(key);
    if (first) return first.then(() => askOnce(inner, input, init, key));
    const reply = inner(input, init).then((res) => keep(res, key));
    const done = reply.then(() => {}, () => {});
    readsOut.set(key, done);
    done.then(() => readsOut.delete(key));
    return reply;
  }
  (function installNet() {
    if (typeof window === "undefined" || typeof window.fetch !== "function") return;
    const handle = (inner, input, init) => {
      if (!on()) return inner(input, init);
      let say = false;
      try { say = isSay(input, init); } catch (e) { say = false; }
      if (say) return Promise.resolve(sayReply());
      let quiet = false;
      try { quiet = quietRead(input, init); } catch (e) { quiet = false; }
      if (quiet) return Promise.resolve(quietReply());
      // a guest build or status ask goes as it came: each is new, and its reply is the visitor's own; a big build goes
      // gzipped (packBody)
      let guest = false, op = null;
      try {
        op = postOp(input, init);
        guest = guestPost(op, init && init.body) || doorPost(input, init) ||
          visitorStateRead(input, init);
      } catch (e) {
        guest = false;
      }
      if (guest && op === "guest_build") return packBody(init).catch(() => init).then((sent) => inner(input, sent));
      if (guest) return inner(input, init);
      let stop = false;
      try { stop = stops(input, init); } catch (e) { stop = true; }
      if (!stop) {
        let key = null;
        try { key = readKey(input, init); } catch (e) { key = null; }
        const send = (sent) => key === null ? inner(input, sent) : askOnce(inner, input, sent, key);
        // the SASS pane's read of a big link's listing goes gzipped too, where the door unpacks it (it takes builds)
        if (op === "sass_pane" && builds()) return packBody(init).catch(() => init).then(send);
        return send(init);
      }
      askIfPressed();
      return Promise.resolve(refusal());
    };
    if (window.KNet && typeof window.KNet.use === "function") {
      window.KNet.use("preview", handle);
      return;
    }
    const inner = window.fetch.bind(window);
    window.fetch = (input, init) => handle(inner, input, init);
  })();

  // ------------------------------------------------------------------ the dialog
  // One dialog for every action a visitor tries, in the What's new dialog's frame (chrome.css .ks-wn). It never opens
  // over the first-visit Welcome, which decides up to 3 s after load whether to open (welcome.js): until it has, a
  // press waits for it, but the whole wait ends PRESS_MS after the press: a dialog seconds later answers nothing.
  let dlg = null, dlgStale = false, waitingForWelcome = 0, askedAt = 0;
  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksVisitorAsk";
    dlg.className = "ks-wn ks-visitor";
    dlg.setAttribute("aria-labelledby", "ksVisitorTitle");
    // While this tab's Register is the public invite's link, the foot says so where it is seen at once: the places
    // left on its first line, and under them Register in the invite's own words, as the dialog's main button.
    const says = publicJoin() ? publicSays() : null;
    const tempFirst = TEMPORARY && !byInvite() && !says && !signUpHere();
    dlg.setAttribute("aria-describedby", "ksVisitorBody" + (says ? " ksVisitorPlaces" : ""));
    const tempBtn = TEMPORARY
      ? '<span class="ks-visitor-temp-wrap" id="ksVisitorTempWrap">' +
        '<button type="button" class="ks-wn-go ks-visitor-temp-go" data-pv="temporary">Start a temporary account</button>' +
        '<span class="ks-visitor-temp-tip" role="tooltip" id="ksVisitorTempTip"></span></span>'
      : "";
    dlg.innerHTML =
      '<div class="ks-wn-head"><h2 id="ksVisitorTitle">' + esc(words("title")) + '</h2>' +
      '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div>' +
      // HTML the serve made from the file with all of it escaped (first_words.py html)
      '<div class="ks-visitor-body" id="ksVisitorBody">' + words(builds() ? "compile-only" : "preview") + "</div>" +
      (TEMPORARY ? '<div class="ks-visitor-temp" id="ksVisitorTemp">' + temporaryHtml() + "</div>" +
        '<p class="ks-visitor-temp-err" id="ksVisitorTempErr" role="alert" hidden></p>' : "") +
      '<div class="ks-wn-foot ks-visitor-foot' + (says ? " ks-visitor-foot-public" : "") + '">' +
      (says ? '<span class="ks-visitor-places" id="ksVisitorPlaces">' + esc(says.places) + "</span>" : "") + tempBtn +
      (says ? linkHtml("login", "ks-wn-go") + publicLinkHtml(says.register, "ks-wn-go")
        : tempFirst ? linkHtml("login", "ks-wn-go") : linksHtml("ks-wn-go")) +
      "</div>";
    if (byInvite()) appendNotPublic(dlg.querySelector("#ksVisitorBody"));
    document.body.appendChild(dlg);
    dlg.querySelector(".ks-wn-x").addEventListener("click", close);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    const go = dlg.querySelector('[data-pv="temporary"]');
    if (go) go.addEventListener("click", () => makeTemporary(go));
    paintDialogTemp();
  }
  function paintDialogTemp() {
    if (!dlg || !TEMPORARY) return;
    const wrap = dlg.querySelector("#ksVisitorTempWrap");
    const go = dlg.querySelector('[data-pv="temporary"]');
    const tip = dlg.querySelector("#ksVisitorTempTip");
    if (!wrap || !go || !tip) return;
    const off = !visitorNow.available;
    go.disabled = off || makingTemp;
    wrap.classList.toggle("ks-visitor-temp-off", off);
    if (off) {
      wrap.tabIndex = 0;
      wrap.setAttribute("aria-describedby", "ksVisitorTempTip");
      tip.textContent = visitorNow.reason || "Temporary accounts are unavailable right now.";
    } else {
      wrap.removeAttribute("tabindex");
      wrap.removeAttribute("aria-describedby");
      tip.textContent = "";
      // an earlier refusal no longer holds once the door says the account can be made
      const err = dlg.querySelector("#ksVisitorTempErr");
      if (err && !makingTemp) err.hidden = true;
    }
  }
  // Refusal codes from POST /_kg/temporary that mean new temporary accounts are blocked right now (so the button
  // switches to its disabled state with the exact reason on hover).
  const TEMP_BLOCK_CODES = ["box_busy", "seats_full", "network_full", "signups_paused", "signups_full", "disk_low",
                            "signup_limited", "no_temporary"];
  const CAPTCHA_WAIT_MS = 15000; // Give a stalled script the same deadline as the captcha's requests.
  let captchaLoads = 0;
  async function temporaryCaptcha(url, abandoned) {
    if (!window.NVLinkCaptcha) {
      // A browser can remember a failed import. A fresh fragment retries it without changing the HTTP path.
      const script = captchaLoads ? url + "#" + captchaLoads : url;
      captchaLoads++;
      let timer;
      const timeout = new Promise((_, reject) => { timer = setTimeout(reject, CAPTCHA_WAIT_MS); });
      try {
        if (!await Promise.race([import(script), timeout, abandoned])) return null;
      } finally { clearTimeout(timer); }
    }
    return Promise.race([window.NVLinkCaptcha(url), abandoned]);
  }
  // After any captcha the door makes the account and signs this browser in (frontdoor.py Door._temporary), and
  // the page opens the workspace it answers with. A refusal (sign-ups paused, the studio full or busy, too many from
  // this network) says the door's own sentence under the button, which stays for another try.
  async function makeTemporary(go, errEl, onErr) {
    if (makingTemp) return;
    const dialog = go?.closest("dialog");
    const err = errEl || (dlg && dlg.querySelector("#ksVisitorTempErr"));
    function tell(msg) {
      if (typeof onErr === "function") onErr(msg);
      else if (err && err.isConnected) {
        err.textContent = msg;
        err.hidden = false;
      }
    }
    makingTemp = true;
    visitorGen++;
    // an ask still on its way answers for the time before this press, so its answer is dropped, and the next open asks
    // afresh rather than waiting on it
    visitorAsk = null;
    if (go) go.disabled = true;
    if (err) err.hidden = true;
    paintDialogTemp();
    document.dispatchEvent(new CustomEvent("kscope:visitor-state"));
    let r = null, j = null, cancelled = false, unavailable = false;
    const headers = { "Content-Type": "application/json" };
    const handOn = window.PersonStore?.holdVisitor();
    async function post() {
      r = j = null;
      try {
        r = await fetch(doorUrl("temporary"), { method: "POST", body: "{}", credentials: "same-origin",
          headers, redirect: "error" });
        j = await r.json();
      } catch (e) { j = null; }
    }
    // Welcome redraws its buttons. Watch the dialog for a close (even a quick reopen) or another choice.
    let abandon;
    const abandoned = new Promise(resolve => {
      abandon = () => {
        cancelled = true;
        resolve(null);
        document.querySelector("dialog.nvlink[open]")?.close();
      };
    });
    const choose = e => { if (e.target.closest("button, a")) abandon(); };
    const closed = dialog && new MutationObserver(abandon);
    closed?.observe(dialog, { attributes: true, attributeFilter: ["open"] });
    dialog?.addEventListener("click", choose, true);
    // A press can beat visitor state, so without a word about the captcha the door is asked first.
    if (visitorNow.challenge !== true) await post();
    if (!cancelled && (r ? j?.code === "challenge_required" : visitorNow.challenge === true)) {
      try {
        const pass = await temporaryCaptcha(doorUrl("challenge"), abandoned);
        if (pass) headers["X-KG-Pass"] = pass;
        else cancelled = true;
      } catch (e) {
        unavailable = true;
      }
      if (!cancelled && !(unavailable && r)) await post();
    }
    closed?.disconnect();
    dialog?.removeEventListener("click", choose, true);
    if (r && r.ok && j && j.ok) {
      handOn?.();                               // before the edit, which crosses only from storage that is the visitor's
      const edit = builds() && window.LiveEdit?.guestEdit?.();
      if (edit) PersonStore.carryGuestEdit(j.person, edit);
      location.href = (window.OwnerLink ? OwnerLink.doorRoot() : location.origin) + (j.next || "/lineinfo/");
      return;
    }
    makingTemp = false;
    const msg = (j && typeof j.error === "string" && j.error) ||
      "The studio did not answer. Try again in a minute.";
    if (j && typeof j.code === "string" && TEMP_BLOCK_CODES.includes(j.code)) {
      rechecks = 0;                         // a press starts the bounded rechecks afresh (the confirm read)
      setVisitorState({ offered: j.code !== "no_temporary", available: false, reason: msg, code: j.code });
    } else {
      if (j && j.code === "challenge_required") visitorNow = { ...visitorNow, challenge: true };
      paintDialogTemp();
      document.dispatchEvent(new CustomEvent("kscope:visitor-state"));
      if (go && go.isConnected) go.disabled = !visitorNow.available;
    }
    if (cancelled) return;
    // the temporary account's words never name the captcha (owner), and the door's own sentence here does
    tell(j && j.code === "challenge_required"
      ? "Temporary accounts are unavailable right now. Try again in a minute." : msg);
  }
  function ask() {
    pressSpent = true;                  // the press that asked is answered: nothing it sent later asks again
    if (waitingForWelcome || (dlg && dlg.open) || (line() && KLine.isOpen())) return;
    // the whole wait counts from the press that asked (a control's own ask() is that press's too)
    const now = performance.now();
    askedAt = now - pressAt <= PRESS_MS ? pressAt : now;
    openAfterWelcome();
  }
  function openAfterWelcome() {
    const W = window.KWelcome;
    if (loginDlg && loginDlg.open) return;     // the visitor is logging in: nothing asks over it
    if (W && !W.ready()) {
      if (performance.now() - askedAt < PRESS_MS)
        waitingForWelcome = setTimeout(() => { waitingForWelcome = 0; openAfterWelcome(); }, 100);
      return;
    }
    if (W && W.isOpen()) return;        // the Welcome is read first
    // a person in line is signed in: the line's box says why the demo does not do this
    if (line()) { KLine.action(); return; }
    // any other dialog (Settings, a confirm) has this one on top of it
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
    if (dlg && dlgStale) { dlg.remove(); dlg = null; }      // the public invite's answer changed since it was built
    dlgStale = false;
    if (!dlg) build();
    if (offersTemporary()) askVisitorState();
    paintDialogTemp();
    dlg.showModal();
    const go = dlg.querySelector('[data-pv="temporary"]');
    (go && !go.disabled ? go : dlg.querySelector('[data-pv="login"]')).focus();
  }
  function close() { if (dlg && dlg.open) dlg.close(); }

  // ------------------------------------------------------------------ the Login dialog
  // Each Login on the page (linkHtml's links, and Welcome's Login section) opens this dialog rather than leave the page,
  // on a plain press of a link to this page's own origin. Any other press follows the link to the door's own login
  // page, which stays for bookmarks and for a press this script never sees. The dialog sends what that page sends
  // (studio/cloud _frontdoor_pages.py LOGIN_HTML, go): POST /_kg/login with {username, password} as JSON from this
  // origin, so every check of the door's holds (frontdoor.py Door._password_sign_in): its own page's origin and type,
  // the failure limits and their 429, the captcha a failed login owes, the known browser and the suspended account.
  // The captcha is the same picture (temporaryCaptcha), its pass sent as X-KG-Pass. A yes loads the door's root, as
  // that page does, so the new session's cookies, and the clearing of the site's storage where this browser was
  // someone else's, hold as they do there. The password is never kept: its field empties after a refusal and on close.
  // Only a door that keeps logins marks its registration open or invite: one with none says closed and serves the
  // owner token's own form at /_kg/login (frontdoor _frontdoor_server.py, at_door), which its link keeps reaching.
  const logsIn = () => STAMPED && (REGISTRATION === "open" || REGISTRATION === "invite") && !line();
  const LOGIN_WAIT_MS = 60000;            // a login that has no answer by then is told the studio did not answer
  let loginDlg = null, loginBusy = false, loginOwed = false, loginAbandon = null, loginStop = null;
  // A browser that left its sign-up while the door was still making the account keeps the claim's pairing value
  // (the join page's kg-signup-pair): its Login goes to the door's page, which asks the door and signs it in by the
  // claim (_frontdoor_pages.py LOGIN_HTML).
  const signingUp = () => { try { return !!localStorage.getItem("kg-signup-pair"); } catch (e) { return false; } };
  const loginEl = (id) => loginDlg.querySelector("#" + id);
  // It opens at once. A Welcome open is closed, and a first visit's Welcome still deciding whether to open does not
  // open while the Login is (welcome.js start), so the two never stack. The press that
  // opened it is answered, so nothing the net stops just after it opens the "Log in to do this" dialog over it.
  function openLogin() {
    pressSpent = true;
    clearTimeout(waitingForWelcome);           // an ask still waiting for the Welcome is answered by the Login
    waitingForWelcome = 0;
    const W = window.KWelcome;
    if (W && W.isOpen && W.isOpen()) W.close();
    close();
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
    if (!loginDlg) {
      loginDlg = document.createElement("dialog");
      loginDlg.id = "ksLogin";
      loginDlg.className = "ks-wn ks-visitor ks-login";
      loginDlg.setAttribute("aria-labelledby", "ksLoginTitle");
      loginDlg.innerHTML =
        '<form id="ksLoginForm" novalidate>' +
        '<div class="ks-wn-head"><h2 id="ksLoginTitle">Login</h2>' +
        '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div>' +
        '<div class="ks-visitor-body">' +
        '<label class="ks-lo-field">Username<input id="ksLoginUser" type="text" autocomplete="username" ' +
        'autocapitalize="none" spellcheck="false" maxlength="32" data-not-setting="the username a login sends">' +
        '</label><label class="ks-lo-field">Password<input id="ksLoginPass" type="password" ' +
        'autocomplete="current-password" maxlength="1024" data-not-setting="the password a login sends"></label>' +
        '<p class="ks-lo-said" id="ksLoginSaid" role="status"></p>' +
        '<p class="ks-lo-err" id="ksLoginErr" role="alert"></p></div>' +
        '<div class="ks-wn-foot ks-visitor-foot">' +
        '<button type="submit" class="ks-wn-go" id="ksLoginGo">Login</button></div></form>';
      document.body.appendChild(loginDlg);
      loginDlg.querySelector(".ks-wn-x").addEventListener("click", () => loginDlg.close());
      loginDlg.addEventListener("click", (e) => { if (e.target === loginDlg) loginDlg.close(); });
      // Closing lets go of a login still out, and of a captcha still open for it, so the form is never left locked
      // for a later open, and nothing it was waiting for opens over the page once it is closed.
      loginDlg.addEventListener("close", () => {
        loginEl("ksLoginPass").value = "";
        if (loginAbandon) {
          loginAbandon(null);
          document.querySelector("dialog.nvlink[open]")?.close();
        }
        if (loginStop) loginStop.abort();
        if (!loginBusy) lockLogin(false);       // a yes whose page load was stopped leaves no locked form behind
      });
      loginEl("ksLoginForm").addEventListener("submit", (e) => { e.preventDefault(); submitLogin(); });
    }
    if (!loginBusy) loginEl("ksLoginErr").textContent = loginEl("ksLoginSaid").textContent = "";
    loginDlg.showModal();
    loginEl(loginEl("ksLoginUser").value ? "ksLoginPass" : "ksLoginUser").focus();
  }
  function lockLogin(on) {
    for (const id of ["ksLoginUser", "ksLoginPass", "ksLoginGo"]) loginEl(id).disabled = on;
  }
  async function submitLogin() {
    if (loginBusy) return;
    const username = loginEl("ksLoginUser").value.trim(), password = loginEl("ksLoginPass").value;
    if (!username || !password) {
      loginEl("ksLoginErr").textContent = "Type your username and your password.";
      return;
    }
    loginBusy = true;
    lockLogin(true);
    loginEl("ksLoginErr").textContent = "";
    KElapsed.show(loginEl("ksLoginSaid"), "Logging in…", true, performance.now());
    let ok = null;
    try {
      ok = await postLogin({ username, password });
    } finally {
      loginBusy = false;
      if (ok === true) loginEl("ksLoginPass").value = "";
      if (ok !== true) {
        lockLogin(false);
        loginEl("ksLoginSaid").textContent = "";
        if (ok === false) loginEl("ksLoginPass").value = "";
        if (loginDlg.open) loginEl("ksLoginPass").focus();
      }
    }
  }
  // true once the door said yes (the page is then on its way), false when it refused, null when it did not answer
  async function postLogin(body) {
    const tell = (t) => { loginEl("ksLoginErr").textContent = t; };
    const headers = { "Content-Type": "application/json" };
    const captcha = loginOwed;
    loginOwed = false;
    if (captcha) {
      const abandoned = new Promise((resolve) => { loginAbandon = resolve; });
      try {
        const pass = await temporaryCaptcha(doorUrl("challenge"), abandoned);
        if (!pass) return null;
        headers["X-KG-Pass"] = pass;
      } catch (e) {
        tell("The captcha is unavailable, so we’ll try logging in without it.");
      } finally {
        loginAbandon = null;
      }
      if (!loginDlg.open) return null;
    }
    let r = null, j = {};
    const stop = loginStop = new AbortController(), late = setTimeout(() => stop.abort(), LOGIN_WAIT_MS);
    try {
      r = await fetch(doorUrl("login"), { method: "POST", headers, body: JSON.stringify(body),
        credentials: "same-origin", referrerPolicy: "same-origin", redirect: "error", signal: stop.signal });
      if (!r.ok) j = (await r.json()) || {};
    } catch (e) {
      j = {};
      if (!r || stop.signal.aborted) r = null;
    } finally {
      clearTimeout(late);
      loginStop = null;
    }
    if (r && r.ok) {
      location.replace((window.OwnerLink ? OwnerLink.doorRoot() : location.origin) + "/");
      return true;
    }
    if (!loginDlg.open) return null;
    if (!r || (r.status >= 500 && !j.error)) {
      tell("The studio did not answer. Try again in a minute.");
      return null;
    }
    if (r.headers.get("X-KG-Challenge") === "required") loginOwed = true;
    if (j.code === "challenge_required") {
      loginOwed = true;
      if (!captcha) return postLogin(body);          // a late requirement gets one captcha, even if its route is down
      if (!headers["X-KG-Pass"]) {
        tell("Logging in needs the captcha, which is unavailable right now.");
        return null;
      }
    }
    tell(typeof j.error === "string" && j.error ? j.error
      : r.status === 429 ? "Too many failed logins. Try again in a few minutes." : "Login failed.");
    return false;
  }
  document.addEventListener("click", (e) => {
    const a = e.target instanceof Element ? e.target.closest('a[data-pv="login"]') : null;
    if (!a || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    let ours = false;
    try { ours = new URL(a.href, location.href).origin === location.origin; } catch (err) { ours = false; }
    if (!ours || !logsIn() || signingUp()) return;
    e.preventDefault();
    openLogin();
  });

  // ------------------------------------------------------------------ the Create account dialog
  // The marker's Create account (paintMarker): the temporary account's words, the same as Welcome's Temporary Account
  // section shows (temporaryParagraphs), and its Start button, which makes the account as that section's does
  // (makeTemporary), with the door's reason under it while new accounts cannot be made.
  let createDlg = null;
  function paintCreate() {
    if (!createDlg) return;
    const go = createDlg.querySelector("#ksVisitorCreateGo"), why = createDlg.querySelector("#ksVisitorCreateWhy");
    go.disabled = !visitorNow.available || makingTemp;
    why.textContent = visitorNow.available ? "" : visitorNow.reason || "Temporary accounts are unavailable right now.";
    why.hidden = visitorNow.available;
    // a seat that freed clears the refusal a press got before it
    if (visitorNow.available) createDlg.querySelector("#ksVisitorCreateErr").hidden = true;
  }
  function openCreate() {
    pressSpent = true;
    clearTimeout(waitingForWelcome);           // an ask still waiting for the Welcome is answered by Create account
    waitingForWelcome = 0;
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
    if (!createDlg) {
      createDlg = document.createElement("dialog");
      createDlg.id = "ksVisitorCreate";
      createDlg.className = "ks-wn ks-visitor ks-visitor-create";
      createDlg.setAttribute("aria-labelledby", "ksVisitorCreateTitle");
      createDlg.innerHTML =
        '<div class="ks-wn-head"><h2 id="ksVisitorCreateTitle">Create account</h2>' +
        '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div>' +
        '<div class="ks-visitor-body" id="ksVisitorCreateBody"></div>' +
        '<p class="ks-visitor-temp-err" id="ksVisitorCreateWhy" role="alert" hidden></p>' +
        '<p class="ks-visitor-temp-err" id="ksVisitorCreateErr" role="alert" hidden></p>' +
        '<div class="ks-wn-foot ks-visitor-foot"><button type="button" class="ks-wn-go ks-visitor-temp-go" ' +
        'id="ksVisitorCreateGo">Start a temporary account</button></div>';
      document.body.appendChild(createDlg);
      createDlg.querySelector(".ks-wn-x").addEventListener("click", () => createDlg.close());
      createDlg.addEventListener("click", (e) => { if (e.target === createDlg) createDlg.close(); });
      const go = createDlg.querySelector("#ksVisitorCreateGo");
      go.addEventListener("click", () => makeTemporary(go, createDlg.querySelector("#ksVisitorCreateErr")));
      document.addEventListener("kscope:visitor-state", paintCreate);
    }
    createDlg.querySelector("#ksVisitorCreateBody").innerHTML = temporaryHtml();
    createDlg.querySelector("#ksVisitorCreateErr").hidden = true;
    askVisitorState();
    paintCreate();
    createDlg.showModal();
    const go = createDlg.querySelector("#ksVisitorCreateGo");
    (go.disabled ? createDlg.querySelector(".ks-wn-x") : go).focus();
  }

  // ------------------------------------------------------------------ the marker and the quiet line
  function paintMarker() {
    const host = document.getElementById("ksVisitor");
    if (!host) return;
    if (line()) return paintLineMarker(host, KLine.last());
    host.hidden = !on();
    if (host.hidden || host.childElementCount) return;
    const tempFirst = TEMPORARY && !byInvite() && !signUpHere() && !publicJoin();
    const who = byInvite() ? "Log in" : tempFirst ? "Create an account or log in" : "Log in or register";
    const acts = tempFirst
      ? '<button type="button" class="hdr-visitor-act" data-pv="create">Create account</button>' +
        linkHtml("login", "hdr-visitor-act")
      : linksHtml("hdr-visitor-act");
    host.innerHTML = (builds()
      ? '<span class="hdr-visitor-tag" title="A preview of CUDA Explorer: edit and build one file to see its SASS. ' +
        who + ' to run, profile and save." data-tip="help">Preview · compile only</span>'
      : '<span class="hdr-visitor-tag" title="A preview of CUDA Explorer on one example kernel. ' +
        who + ' to build, run and edit." data-tip="help">Preview</span>') + acts;
    const createBtn = host.querySelector('[data-pv="create"]');
    if (createBtn) createBtn.addEventListener("click", openCreate);
    // Where this tab can sign up in the Welcome, Register is the marker's main button, there until the person has an
    // account, and its tip says who invited them and the places left.
    const reg = signUpHere() && host.querySelector('[data-pv="join"]');
    if (reg) {
      const inv = invite();
      reg.classList.add("hdr-visitor-reg");
      reg.title = (inv && inv.ok ? inv.text + (inv.places ? " " + inv.places : "") + " " : "") +
        "Create your account, now or later.";
    }
  }
  // In line, the marker is one button that opens the line's box: the place while waiting, else the door's title for
  // the state, with the door's text as its tip. It shows once the door has answered (line.js paints it again).
  function paintLineMarker(host, j) {
    const face = !j ? "" : j.state === "waiting" && j.place ? IN_LINE + " " + j.place : j.title || "";
    host.hidden = !face;
    if (!face) return;
    let b = document.getElementById("ksLineMark");
    if (!b) {
      host.classList.add("hdr-visitor-line");
      host.innerHTML = '<button type="button" class="hdr-visitor-act" id="ksLineMark" aria-haspopup="dialog"></button>';
      b = document.getElementById("ksLineMark");
      b.addEventListener("click", () => KLine.open());
    }
    b.textContent = face;
    b.title = j.text || "";
  }
  // A reply the door (or the net) refused for a visitor: Panes.op's reply, or Panes.httpJson's {status, json}.
  function refused(r) {
    const j = r && typeof r === "object" && "json" in r && "status" in r ? r.json : r;
    return !!j && typeof j === "object" && j.code === SIGN_IN_CODE;
  }
  // the quiet line's words, with a visitor's sign-in link (the door's words for a person in line name none)
  const quietHtml = () => '<span class="ks-visitor-quiet">' +
    esc(quiet()).replace("Log in", linkHtml("login", "", "Log in")) + "</span>";
  // The ISA Atlas pane's line for a visitor whose door does not relay their reads of the ISA viewer (atlaspane.js
  // available), in place of the quiet line, so the pane is no dead end: an account shows it, with the links to register
  // and sign in. A person in line gets the quiet line, which is the door's.
  function atlasHtml() {
    if (line()) return quietHtml();
    return '<span class="ks-visitor-quiet">' +
      "With an account, the ISA Atlas pane shows each instruction's encodings beside your SASS: " +
      (byInvite() ? linkHtml("login") : linkHtml("join") + " or " + linkHtml("login")) + ".</span>";
  }

  // panes.js loads after this file: the marker shows once the page is parsed (the stamp) and follows the status
  const start = () => { paintMarker(); Panes.onStatus(paintMarker); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();

  // ------------------------------------------------------------------ back from the cache
  // Back from the join page can show the preview from the browser's back-forward cache, as it was, without asking the
  // door anything, so the door cannot send a browser whose sign-up is under way or made to the sign-in page
  // (studio/cloud frontdoor.py Door._route), and it would stay a visitor. A preview restored that way loads again,
  // which asks.
  addEventListener("pageshow", (e) => { if (e.persisted && on()) location.reload(); });

  // ------------------------------------------------------------------ the public sign-up
  // A door whose sign-up needs an invite may hold one public invite, good for a set number of accounts (studio/cloud
  // frontdoor.py Door._public_ask, set by `kernelgod invite --public N`). A visitor's page asks the door about it as
  // it loads and at each opening of the Welcome, with a GET that carries nothing, and the Welcome's guest bar
  // (welcome.js guestBar) shows the answer: {state: "open", code, left, limit} while places are left, {state: "full"}
  // once they are taken, {state: "closed"} once the invite has ended with places left, and {state: "off"} where the
  // owner set none. Any other answer (an older door's refusal, a serve with no door) reads as "off", so the Welcome
  // stays as it was, and an ask that fails keeps the last answer. The code is the public link's own, which the door
  // gives every visitor, and it is kept in this page's memory only.
  let publicAsk = null;
  function publicRead(j) {
    const count = (n) => Number.isInteger(n) && n >= 0;
    if (!j || typeof j !== "object") return PUBLIC_OFF;
    if (j.state === "full" || j.state === "closed") return { state: j.state };
    if (j.state === "open" && typeof j.code === "string" && /^i[A-Za-z0-9_-]{26}$/.test(j.code) && count(j.left) &&
        j.left > 0 && count(j.limit) && j.limit >= j.left)
      return { state: "open", code: j.code, left: j.left, limit: j.limit };
    return PUBLIC_OFF;
  }
  // Ask the door again, one ask at a time. An answer that differs from the last is told to the page
  // (kscope:public-invite), so an open Welcome draws its bar again.
  function askPublic() {
    if (!STAMPED || REGISTRATION !== "invite" || typeof fetch !== "function") return Promise.resolve(publicNow);
    if (!publicAsk) {
      publicAsk = fetch("api/public_invite", { cache: "no-store" })
        // a door too busy to answer (429, 5xx) keeps the last answer, as a lost connection does; a refusal is off
        .then((r) => (r.ok ? r.json().then(publicRead) : r.status === 429 || r.status >= 500 ? publicNow : PUBLIC_OFF))
        .catch(() => publicNow)
        .then((p) => {
          publicAsk = null;
          const moved = JSON.stringify(p) !== JSON.stringify(publicNow);
          publicNow = p;
          if (moved) document.dispatchEvent(new CustomEvent("kscope:public-invite"));
          return p;
        });
    }
    return publicAsk;
  }
  // A link to the public invite, saying `words` (Register unless given), with the classes `cls` besides its own: the
  // door's join page with the code after "#", as `kernelgod invite` prints an invite's link. A tab that holds an
  // invite already gets the page's own Register instead (data-pv="join"), which opens its form in the Welcome.
  function publicLinkHtml(words, cls) {
    const own = !publicJoin();
    return '<a class="' + (own ? "" : "ks-wc-gb-join") + (cls ? " " + cls : "") + '"' + (own ? ' data-pv="join"' : "") +
      ' href="' + esc(doorUrl("join") + (own ? "" : "#" + publicNow.code)) + '">' + esc(words || "Register") + "</a>";
  }
  // The marker and the dialog offer Register while the public invite is open, so both are drawn again when the door's
  // answer changes: the marker now, and the dialog at its next opening (ask), so one that is open keeps its words
  // until it is closed.
  document.addEventListener("kscope:public-invite", () => {
    const host = document.getElementById("ksVisitor");
    if (host && on() && !line()) { host.textContent = ""; paintMarker(); }
    dlgStale = true;
  });
  askPublic();

  // ------------------------------------------------------------------ live visitor state (temporary accounts)
  // On a door that offers temporary accounts (data-kg-temporary="1"), the page asks GET api/visitor_state at load and
  // each time Welcome or the sign-in dialog opens so overload, full seats, paused sign-ups or low disk disable the
  // start action with the reason in the Welcome section or the sign-in dialog's hover tip. Strictly gated on STAMPED &&
  // TEMPORARY so preview_build.py (which records the preview without data-kg-temporary) never sends this GET.
  const offersTemporary = () => STAMPED && TEMPORARY && !line();
  const VISITOR_INIT = Object.freeze({ offered: TEMPORARY, available: TEMPORARY, reason: "", code: "" });
  let visitorNow = VISITOR_INIT, visitorAsk = null, visitorGen = 0, makingTemp = false;
  function visitorRead(j) {
    if (!j || typeof j !== "object") return visitorNow;
    const offered = j.temporary_offered !== false;
    const available = offered && j.temporary_available !== false;
    return { offered, available, challenge: j.temporary_challenge === true,
      reason: available ? "" : String(j.reason || ""), code: available ? "" : String(j.code || "") };
  }
  function setVisitorState(next) {
    visitorGen++;
    if (JSON.stringify(next) === JSON.stringify(visitorNow)) {
      paintDialogTemp();
      planRecheck();
      return;
    }
    visitorNow = next;
    paintDialogTemp();
    planRecheck();
    document.dispatchEvent(new CustomEvent("kscope:visitor-state"));
  }
  // While a box that offers the account is open and says no for a reason that clears within minutes (a full room, a
  // busy box, or the studio's sign-ups of the last minute), the page asks again every half minute, at most
  // RECHECK_TRIES times after each opening or press, so a seat that frees turns the button back on without a reopen. A
  // box the Welcome opened by itself on a first visit and left on screen stops asking after those tries, a closed box
  // asks nothing (opening it asks again), and a hidden tab only waits.
  const RECHECK_MS = 30000, RECHECK_TRIES = 4;
  const RECHECK_CODES = ["seats_full", "network_full", "box_busy", "signup_limited"];
  let recheck = 0, rechecks = 0;
  const boxOpen = () => !!((dlg && dlg.open) || (createDlg && createDlg.open) ||
    (window.KWelcome && KWelcome.isOpen && KWelcome.isOpen()));
  function planRecheck() {
    if (typeof setTimeout !== "function") return;
    if (recheck) clearTimeout(recheck);
    recheck = 0;
    if (visitorNow.available || !RECHECK_CODES.includes(visitorNow.code) || rechecks >= RECHECK_TRIES ||
        !offersTemporary()) return;
    recheck = setTimeout(() => {
      recheck = 0;
      if (!boxOpen()) return;
      if (document.hidden) planRecheck();
      else askVisitorState(true);
    }, RECHECK_MS);
  }
  // `again`: the recheck's own ask, which counts against RECHECK_TRIES; every other ask (a box opening) starts the
  // count afresh
  function askVisitorState(again) {
    rechecks = again === true ? rechecks + 1 : 0;
    if (!offersTemporary() || typeof fetch !== "function") return Promise.resolve(visitorNow);
    // an opening asks afresh, never taking an answer begun before it, which may say what was true before the owner
    // opened sign-ups again (the confirm read); that earlier answer is then dropped by its generation
    if (again !== true) visitorAsk = null;
    if (!visitorAsk) {
      const gen = ++visitorGen;
      const asking = fetch("api/visitor_state", { cache: "no-store" })
        .then((r) => {
          if (r.ok) return r.json().then(visitorRead, () => visitorNow);
          if (r.status === 503) {
            return r.json().then(
              (j) => ({ offered: true, available: false,
                        reason: (j && typeof j.error === "string" && j.error) ||
                          "The studio is busy right now. Try again in a few minutes.",
                        code: (j && typeof j.code === "string" && j.code) || "box_busy" }),
              () => ({ offered: true, available: false,
                       reason: "The studio is busy right now. Try again in a few minutes.", code: "box_busy" }));
          }
          return visitorNow;
        })
        .catch(() => visitorNow)
        .then((st) => {
          // an ask a press set aside (makeTemporary) clears nothing of the ask made after it
          if (visitorAsk === asking) visitorAsk = null;
          if (gen !== visitorGen) {
            planRecheck();                  // a timer whose ask was set aside plans the next one
            return visitorNow;
          }
          setVisitorState(st);
          return st;
        });
      visitorAsk = asking;
    }
    return visitorAsk;
  }
  askVisitorState();

  // QUIET is read as the words now shown, since the panes compare an error to it (launchpaint.js planRefused)
  // NOT_PUBLIC is for the pages' longer words in the invite state (boundary.js, sasstransfer.js), so they say it alike
  window.KPreview = { ask, askIfPressed, refused, quietHtml, atlasHtml, linkHtml, doorUrl, paintMarker, builds, shares,
                      byInvite, appendNotPublic, NOT_PUBLIC, signUpHere, invite,
                      publicInvite: () => publicNow, publicSays, askPublic, publicLinkHtml, joinLink,
                      offersTemporary, visitorState: () => visitorNow, askVisitorState, makeTemporary,
                      temporaryParagraphs, openCreate, openLogin,
                      makingTemporary: () => makingTemp,
                      get QUIET() { return quiet(); }, readForms: READ_FORMS, readValues: READ_VALUES,
                      quietReads: QUIET_READS };
})();
