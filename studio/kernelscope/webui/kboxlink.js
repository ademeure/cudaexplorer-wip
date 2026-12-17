"use strict";
// kboxlink.js — window.KboxLink: "Your Modal GPU", the page's side (the bring-your-own-GPU design, sections 5, 6 and
// 9: the person's own KernelBox runs in their own Modal account, and this page in their browser is the only thing
// that can call it).
//
// - Setup. The setup dialog offers the install script (kbox_install.py from the serve's install cell) to copy or
//   download, filled with this browser's waiting setup id (FILLED_FOR). The script prints a code, <host>/<code>, for
//   the person to paste, and a link, <this page>#kbox-link=<host>/<code>/<setup id>, which the person may open
//   instead. This file reads that link as the page loads and wipes it with history.replaceState before the page
//   sends anything. It takes the link only when this browser holds that waiting setup id, so a link opened in
//   another browser links nothing there. A paste of the code, or of the whole link, links too. Either way it makes an ECDSA P-256 key that cannot be exported and
//   swaps the code once at <kbox>/page/v1/link for its key's id. The key and the KernelBox origin live only in this
//   origin's IndexedDB, never in a cookie, so the server never sees them; a reopened page reconnects with a signed
//   /page/v1/status, and its other tabs hear of a new link over a BroadcastChannel.
// - Signed calls. Every other KernelBox request is signed over (method, origin, path, key id, time, nonce, body
//   digest), and for the router process that last answered (its boot id) once one has said it; a `stale` refusal carries
//   KernelBox's clock and boot id, which fix this tab's offset and boot id for one more try (studio/kernelbox/docs/PAGE_LINK.md in
//   KernelBox). An installed router from before boot ids says none, so this tab signs for it as before.
// - GPU ops. With Your Modal GPU on, kssession.js hands each op the serve relays to runStamped: a fresh job id rides
//   the request, the reply is NDJSON, and each kbox_call line whose job id is that request's own runs through
//   <kbox>/page/v1/call. Its answer goes back to the serve in parts of at most 4 MiB, in order. A stream that ends
//   without its result line leaves the runs it started uncollected, and only this page can reach that KernelBox, so
//   it cancels them. The result line is the op's own reply, so the rest of the page reads it as before.
// - Capabilities. With Your Modal GPU on, phased timing and raw power readings are offered by the person's own
//   KernelBox's server_status, not the serve's (capsBlocks, laid over the status by PanesBase.overlayStatus).
// - The person's own GPU controls. The warm pools, the queue, keep-warm, cancel, the daily limit and Disconnect's stop
//   are KernelBox's signed /page/v1/gpu route, called only by this page's own UI (gpuState and the calls after it),
//   never by a relayed call, and callOnce refuses any tool the relay does not list.
// The GPU chip (boundary.js) draws the toggle, the chip's face and the popover's rows from view() and gpuState(); this
// file draws the setup dialog and its connected state (the limit, the browsers, Disconnect).
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root && root.document) {
    root.KboxLink = api;
    api.install(root);
  }
})(typeof window !== "undefined" ? window : null, function () {
  const CHANNEL = "kscope-kbox", SIGN_CTX = "kbox-page-v1";
  const STATUS_TIMEOUT_MS = 15000, LINK_TIMEOUT_MS = 20000, REVOKE_TIMEOUT_MS = 8000;
  const CALL_MAX_S = 120;                        // Modal ends a web request at 150 s (INTERFACE.md section 1)
  const WARM_TIMEOUT_S = 120, WARM_POLL_MS = 2000;   // Start a GPU: its boot, then its pool's status every 2 s
  const STATUS_TRIES = 5, STATUS_RETRY_MS = 3000;    // the serve's first status read, until it answers
  // A signed request is signed again after a `stale` refusal once, and a second time only when the refusal named another
  // router process than the one it was signed for, as two routers answering in turns during a deploy do.
  const MAX_RESIGNS = 2;
  const PART = 4 * 1024 * 1024, MAX_PARTS = 24;  // the serve's answer route (INTERFACE.md section 2)
  const SUBMIT_MAX = 1024 * 1024;                // a submit_cubin_batch answer past this is refused there
  const PART_TIMEOUT_MS = 120 * 1000;            // one part's upload, 4 MiB at about 0.3 Mbit/s
  // A part the person's request rate refused (429 too_fast, serve/person_rate.py) is sent again after the wait its
  // Retry-After names, at most this many times a part and waiting at most this long each time, so the answer of a run
  // already paid for still goes when the person's other tabs and agents have spent their bucket.
  const TOO_FAST_TRIES = 5, TOO_FAST_WAIT_MAX_S = 30;
  // the install script's daily GPU spend limit, and the most it takes, which is its ceiling on what this page may set
  const DEFAULT_USD = 5, MAX_USD = 100;
  // The tools a person's own KernelBox runs for a page (KernelBox page_link.PAGE_TOOLS), as kbox_client.RELAYED_TOOLS
  // restates them (tests/test_relayed_tools_mirror.py pins the three lists together). A relayed call that names any
  // other tool is refused here and never signed, whatever the serve streamed.
  const RELAYED_TOOLS = Object.freeze(["run_cubin_batch", "submit_cubin_batch", "batch_status", "batch_result",
    "batch_cancel", "profile_cubin", "server_status", "gpu_queue", "gpu_catalog", "gpu_warm"]);
  // The GPU route's waits (studio/kernelbox/docs/PAGE_LINK.md "The GPU route"): a status reads every pool, a stop answers within about
  // 45 s, and the route ends any action at 90 s. The queue read is the gpu_queue page tool, which reads only memory.
  const GPU_STATUS_MS = 30000, GPU_ACT_MS = 60000, GPU_STOP_MS = 95000, QUEUE_TIMEOUT_S = 15;
  const UPDATE_TEXT = "Your KernelBox needs an update to change this.";
  const STOP_UPDATE_TEXT = "Your KernelBox needs an update to stop a warm GPU.";
  // The name of the GPU the serve's owner provides, the first choice of Runs on: the box's own board or the owner's
  // shared KernelBox. Every page text that names it reads this one constant (boundary.js, sweeppane.js, the rows here),
  // so a rename is this line.
  const INCLUDED_GPU = "Included GPU";
  const BYE = "This browser is disconnected.";
  // Disconnect's time bounds are fixed facts, never a window this tab read before: a pool cut to Modal's 2 s floor
  // stops about 35 s after that (its stop lag), including a boot Modal starts late, and the longest keep-warm
  // a KernelBox takes is 10 min.
  const STOPS_NOTE = "Any GPU still up, or one Modal starts late, stops within about 40 s.";
  const UP_TO = "10 min";
  const UV_URL = "https://docs.astral.sh/uv/getting-started/installation/";
  const LEAD = "Run this page's GPU work on a KernelBox, a small server in your own Modal account. Modal bills you, " +
    "and this server never sees your Modal login.";
  const FIRST_RUN = "The first time, it asks you to log in to Modal and puts KernelBox in your Modal account, " +
    "which takes about 2 minutes. After that it takes seconds. Then it gives you a code to paste below.";
  // Setting up Your Modal GPU runs the install script on the person's own machine, so this line says how, with the
  // command marked as one they type in their own terminal (tests/test_no_cli_hints.py: OWN_TERMINAL). The step offers
  // the script itself, copied or downloaded, and no other command. Markup, so it goes into the page unescaped.
  const SCRIPT_NOTE_HTML = 'Save it as kbox_install.py and run it with <code class="own-terminal">uv run kbox_install.py</code>';
  const STEP1 = "Get the install script.", SCRIPT_FILE = "kbox_install.py";
  const DROPPED = "The connection to your GPU dropped, so this job stopped.";
  const ENDED = "This job ended in this tab, so this step was not sent to your GPU.";
  // how long Disconnect waits for the relayed calls in flight before it revokes their key
  const DISCONNECT_WAIT_MS = 10000;
  const PAGE_FAILED = "This page failed while it ran this step on your GPU. Reload the page to try again.";
  // Phased timing and raw power readings, from the person's own KernelBox's server_status, asked again CAPS_TTL_MS
  // after an answer; a failed ask keeps an answer it had and asks again after CAPS_RETRY_MS, and with none it backs off
  // and says unavailable once the backoff reaches its cap.
  const CAPS_TIMEOUT_S = 30, CAPS_TTL_MS = 600 * 1000, CAPS_RETRY_MS = 60 * 1000;
  const CAPS_BACKOFF_MS = 5 * 1000, CAPS_BACKOFF_MAX_MS = 300 * 1000;
  const PHASED_CAP = "run_cubin_phased_timing", PHASED_SCHEMA = "kbox-phased@1", POWER_CAP = "run_cubin_power_samples";

  // ---- pure helpers (node-testable) ----
  function b64url(bytes) {
    const u = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    let s = "";
    for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]);
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  function unb64url(text) {
    const s = String(text).replace(/-/g, "+").replace(/_/g, "/");
    const bin = atob(s + "===".slice((s.length + 3) % 4));
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const B64URL = /^[A-Za-z0-9_-]+$/;
  const isCode = (c) => typeof c === "string" && c.length === 43 && B64URL.test(c);
  const isSetupId = (c) => typeof c === "string" && c.length === 22 && B64URL.test(c);
  const isBootId = isSetupId;                    // a router's boot id is 16 random bytes too
  // A KernelBox origin is https://<label>.modal.run, or https://<label>.<region>.modal.run as Modal serves some
  // workspaces, nothing else: no port, no user, no path, no query, no deeper name.
  const KBOX_HOST = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)?\.modal\.run$/;
  function kboxOrigin(value) {
    const raw = String(value == null ? "" : value).trim();
    if (!/^https:\/\/[^/?#]+\/?$/i.test(raw)) return null;
    let u;
    try { u = new URL(raw); } catch (e) { return null; }
    if (u.protocol !== "https:" || u.username || u.password || u.port || u.search || u.hash) return null;
    if (u.pathname !== "/" || !KBOX_HOST.test(u.hostname)) return null;
    return "https://" + u.hostname;
  }
  // "<host>/<code>" or "<host>/<code>/<setup id>" -> {kbox, code, setup?} or {error}
  function parseHostCode(text, withSetup) {
    let rest = String(text);
    if (/^[a-z][a-z0-9+.-]*:/i.test(rest)) {
      if (!/^https:\/\//i.test(rest)) return { error: "bad_kbox" };
      rest = rest.slice("https://".length);
    }
    const parts = rest.split("/");
    if (parts.length !== (withSetup ? 3 : 2)) return { error: withSetup ? "bad_link" : "bad_paste" };
    const kbox = kboxOrigin("https://" + parts[0]);
    if (!kbox) return { error: "bad_kbox" };
    if (!isCode(parts[1])) return { error: "bad_code" };
    if (withSetup && !isSetupId(parts[2])) return { error: "bad_link" };
    return withSetup ? { kbox, code: parts[1], setup: parts[2] } : { kbox, code: parts[1] };
  }
  // The link's # part: null when it is not a link (the page's own routes use the hash too), else
  // {kbox, code, setup} or {error}.
  function parseLink(hash) {
    const h = String(hash || "").replace(/^#/, "");
    if (!/^kbox-link=/.test(h)) return null;
    let v;
    try { v = decodeURIComponent(h.slice("kbox-link=".length)); } catch (e) { return { error: "bad_link" }; }
    return parseHostCode(v, true);
  }
  // What the person pasted into the dialog: null when it is empty, else {kbox, code[, setup]} or {error}. The script
  // prints <host>/<code> and the whole link; a whole link is read only when it is this page's own (`pageUrl`).
  function parsePaste(text, pageUrl) {
    const t = String(text == null ? "" : text).trim();
    if (!t) return null;
    if (/\s/.test(t)) return { error: "bad_paste" };
    const at = t.indexOf("#");
    if (at >= 0) {
      if (at > 0 && t.slice(0, at) !== String(pageUrl || "")) return { error: "bad_link" };
      return parseLink(t.slice(at)) || { error: "bad_link" };
    }
    return parseHostCode(t, false);
  }
  // With a boot id (the router process it is signed for), a ninth line holds it; without one, the text a router from
  // before boot ids checks.
  function signedText(method, origin, path, keyId, time, nonce, bodyHash, boot) {
    const lines = [SIGN_CTX, String(method).toUpperCase(), String(origin).toLowerCase(), path, keyId, String(time),
                   nonce, bodyHash];
    if (boot) lines.push(boot);
    return lines.join("\n");
  }
  // "Firefox on Linux": the name a key carries in the KernelBox's list of browsers.
  function browserLabel(ua) {
    ua = String(ua || "");
    const name = /Edg\//.test(ua) ? "Edge" : /OPR\//.test(ua) ? "Opera" : /Firefox\//.test(ua) ? "Firefox"
      : /Chrome\//.test(ua) ? "Chrome" : /Safari\//.test(ua) ? "Safari" : "A browser";
    const os = /Android/.test(ua) ? "Android" : /iPhone|iPad|iPod/.test(ua) ? "iOS" : /CrOS/.test(ua) ? "ChromeOS"
      : /Windows/.test(ua) ? "Windows" : /Mac OS X|Macintosh/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "";
    return os ? name + " on " + os : name;
  }
  // The install cell the serve hands out, checked before its names go into the script.
  function validateInstallInfo(info) {
    const sha = String((info && info.bundle_sha256) || "");
    if (!/^[0-9a-f]{64}$/.test(sha)) throw new Error("no bundle identity");
    const path = String((info && info.bundle_path) || "");
    if (!/^kbox\/bundle\/[0-9a-f]{64}\/[0-9a-f]{64}\.tar\.gz$/.test(path) || path.slice(-71, -7) !== sha)
      throw new Error("no matching bundle");
    const ssha = String(info.script_sha256 || ""), spath = String(info.script_path || "");
    if (!/^[0-9a-f]{64}$/.test(ssha)) throw new Error("no script identity");
    if (!/^kbox\/script\/[0-9a-f]{64}\/[0-9a-f]{64}\/kbox_install\.py$/.test(spath) || spath.slice(-80, -16) !== ssha)
      throw new Error("no matching script");
    if (typeof info.script !== "string" || !info.script) throw new Error("no script");
    return true;
  }
  // The script's and the bundle's addresses: under the serve's root (`base`, the page's folder; the origin itself on
  // a root serve).
  const under = (base, path) => String(base).replace(/\/+$/, "") + "/" + path;
  const bundleOf = (cell, base) => under(base, cell.bundle_path);
  // The script with its FILLED_ lines filled, so `uv run kbox_install.py` needs no arguments.
  function fillScript(script, pageUrl, bundleUrl, setupId, usd) {
    const put = (s, name, empty, value) => s.replace(new RegExp("^" + name + " = " + empty + "[ \\t]*$", "m"),
      () => name + " = " + JSON.stringify(value));
    let s = String(script);
    s = put(s, "FILLED_PAGE", '""', String(pageUrl));
    s = put(s, "FILLED_BUNDLE", '""', String(bundleUrl));
    s = put(s, "FILLED_FOR", '""', String(setupId));
    return put(s, "FILLED_USD_PER_DAY", String(DEFAULT_USD), Number(usd));
  }
  // An answer's UTF-8 bytes in parts of at most 4 MiB.
  function answerParts(text) {
    const bytes = new TextEncoder().encode(String(text));
    const out = [];
    for (let at = 0; at < bytes.length || !out.length; at += PART) out.push(bytes.slice(at, at + PART));
    return out;
  }
  // The submission ids in a KernelBox result, wherever they sit in its first few levels.
  function submissionIds(v, depth, out) {
    out = out || new Set();
    if (!v || typeof v !== "object" || (depth || 0) > 4 || out.size >= 16) return out;
    for (const k of Object.keys(v)) {
      if (k === "submission_id" && typeof v[k] === "string" && v[k]) out.add(v[k]);
      else submissionIds(v[k], (depth || 0) + 1, out);
    }
    return out;
  }
  // A refusal code as the serve takes it in an answer: a lowercase letter, then letters, digits, _ and -.
  function codeWord(c) {
    const w = String(c || "").toLowerCase().replace(/[^a-z0-9_-]/g, "_").slice(0, 64);
    return /^[a-z][a-z0-9_-]{0,63}$/.test(w) ? w : "page_kbox_refused";
  }
  // "5", "2.50": a limit as the person typed it, a spend to the cent.
  const usdText = (v) => (Number.isInteger(v) ? String(v) : Number(v).toFixed(2));
  function spendText(st) {
    if (!st || typeof st.usd_today !== "number" || !Number.isFinite(st.usd_today)) return "";
    const cap = typeof st.usd_per_day === "number" && Number.isFinite(st.usd_per_day)
      ? " of " + usdText(st.usd_per_day) : "";
    return st.usd_today.toFixed(2) + cap + " USD today";
  }
  // The line under the limit, or null on a KernelBox that names no ceiling (no cap, or one from before ceilings).
  function ceilingLine(st) {
    return st && finiteNum(st.usd_ceiling) ? "At most " + usdText(st.usd_ceiling) + " USD a day." : null;
  }
  // What a spent limit's refusal says: KernelBox's own words, which name the limit and what is left, unless they are
  // written for an operator.
  function budgetWords(j) {
    if (!j || typeof j !== "object" || typeof j.error !== "string" || !j.error) return "";
    const hint = typeof j.hint === "string" ? j.hint : "";
    if (/KBOX_/.test(j.error + hint)) return "";
    return j.error + "." + (hint ? " " + hint + "." : "");
  }
  // The section 6 table: what the page says, and the buttons under it, for each thing that went wrong.
  const ACTS = {
    again: "Get the script again", retry: "Try again", setup_again: "Get the script to set it up again",
    update: "Get the script to update it",
    connect_again: "Connect again", new_limit: "Get the script with a new limit", server: "Use the " + INCLUDED_GPU,
    copy_link: "Copy the link", change_limit: "Change the limit", disconnect_anyway: "Disconnect anyway",
    stop_again: "Try again",
  };
  function errorRow(code, ctx) {
    ctx = ctx || {};
    switch (code) {
      case "bad_code": return { text: "This link was used already or is more than 5 minutes old.", acts: ["again"] };
      // setting it up again links again, which also mends a tab whose KernelBox went back to one from before boot ids
      case "unreachable": return { text: "Your KernelBox didn't answer. Modal may have stopped or removed it. If it " +
                                   "keeps not answering, set it up again.", acts: ["retry", "setup_again"] };
      case "bundle": return { text: "Your KernelBox runs a different version from this page.", acts: ["update"] };
      case "unknown_key": return { text: "This browser isn't connected any more.", acts: ["connect_again", "server"] };
      case "budget": return { text: ctx.said || "Today's GPU spend limit" + (ctx.limit != null ? " (" + usdText(ctx.limit) +
        " USD)" : "") + " is reached. It resets at 00:00 UTC.", acts: ["change_limit", "new_limit"] };
      case "storage": return { text: "This browser can't keep the connection, for example in a private window.",
                               acts: ["retry", "server"] };
      case "dropped": return { text: DROPPED, acts: [] };
      case "answer_too_large": return { text: "This run's results are larger than your GPU can send through this " +
        "page" + (ctx.mib ? " (" + ctx.mib + " MiB)" : "") + ".", acts: ["server"] };
      case "wrong_browser": return { text: "This link is for the browser where you started setup. Open it there, " +
        "or paste it into that browser's dialog.", acts: ["copy_link"] };
      case "busy": case "unavailable": return { text: "Your KernelBox is busy for a moment.", acts: ["retry"] };
      case "timeout": return { text: "This step took longer than your KernelBox can answer in one request.",
                               acts: ["server"] };
      case "no_setup": return { text: "This server can't set up your own Modal GPU.", acts: [] };
      case "not_started": return { text: "The GPU didn't start within 2 minutes. Start it again, or choose " +
                                   "another GPU.", acts: [] };
      case "insecure": return { text: "Your Modal GPU needs this page on an https address.", acts: [] };
      case "bad_paste": return { text: "That isn't what the script printed. Paste the code it gave you, like " +
        "name.modal.run/code.", acts: [] };
      case "bad_kbox": return { text: "That doesn't name a KernelBox on modal.run.", acts: [] };
      case "bad_link": return { text: "That link isn't whole. Paste the code the script gave you instead.", acts: [] };
      case "server_only": return { text: (ctx.op && /^compileiq_/.test(ctx.op) ? "CompileIQ" : "This step") +
                                   " runs only on the " + INCLUDED_GPU + ".", acts: ["server"] };
      case "other_kbox": return { text: "This browser is connected to another KernelBox. Disconnect it first.",
                                  acts: [] };
      default: return { text: "Your KernelBox refused this step (" + codeWord(code) + ").", acts: [] };
    }
  }
  // KernelBox's refusal codes as the rows above name them.
  function rowCode(code, http) {
    if (code === "stale") return "unreachable";
    if (code === "timeout" || code === "page_call_timeout") return "timeout";
    return code || "unreachable";
  }
  const isObj = (v) => !!v && typeof v === "object" && !Array.isArray(v);
  const NO_ANSWER = new Set(["unreachable", "timeout", "stale", "call_ended", "page_call_timeout"]);
  // "5 min", "90 s": a keep-warm window as the GPU chip's choices name it (settings.js keepWarmLabel).
  function windowText(s) {
    const n = Math.round(Number(s));
    return n % 60 || n === 0 ? n + " s" : n / 60 + " min";
  }
  const finiteNum = (v) => typeof v === "number" && Number.isFinite(v);
  // The page's words for a refused /page/v1/gpu action, by its code, because KernelBox's own words name its settings
  // and the install script's flags. ctx: {limit, ceiling} in USD, and `seconds`, the keep-warm asked for or, for a
  // stop asked again too soon, the wait. The limit's words fit one line of the connected state at a phone's width,
  // where its button has a line of its own.
  function gpuRefusal(action, code, ctx) {
    ctx = ctx || {};
    const usd = (v) => (finiteNum(v) ? usdText(v) + " USD" : "");
    if (code === "unknown_key") return errorRow("unknown_key").text;
    if (action === "limit") {
      switch (NO_ANSWER.has(code) || !code ? "unreachable" : code) {
        case "not_found": return UPDATE_TEXT;
        case "unreachable": return "Your KernelBox didn't answer.";
        case "busy": case "unavailable": return "Your KernelBox is busy. Try again.";
        case "above_ceiling": return usd(ctx.ceiling) ? "Your KernelBox allows at most " + usd(ctx.ceiling) + " a day."
          : "Your KernelBox allows less than that a day.";
        case "limit_out_of_range": return "The daily limit must be more than 0 USD.";
        case "no_cap": return "Your KernelBox has no daily limit to change.";
        default: return "Your KernelBox refused this (" + codeWord(code) + ").";
      }
    }
    if (code === "not_found") return action === "stop_warm" ? STOP_UPDATE_TEXT : UPDATE_TEXT;
    const undone = { keep_warm: "the keep-warm was not changed", cancel: "the run was not cancelled",
                     stop_warm: "the GPU was not stopped" }[action];
    if (NO_ANSWER.has(code) || !code) return "Your KernelBox didn't answer" + (undone ? ", so " + undone : "") + ".";
    if (code === "busy" || code === "unavailable")
      return "Your KernelBox is busy for a moment" + (undone ? ", so " + undone : "") + ". Try again.";
    switch (action + " " + code) {
      case "keep_warm budget": return (finiteNum(ctx.seconds) ? windowText(ctx.seconds) + " of keep-warm"
        : "That keep-warm") + " would pass today's limit" + (usd(ctx.limit) ? " (" + usd(ctx.limit) + ")" : "") +
        ". Choose a shorter one or raise the limit.";
      case "keep_warm gpu_type_not_offered": return "Your KernelBox doesn't offer this GPU type.";
      case "keep_warm keep_warm_out_of_range": return "Choose a whole number of seconds from 0 to 600.";
      case "keep_warm unsupported": return "Your KernelBox's GPU keeps no warm window.";
      case "cancel unknown_id": return "This run has finished already.";
      case "cancel not_cancellable": return "This run can't be cancelled from here. It finishes by itself.";
      case "cancel not_stoppable": return "This run can't be stopped part way, so it finishes by itself.";
      case "stop_warm pool_busy": return "Your runs are on this GPU, so it was not stopped.";
      case "stop_warm stop_rate_limited": return "A stop was asked a moment ago. Try again in " +
        (finiteNum(ctx.seconds) && ctx.seconds > 0 ? Math.ceil(ctx.seconds) + " s." : "a minute.");
      case "stop_warm gpu_type_not_offered": return "Your KernelBox doesn't offer this GPU type.";
      case "stop_warm unsupported": return "This GPU keeps no warm containers to stop.";
      default: return "Your KernelBox refused this (" + codeWord(code) + ").";
    }
  }
  // What Disconnect says from stop's reply `j` (or its refusal), and only what that reply says: it names the keep-warm
  // windows it turned off and the runs it cancelled, never a container it did not stop, and its time bounds are the
  // fixed ones above. `name` names a GPU type. -> {go: whether Disconnect goes on, warn, text, bad: the part of the
  // text that warns (the rest is what worked), and for one that does not go on, anyway and anywayBad: the same once
  // "Disconnect anyway" goes on}. A KernelBox that did not answer or refused the stop stopped nothing, and one that
  // could not turn a keep-warm off left that GPU up, so each waits for "Try again" or "Disconnect anyway".
  function stopOutcome(j, name) {
    name = name || String;
    const the = (gts) => {
      const n = gts.map((gt) => "the " + name(gt));
      return n.length < 3 ? n.join(" and ") : n.slice(0, -1).join(", ") + " and " + n[n.length - 1];
    };
    if (!isObj(j) || j.ok !== true) {
      const code = isObj(j) ? j.code : null;
      const text = "Nothing was stopped on your KernelBox. Runs already sent will finish, and a warm GPU may stay up " +
        "for up to " + UP_TO + " after its last run.";
      // an old KernelBox can't stop anything, and one that no longer knows this browser has nothing of it to stop
      if (code === "not_found" || code === "unknown_key")
        return { go: true, warn: true, text: text + " " + BYE, bad: text };
      return { go: false, warn: true, text, bad: text, anyway: text, anywayBad: text };
    }
    const cut = (Array.isArray(j.keep_warm) ? j.keep_warm : [])
      .filter((k) => isObj(k) && typeof k.gpu_type === "string").map((k) => k.gpu_type);
    const runs = Number.isInteger(j.cancelled) && j.cancelled > 0 ? j.cancelled : 0;
    const left = Array.isArray(j.not_stopped) ? j.not_stopped.length : 0;
    const failed = (Array.isArray(j.failed) ? j.failed : [])
      .filter((f) => isObj(f) && typeof f.gpu_type === "string").map((f) => f.gpu_type);
    const ran = runs + " run" + (runs === 1 ? "" : "s");
    const out = [cut.length ? "Turned off keep-warm on " + the(cut) + (runs ? (cut.length > 1 ? ", and" : " and") +
                                " cancelled " + ran : "") + "."
      : runs ? "Cancelled " + ran + "." : left || failed.length ? "" : "Nothing was running on your GPU."];
    // a run left going stops its GPU about 40 s after it ends, unless a keep-warm left on holds that GPU longer
    const leftText = !left ? "" : left + (runs ? " other" : "") + (left === 1
      ? " run couldn't be cancelled and will finish on its own" +
        (failed.length ? "." : "; its GPU stops within about 40 s after it ends.")
      : " runs couldn't be cancelled and will finish on their own" +
        (failed.length ? "." : "; their GPUs stop within about 40 s after they end."));
    if (failed.length) {
      // the link is kept: Try again may turn it off, and Disconnect anyway leaves it on for up to the longest window
      const one = failed.length === 1, off = "Keep-warm on " + the(failed) + " couldn't be turned off";
      const later = off + ", so " + (one ? "its GPU" : "those GPUs") + " may stay up for up to " + UP_TO + " after " +
        (one ? "its" : "their") + " last run.";
      const head = out.concat([leftText]).filter(Boolean).map((t) => t + " ").join("");
      return { go: false, warn: true, text: head + off + ".", bad: off + ".", anyway: head + later, anywayBad: later };
    }
    if (left) return { go: true, warn: true, bad: leftText,
                       text: out.concat([leftText, BYE]).filter(Boolean).join(" ") };
    out.push(STOPS_NOTE, BYE);
    return { go: true, warn: false, text: out.filter(Boolean).join(" ") };
  }
  // The refusals about the link itself rather than a tool's own (rowCode's words for KernelBox's codes).
  const LINK_CODES = new Set(["unreachable", "unknown_key", "budget", "busy", "unavailable", "timeout",
                              "bad_signature", "replayed", "insecure", "storage"]);
  // by code points, so a cut never leaves half a surrogate pair, which the serve would refuse as an answer
  const clip = (t) => Array.from(String(t)).slice(0, 4000).join("");
  // A stamped op's failing code or stage -> its section 6 row. The serve's relay ends a call that waited too long
  // (page_gpu_no_answer), whose request ended (page_gpu_ended) or whose page went (page_gpu_gone).
  const SPENDS = new Set(["run_cubin_batch", "submit_cubin_batch", "profile_cubin"]);
  const OP_ROWS = { budget: "budget", answer_too_large: "answer_too_large", page_call_timeout: "timeout",
                    page_gpu_no_answer: "timeout", page_gpu_ended: "dropped", page_gpu_gone: "dropped",
                    unreachable: "unreachable", unknown_key: "unknown_key", page_gpu_op: "server_only" };
  const RELAY_ENDS = new Set(["page_gpu_no_answer", "page_gpu_ended", "page_gpu_gone"]);
  const RELAYED = new Set(RELAYED_TOOLS);
  // Python's truth of a JSON value, as the serve tests a reply's `error`: an empty text, list or object is none
  const pyTrue = (v) => (Array.isArray(v) ? v.length > 0 : isObj(v) ? Object.keys(v).length > 0 : !!v);
  const marked = (block) => Object.assign(block, { kernelbox: "page" });
  // Python's repr of a JSON value, as the serve words a schema it does not read (serve/status.py, `!r`)
  function pyRepr(v) {
    if (typeof v === "string") {
      const q = v.includes("'") && !v.includes('"') ? '"' : "'";
      const esc = { "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t" };
      return q + v.replace(/[\\\n\r\t]/g, (c) => esc[c]).split(q).join("\\" + q) + q;
    }
    if (v === undefined || v === null) return "None";
    if (typeof v === "boolean") return v ? "True" : "False";
    return typeof v === "number" ? String(v) : JSON.stringify(v);
  }
  // {kept: the two capability values, why: null} from a server_status reply, or {kept: null, why}
  function capsKept(reply) {
    if (!isObj(reply) || reply.ok === false || pyTrue(reply.error))
      return { kept: null, why: "the KernelBox server answered its status with an error" };
    if (!isObj(reply.capabilities)) return { kept: null, why: "the KernelBox server's status carried no capabilities" };
    const kept = {};
    for (const k of [PHASED_CAP, POWER_CAP]) if (k in reply.capabilities) kept[k] = reply.capabilities[k];
    return { kept: JSON.parse(JSON.stringify(kept)), why: null };
  }
  // The status's two blocks from kept capability values, by the serve's own rule (serve/status.py
  // phased_timing_block and power_samples_block), each marked as this page's KernelBox's ("kernelbox": "page").
  function keptBlocks(caps) {
    const spec = caps[PHASED_CAP];
    const phased = !isObj(spec) ? { unavailable: "the KernelBox server does not advertise " + PHASED_CAP +
                                                 ": its GPU workers run no phased timing" }
      : spec.schema !== PHASED_SCHEMA ? { unavailable: "the KernelBox server's phased timing schema is " +
          pyRepr(spec.schema).slice(0, 60) + ", and this CUDA Explorer reads " + PHASED_SCHEMA + " only" }
      : JSON.parse(JSON.stringify(spec));
    const power = caps[POWER_CAP] === true ? { raw: true }
      : { unavailable: "the KernelBox server does not advertise " + POWER_CAP + ": it returns no raw power readings" };
    return { phased_timing: marked(phased), power_samples: marked(power) };
  }
  function capsBlocks(reply) {
    const r = capsKept(reply);
    return r.kept ? keptBlocks(r.kept)
      : { phased_timing: marked({ unavailable: r.why }), power_samples: marked({ unavailable: r.why }) };
  }
  // NDJSON lines from a fetch Response body, one parsed object at a time; a line that is not JSON is skipped.
  async function* lines(res) {
    const parse = (l) => {
      const t = String(l).trim();
      if (!t) return null;
      try { return JSON.parse(t); } catch (e) { return null; }
    };
    if (!res.body || typeof res.body.getReader !== "function") {
      for (const l of (await res.text()).split("\n")) { const o = parse(l); if (o) yield o; }
      return;
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const o = parse(buf.slice(0, i));
          buf = buf.slice(i + 1);
          if (o) yield o;
        }
      }
      const o = parse(buf + dec.decode());
      if (o) yield o;
    } finally { reader.releaseLock(); }
  }
  // The op's HTTP status from a stream's result line.
  function statusOf(line) {
    // a reply with a body: 1xx, 204, 205 and 304 carry none, so a Response refuses them
    if (Number.isInteger(line.code) && line.code >= 200 && line.code <= 599 && ![204, 205, 304].includes(line.code))
      return line.code;
    const r = line.result;
    return r && typeof r === "object" && r.ok === false ? 500 : 200;
  }
  function jsonResponse(obj, status) {
    return new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  }

  // ---- the browser ----
  function install(win) {
    if (win.KboxLink && win.KboxLink.state) return win.KboxLink.state;
    const doc = win.document, cryptoObj = win.crypto, subtle = cryptoObj && cryptoObj.subtle;
    const KS = win.KSession;                     // kssession.js, loaded first: the choice, storage and fetch
    const enc = new TextEncoder();
    const raw = (KS && KS.raw) || win.fetch.bind(win);
    const api = win.KboxLink || {};
    // The link is wiped first, before the page sends anything, so it never reaches a log or history.
    const wipe = () => {
      try { win.history.replaceState(win.history.state, "", win.location.pathname + win.location.search); }
      catch (e) {}
    };
    const fromLink = parseLink(win.location.hash);
    if (fromLink) wipe();
    const S = {
      own: null,         // serve_mode.own_gpu from the status, or null where the serve does not relay
      statusRead: false, // the serve's status has answered
      link: null,        // {kbox, key_id, priv, label, linked_at, catalog, boot, offset} from IndexedDB
      read: false,       // the stored link has been read
      offset: 0,         // KernelBox's clock minus this tab's, in seconds
      boot: null,        // the boot id of the KernelBox router process that last named one (kept with the link)
      status: null,      // the last /page/v1/status reply
      phase: "none",     // none | linking | linked | connected | error
      err: null,         // {code, ctx}: the error row the chip, the popover and the dialog show
      linkErr: null,     // {code, ctx}: why the last link or paste did not connect (step 2's line)
      cell: null, cellErr: false,
      setup: null,       // this browser's waiting setup id
      foreign: null,     // a link for another browser's setup, kept for "Copy the link"
      keys: null, keysErr: null,
      arrivedAt: 0,      // when a link last arrived here or in another tab (performance.now())
      warm: null,        // {gpu, startedAt, ms, err} for step 3
      usd: DEFAULT_USD,
      lim: null,         // the connected state's limit: {busy, at, want} on the wire, then {ok} words or {err} row
      bye: null,         // Disconnect: {busy, at} while it stops the GPU, then {text[, acts]}: what it stopped or why
    };
    api.state = S;
    const chosen = () => !!(KS && KS.gpu && KS.gpu() === "own");
    const ownOn = () => !!(S.own && chosen());
    const idb = (mode, fn) => (KS && KS.tx ? KS.tx(mode, fn) : Promise.reject(new Error("no storage")));

    // -- tabs: a link made or forgotten in one tab is read again by the others
    const chan = typeof win.BroadcastChannel === "function" ? new win.BroadcastChannel(CHANNEL) : null;
    const tell = (what) => { try { if (chan) chan.postMessage(what); } catch (e) {} };
    if (chan) chan.onmessage = (ev) => {
      const m = ev.data || {};
      if (m.t !== "changed") return;
      reload().then(() => {
        if (!S.link) { S.phase = "none"; S.status = null; S.keys = null; paint(); return; }
        if (m.linked) S.arrivedAt = performance.now();
        // A link that arrived is the choice of the person's own GPU, which the linking tab stores just after it
        // tells, and this tab learns from a storage event that can come later. Waiting for it left this tab with
        // the link and no connection (phase "none" with the choice "own", once at load 250).
        if (m.linked || chosen()) refresh(); else paint();
      });
    };
    if (KS && KS.onChange) KS.onChange(() => paint());

    async function reload() {
      try {
        const link = await idb("readonly", (st) => st.get("link"));
        S.link = link && link.kbox && link.key_id && link.priv ? link : null;
      } catch (e) {
        S.link = null;
        // a browser that chose its own GPU and cannot read its link says so, rather than look disconnected
        if (KS && KS.gpu && KS.gpu() === "own") S.err = { code: "storage", ctx: {} };
      }
      // the boot id and the clock offset are the stored link's own, so a link to another KernelBox brings neither
      S.boot = S.link && isBootId(S.link.boot) ? S.link.boot : null;
      if (S.link && Number.isFinite(S.link.offset)) S.offset = S.link.offset;
      S.read = true;
    }
    // This browser's waiting setup id: made the first time setup opens, kept until a link with it arrives.
    async function setupId() {
      if (S.setup) return S.setup;
      let got = null;
      try { got = await idb("readonly", (st) => st.get("setup")); } catch (e) { got = null; }
      if (!(got && isSetupId(got.id))) {
        got = { id: b64url(cryptoObj.getRandomValues(new Uint8Array(16))), at: Date.now() };
        // an id storage did not keep would never match the link the script opens, so it is not offered
        try { await idb("readwrite", (st) => st.put(got, "setup")); }
        catch (e) { S.setupErr = true; setErr("storage"); return null; }
      }
      S.setupErr = false;
      S.setup = got.id;
      return S.setup;
    }
    async function storedSetup() {
      try { const g = await idb("readonly", (st) => st.get("setup")); return g && g.id; } catch (e) { return null; }
    }

    // -- the serve's status: whether it relays (serve_mode.own_gpu) and which ops it relays
    // `st` null: the serve gave no status (every read failed), so it relays nothing.
    function adoptStatus(st) {
      const og = st && st.serve_mode && isObj(st.serve_mode.own_gpu) ? st.serve_mode.own_gpu : null;
      const was = S.own;
      S.own = og;
      const first = !S.statusRead;
      S.statusRead = true;
      if (KS && KS.setOps) KS.setOps(og && og.ops, !!st);
      if (first || JSON.stringify(was) !== JSON.stringify(og)) paint();
      return og;
    }
    doc.addEventListener("kscope:status", (ev) => { if (ev.detail) adoptStatus(ev.detail); });
    const domReady = () => (doc.readyState === "loading"
      ? new Promise((r) => doc.addEventListener("DOMContentLoaded", r, { once: true })) : Promise.resolve());
    // A first read that fails is asked again a few times before the page counts the serve as relaying nothing, so
    // one blip never sends a chosen op to the Included GPU (ops wait for the list, kssession.js).
    const statusReady = domReady().then(async () => {
      const P = win.PanesBase;
      let st = P && P.probeStatus ? await P.probeStatus().catch(() => null) : null;
      for (let i = 0; !st && P && P.refreshStatus && i < STATUS_TRIES; i++) {
        await new Promise((r) => setTimeout(r, STATUS_RETRY_MS));
        if (S.statusRead) return;                        // a kscope:status read landed meanwhile
        st = await P.refreshStatus().catch(() => null);
      }
      if (!S.statusRead) adoptStatus(st);
    });

    // -- KernelBox: the exchange, then signed calls
    // A visitor's preview (preview.js) asks KernelBox nothing, even in a browser that stored its own GPU link. Every
    // call to it goes through kboxPost on the browser's own fetch (KSession.raw), around the preview's net, so the
    // refusal is here, in the one sender, and covers every caller: nothing is sent, and a call a visitor's press made
    // asks them to sign in, as the net does for a write (a timer's asks nothing).
    const previewing = () => !!(win.PanesBase && win.PanesBase.preview && win.PanesBase.preview());
    const previewRefusal = () => {
      if (win.KPreview) win.KPreview.askIfPressed();
      return { ok: false, code: "preview_sign_in", http: 0 };
    };
    async function sha256(bytes) { return new Uint8Array(await subtle.digest("SHA-256", bytes)); }
    async function kboxPost(origin, path, headers, body, timeoutMs, keepalive) {
      if (previewing()) return previewRefusal();
      let r;
      try {
        r = await raw(origin + path, { method: "POST", mode: "cors", credentials: "omit", cache: "no-store",
          referrerPolicy: "no-referrer", headers: Object.assign({ "Content-Type": "application/json" }, headers),
          body, keepalive: !!keepalive, signal: AbortSignal.timeout(timeoutMs) });
      } catch (e) {
        return { ok: false, code: e && e.name === "TimeoutError" ? "timeout" : "unreachable", http: 0 };
      }
      let j = null;
      try { j = await r.json(); } catch (e) {}
      // KernelBox refuses another page address with no CORS headers, so that reads as a network failure above
      if (!j || typeof j !== "object") j = { ok: false, code: "unreachable" };
      j.http = r.status;
      return j;
    }
    // `still`, when given, is asked right before each request goes, after the signing awaits, so a call whose op
    // ended while it was being signed is never sent.
    // It never throws: a key that cannot sign (storage cleared under it) reads as a KernelBox that did not answer.
    // S.silent: the last request sent got no answer from KernelBox (the connected state stops saying "Connected").
    function signed(path, obj, timeoutMs, link, still, keepalive) {
      return signedOnce(path, obj, timeoutMs, link, still, keepalive)
        .catch(() => ({ ok: false, code: "unreachable" }))
        .then((j) => {
          if (j.code !== "call_ended" && (link || S.link) && (!link || !S.link || link.key_id === S.link.key_id))
            S.silent = !(j.http > 0) || j.code === "unreachable";
          return j;
        });
    }
    async function signedOnce(path, obj, timeoutMs, link, still, keepalive) {
      link = link || S.link;
      // A tab whose browser now belongs to someone else (personstore.js) signs nothing more with the key it
      // still holds: whoever sits at it must not act on the first person's KernelBox. It is asked again before
      // each signature, a retry's too, since a sign-in can overtake the tab while a request is out.
      const taken = () => win.PersonStore && !win.PersonStore.mine();
      if (!link || taken()) return { ok: false, code: "unknown_key" };
      const body = enc.encode(JSON.stringify(obj || {}));
      const digest = b64url(await sha256(body));
      for (let tries = 0; ; tries++) {
        const time = Math.floor(Date.now() / 1000) + S.offset;
        const nonce = b64url(cryptoObj.getRandomValues(new Uint8Array(16)));
        const boot = S.boot;
        const text = signedText("POST", link.kbox, path, link.key_id, time, nonce, digest, boot);
        const sig = await subtle.sign({ name: "ECDSA", hash: "SHA-256" }, link.priv, enc.encode(text));
        if (still && !still()) return { ok: false, code: "call_ended" };
        if (taken()) return { ok: false, code: "unknown_key" };
        const headers = { "X-Kbox-Key": link.key_id, "X-Kbox-Time": String(time), "X-Kbox-Nonce": nonce,
                          "X-Kbox-Signature": b64url(new Uint8Array(sig)) };
        // only a router that named its boot id allows this header (a router from before refuses its preflight)
        if (boot) headers["X-Kbox-Boot"] = boot;
        const j = await kboxPost(link.kbox, path, headers, body, timeoutMs, keepalive);
        // a reply that names its router process, a `stale` refusal too, is the one the next request is signed for
        const moved = isBootId(j.boot_id) && j.boot_id !== boot;
        if (moved) S.boot = j.boot_id;
        const again = j.ok === false && j.code === "stale" && Number.isFinite(j.server_time) &&
          (tries === 0 || (moved && tries < MAX_RESIGNS));
        if (again) S.offset = Math.round(j.server_time) - Math.floor(Date.now() / 1000);
        // kept with the link, so the next page load signs its first request for this process, at its clock
        if (moved || again) keepLink(link.key_id, { boot: S.boot, offset: S.offset });
        if (again) continue;
        j.signedBy = link.key_id;                        // a refusal of this key forgets only this key
        return j;
      }
    }
    function setErr(code, ctx) { S.err = code ? { code, ctx: ctx || {} } : null; paint(); }
    // Put `patch` on this tab's link and the stored one, when both are still the key `kid`'s. Not awaited: a write that
    // fails only costs the next page load the one signed retry a cold start costs.
    function keepLink(kid, patch) {
      if (!S.link || S.link.key_id !== kid) return;
      S.link = Object.assign({}, S.link, patch);
      idb("readwrite", (st) => {
        const g = st.get("link");
        g.onsuccess = () => { if (g.result && g.result.key_id === kid) st.put(Object.assign({}, g.result, patch), "link"); };
        return g;
      }).catch(() => {});
    }

    async function linkWith(kbox, code) {
      if (!subtle) { S.linkErr = { code: "insecure" }; paint(); return false; }
      // a code for another KernelBox never replaces this browser's link (nor revokes its key)
      if (S.link && S.link.kbox !== kbox) { S.linkErr = { code: "other_kbox" }; paint(); return false; }
      S.phase = "linking"; S.linkErr = null; S.linkAt = performance.now(); paint();
      const pair = await subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, false, ["sign", "verify"]);
      const jwk = await subtle.exportKey("jwk", pair.publicKey);
      const label = browserLabel(win.navigator.userAgent);
      const j = await kboxPost(kbox, "/page/v1/link", {}, enc.encode(JSON.stringify({ v: 1, code,
        jwk: { kty: "EC", crv: "P-256", x: jwk.x, y: jwk.y }, label })), LINK_TIMEOUT_MS);
      if (!j.ok) return failLink(j.code === "bad_code" ? "bad_code" : rowCode(j.code, j.http));
      // The key id names this public key (sha256 of x || y): a reply naming another key is not this exchange's.
      const want = b64url(await sha256(new Uint8Array([...unb64url(jwk.x), ...unb64url(jwk.y)]))).slice(0, 22);
      if (j.key_id !== want) return failLink("bad_reply");
      if (Number.isFinite(j.server_time)) S.offset = Math.round(j.server_time) - Math.floor(Date.now() / 1000);
      // A new link starts from what its router names: none from a router from before boot ids, which is how linking
      // again recovers a tab whose KernelBox was put back to such a router.
      S.boot = isBootId(j.boot_id) ? j.boot_id : null;
      const old = S.link;
      const link = { kbox, key_id: j.key_id, priv: pair.privateKey, label, linked_at: Date.now(),
                     catalog: old && old.kbox === kbox ? old.catalog : null, boot: S.boot, offset: S.offset };
      // the waiting setup id stays: the script run again (an update, a new limit) still names this browser
      try { await idb("readwrite", (st) => st.put(link, "link")); }
      catch (e) { return failLink("storage"); }
      S.link = link; S.foreign = null; S.keys = null;
      S.arrivedAt = performance.now();
      tell({ t: "changed", linked: true });
      // the key this browser held before goes from its KernelBox, so its list keeps one row per browser
      if (old && old.key_id !== link.key_id)
        signed("/page/v1/revoke", { key_id: old.key_id }, REVOKE_TIMEOUT_MS, old).catch(() => {});
      // a link that arrives is the person's choice of their own GPU
      try { if (KS && KS.setGpu) KS.setGpu("own"); } catch (e) {}
      await refresh();
      return true;
    }
    function failLink(code) {
      S.phase = S.link ? (S.status ? "connected" : "linked") : "none";
      S.linkErr = { code };
      paint();
      return false;
    }
    // Forget the link here; only this tab's own key is deleted from storage, since another tab may have linked a
    // newer one meanwhile. `kid`: the key KernelBox refused; a refusal of a key this tab no longer holds (it linked
    // again while a call was on its way) forgets nothing.
    async function forget(kid) {
      if (kid && !(S.link && S.link.key_id === kid)) return false;
      const mine = S.link && S.link.key_id;
      try {
        await idb("readwrite", (st) => {
          const g = st.get("link");
          g.onsuccess = () => { if (g.result && (!mine || g.result.key_id === mine)) st.delete("link"); };
          return g;
        });
      } catch (e) {}
      S.link = null; S.status = null; S.keys = null; S.phase = "none"; S.err = null; S.boot = null;
      tell({ t: "changed" });
      paint();
      return true;
    }
    // KernelBox no longer knows the key that signed `j`.
    async function keyGone(j) { if (await forget(j.signedBy)) setErr("unknown_key"); }
    let retrying = null;
    async function refresh() {
      if (previewing()) return;
      if (!S.link) { S.phase = "none"; paint(); return; }
      if (!subtle) { setErr("insecure"); return; }
      const j = await signed("/page/v1/status", {}, STATUS_TIMEOUT_MS);
      if (j.ok) {
        S.status = j; S.phase = "connected"; S.err = null;
        const cat = isObj(j.gpu_catalog) && Array.isArray(j.gpu_catalog.gpus) ? j.gpu_catalog : null;
        // the catalog rides the stored link, so a reload paints the chip's final face before KernelBox answers
        if (cat && JSON.stringify(cat) !== JSON.stringify(S.link.catalog)) keepLink(S.link.key_id, { catalog: cat });
        paint();
        cellInfo().then(() => { if (bundleDiffers()) setErr("bundle"); }, () => {});
        return;
      }
      const code = rowCode(j.code, j.http);
      S.phase = "error";
      if (code === "unknown_key") { await keyGone(j); return; }
      setErr(code);
      // a `stale` after every retry: two routers answered in turns (a deploy), and one will soon be gone
      if ((code === "busy" || code === "unavailable" || j.code === "stale") && !retrying)
        retrying = setTimeout(() => { retrying = null; if (chosen()) refresh(); }, 15000);
    }
    const bundleDiffers = () => !!(S.status && S.cell && S.status.bundle_sha256 &&
      S.status.bundle_sha256 !== S.cell.bundle_sha256);
    // The install cell from the serve, asked once at a time and kept once it came.
    let cellAsk = null;
    function cellInfo() {
      if (S.cell) return Promise.resolve(S.cell);
      if (!cellAsk) cellAsk = (async () => {
        try {
          const r = await win.fetch("api/kbox_link/cell", { cache: "no-store" });
          const j = await r.json().catch(() => null);
          if (!j || j.ok !== true) throw new Error("no cell");
          validateInstallInfo(j);
          S.cell = j; S.cellErr = false;
          return j;
        } catch (e) { S.cellErr = true; throw e; }
        finally { cellAsk = null; paintDialog(); }
      })();
      return cellAsk;
    }
    const pageUrl = () => win.location.origin + win.location.pathname;
    const base = () => new URL(".", win.location.href).href;
    const bundleUrl = () => (S.cell ? bundleOf(S.cell, base()) : "");

    // -- the linked browsers, Disconnect, Disconnect every other browser
    async function listKeys() {
      const j = await signed("/page/v1/keys", {}, STATUS_TIMEOUT_MS);
      S.keys = j.ok && Array.isArray(j.keys) ? j.keys : null;
      S.keysErr = j.ok ? null : { code: rowCode(j.code, j.http) };
      if (!j.ok && j.code === "unknown_key") await keyGone(j);
      paint();
      return S.keys;
    }
    async function revokeKey(keyId) {
      if (S.link && keyId === S.link.key_id) return disconnect();
      const j = await signed("/page/v1/revoke", { key_id: keyId }, REVOKE_TIMEOUT_MS);
      S.keysErr = j.ok || j.code === "not_found" ? null : { code: rowCode(j.code, j.http) };
      return listKeys();
    }
    async function dropOthers() {
      const keys = await listKeys();
      if (!keys) return;
      for (const k of keys) {
        if (k.this || (S.link && k.key_id === S.link.key_id)) continue;
        const j = await signed("/page/v1/revoke", { key_id: k.key_id }, REVOKE_TIMEOUT_MS);
        if (!j.ok && j.code !== "not_found") { S.keysErr = { code: rowCode(j.code, j.http) }; break; }
      }
      return listKeys();
    }
    // First stop everything on the person's KernelBox that could still cost money (/page/v1/gpu stop: every page's
    // queued and running work, and every keep-warm window), then revoke this browser's key, then forget it here
    // whatever KernelBox said: a key KernelBox no longer knows is gone there already, and one it could not hear about
    // stays in the list another browser shows. A KernelBox that did not answer the stop stopped nothing, so Disconnect
    // says so and goes on only with "Disconnect anyway" (`anyway`).
    // The key is revoked only after the runs it started are cancelled: a call new on an open stream is answered, not
    // run; the calls in flight settle (cancelling what they started on a stream that has ended); then the open
    // streams' runs are cancelled. A call still in flight after DISCONNECT_WAIT_MS keeps the key for its cancel, and
    // the revoke follows it (or goes with the page, if it closes first).
    async function disconnect(anyway) {
      const link = S.link;
      if (S.bye && S.bye.busy) return false;
      let words = BYE, warn = false, bad;
      if (link && anyway !== true) {
        // the keyboard was in the dialog (on Stop everything, or on Try again), before the wait disabled its button
        const keys = !!dlg && dlg.contains(doc.activeElement);
        S.bye = { busy: true, at: performance.now() };
        paintDialog();
        const j = await signed("/page/v1/gpu", { action: "stop" }, GPU_STOP_MS, link);
        // this tab linked anew meanwhile (a status that only kept a new catalog leaves the same key)
        if (!S.link || S.link.key_id !== link.key_id) { S.bye = null; paintDialog(); return false; }
        const out = stopOutcome(j, gpuLabel);
        // nothing changed in this tab: its open runs go on, and the warning stays until Try again or Disconnect anyway
        if (!out.go) {
          S.bye = { text: out.text, warn: true, bad: out.bad, anyway: out.anyway, anywayBad: out.anywayBad,
                    acts: ["stop_again", "disconnect_anyway"] };
          paintDialog();
          // Stop everything is hidden while the row offers its own two buttons, so the keyboard goes to Try again
          const first = keys && dlg ? dlg.querySelector("#kbxManageSaid .kbx-act") : null;
          if (first) first.focus();
          return false;
        }
        words = out.text; warn = out.warn; bad = out.bad;
      } else if (anyway === true && S.bye && S.bye.warn) {
        // what was not stopped still holds once disconnected
        words = (S.bye.anyway || S.bye.text) + " " + BYE; warn = true; bad = S.bye.anywayBad || S.bye.bad;
      }
      // Disconnect goes on from here, so a call new on an open stream is answered, not run
      live.forEach((ctx) => { ctx.open = false; });
      S.bye = { busy: true, at: S.bye && S.bye.at ? S.bye.at : performance.now() };
      paintDialog();
      const settled = Promise.all([...calls]);
      const inTime = await Promise.race([settled.then(() => true),
        new Promise((r) => setTimeout(() => r(false), DISCONNECT_WAIT_MS))]);
      await Promise.all([...live].map((ctx) => endWithout(ctx)));
      if (link) {
        const revoke = () => { revoking.delete(link); return signed("/page/v1/revoke", { key_id: link.key_id },
                                                                    REVOKE_TIMEOUT_MS, link); };
        if (inTime) await revoke();
        else { revoking.add(link); settled.then(() => (revoking.has(link) ? revoke() : null)); }
      }
      S.bye = { text: words, warn, bad };                // the dialog stays open on what was stopped, or was not
      await forget();
      try { if (KS && KS.setGpu) KS.setGpu("server"); } catch (e) {}
      paintDialog();
      return true;
    }

    // -- a stamped op (kssession.js): its stream, its KernelBox calls, and the cancels when it ends without a result
    async function runStamped(input, init, rawFetch) {
      const rid = b64url(cryptoObj.getRandomValues(new Uint8Array(16)));
      init.headers.set("X-KScope-GPU-Job", rid);
      init.headers.set("Accept", "application/x-ndjson");
      const res = await rawFetch(input, init);
      if (String(res.headers.get("Content-Type") || "").indexOf("application/x-ndjson") < 0) return res;
      // subs: the runs a submit on this stream started; done: those it cancelled or collected itself
      // link: the key this stream's cancels are signed with, kept past a Disconnect that comes before they go
      // closed: the stream itself ended, so the serve waits for no answer of this op's calls any more (deliver)
      const ctx = { rid, open: true, ended: false, closed: false, subs: new Set(), done: new Set(), link: S.link };
      live.add(ctx);
      // The reply settles at the result line, and the stream is read on to its end; its one cleanup is below.
      let settle = null;
      const reply = new Promise((ok, no) => { settle = { ok, no }; });
      (async () => {
        let result = null, broke = null;
        try {
          for await (const line of lines(res)) {
            if (line.kbox_call) runCall(line.kbox_call, ctx).catch((e) => win.console && win.console.error(e));
            else if (!result && "result" in line) {
              result = line;
              const row = opRow(line.result);                // words first: the reply carries them
              settle.ok(jsonResponse(line.result, statusOf(line)));
              // a spent limit's call has said it already, in KernelBox's own words
              if (row && !(row.code === "budget" && S.err && S.err.code === "budget")) setErr(row.code, row.ctx);
            }
          }
        } catch (e) { broke = e; }
        ctx.open = false;
        ctx.closed = true;
        live.delete(ctx);
        if (result) return;
        endWithout(ctx);
        // the caller's own abort rejects as a fetch does; a stream that broke or ended early is the dropped reply
        if (broke && init.signal && init.signal.aborted) settle.no(broke);
        else settle.ok(jsonResponse({ ok: false, code: "page_gpu_dropped", error: DROPPED }, 502));
      })();
      return reply;
    }
    // -> the cancels' promise, so Disconnect can wait for them before it revokes the key that signs them
    function endWithout(ctx, keepalive) {
      ctx.open = false;
      ctx.ended = true;
      live.delete(ctx);
      const sent = [...ctx.subs].filter((sub) => !ctx.done.has(sub))
        .map((sub) => cancelRun(sub, keepalive, ctx.link));
      ctx.subs.clear();
      return Promise.all(sent);
    }
    // The streams open now. A tab that is closing or reloading cancels their runs, best effort: the cancels are
    // signed after pagehide and sent with keepalive, so a browser that ends the page first loses them, and the
    // person's daily limit bounds what such a run can cost.
    // calls: the relayed calls in flight; revoking: the keys a Disconnect revokes once their calls in flight settle
    const live = new Set(), calls = new Set(), revoking = new Set();
    win.addEventListener("pagehide", () => {
      for (const ctx of [...live]) endWithout(ctx, true);
      for (const link of [...revoking]) {
        signed("/page/v1/revoke", { key_id: link.key_id }, REVOKE_TIMEOUT_MS, link, null, true);
      }
    });
    // A GPU op that is not relayed, while Your Modal GPU is on: refused here, never sent to the Included GPU.
    function serverOnly(op) {
      const ctxRow = { op };
      setErr("server_only", ctxRow);
      return jsonResponse({ ok: false, code: "page_gpu_op", error: errorRow("server_only", ctxRow).text, hint: "" },
                          400);
    }
    // -> {code, ctx}, the row the chip shows for the op's reply `r`, or null; a relay ending's words are put in `r`.
    // An error answer's code comes back as the op's failing stage (serve/own_gpu.py), and the relay's own endings as
    // its stage or code, so both are read.
    function opRow(r) {
      if (!isObj(r) || r.ok !== false) return null;
      const code = [r.code, r.stage].find((c) => OP_ROWS[c]) || null;
      if (!code) return null;
      const row = { code: OP_ROWS[code], ctx: { limit: S.status && S.status.usd_per_day, mib: r.mib } };
      if (RELAY_ENDS.has(code)) r.error = errorRow(row.code, row.ctx).text;
      return row;
    }
    const callId = (call) => (typeof call.id === "string" && /^[A-Za-z0-9._-]{1,64}$/.test(call.id) ? call.id : null);
    // A throw of the page's own still answers the call, so the serve never waits out its timeout.
    // Every call is answered, and Disconnect waits for those in flight (calls).
    function runCall(call, ctx) {
      const p = (async () => {
        try { return await callOnce(call, ctx); }
        catch (e) {
          if (win.console) win.console.error(e);
          const id = callId(call);
          return id ? deliver(ctx, id, { error: { code: "page_error", error: PAGE_FAILED, hint: "" } }) : null;
        }
      })();
      calls.add(p);
      p.finally(() => calls.delete(p)).catch(() => {});
      return p;
    }
    async function callOnce(call, ctx) {
      const id = callId(call);
      if (!id) return;
      if (call.rid !== ctx.rid)
        return deliver(ctx, id, { error: { code: "not_this_request", error: "This tab did not start this job.",
                                           hint: "" } });
      // Defence in depth: the serve relays only these, and the person's own GPU controls are never relayed (gpuAct).
      if (!RELAYED.has(call.tool))
        return deliver(ctx, id, { error: { code: "not_relayed", error: "This page sends only GPU runs to your " +
                                           "KernelBox, so it did not send this step.", hint: "" } });
      const t = Math.min(Number(call.timeout_s) > 0 ? Number(call.timeout_s) : CALL_MAX_S, CALL_MAX_S);
      const args = isObj(call.args) ? call.args : {};
      // A call whose op ended while it was being signed is not sent, except a cancel: the serve sends one just
      // before an op's result line for each run it never collected, and that stream may close first.
      const j = await signed("/page/v1/call", { tool: call.tool, args, timeout_s: t }, (t + 10) * 1000, null,
                             call.tool === "batch_cancel" ? null : () => ctx.open);
      if (j.ok === true && isObj(j.result)) {
        // only a call that could spend says a spent limit is out of the way: the cancel that follows its refusal does not
        if (S.err && S.err.code !== "bundle" && (S.err.code !== "budget" || SPENDS.has(call.tool))) setErr(null);
        const sub = typeof args.submission_id === "string" ? args.submission_id : null;
        if (call.tool === "batch_cancel" && sub) ctx.done.add(sub);
        if (call.tool === "batch_result" && sub && j.result.pending !== true) ctx.done.add(sub);
        // the runs this answer leaves running: a submit's, or a run_cubin_batch that answered pending
        const started = call.tool === "submit_cubin_batch" ||
          (call.tool === "run_cubin_batch" && j.result.pending === true) ? [...submissionIds(j.result)] : [];
        // a stream that ended while this call ran collects nothing: its runs are cancelled now, not after a delivery
        // to a serve that may be slow to refuse it
        if (ctx.ended) await Promise.all(started.splice(0).map((s) => cancelRun(s, false, ctx.link)));
        started.forEach((s) => ctx.subs.add(s));
        const text = JSON.stringify({ result: j.result });
        const size = enc.encode(text).length;
        let got = size > MAX_PARTS * PART || (call.tool === "submit_cubin_batch" && size > SUBMIT_MAX)
          ? "answer_too_large" : await deliver(ctx, id, text);
        if (got === "answer_too_large") {
          const mib = Math.ceil(size / (1024 * 1024));
          setErr("answer_too_large", { mib });
          await deliver(ctx, id, { error: { code: "answer_too_large",
                                            error: errorRow("answer_too_large", { mib }).text, hint: "" } });
        }
        // An answer the serve did not take leaves any run it started uncollected; a cancel's own answer starts nothing.
        // A stream that ended meanwhile has cancelled them already (endWithout).
        if (got !== true && !ctx.ended) started.forEach((s) => { ctx.subs.delete(s); cancelRun(s, false, ctx.link); });
        return got;
      }
      const code = rowCode(j.code, j.http);
      // its op ended first (or Disconnect began), so it was never sent; the serve still gets an answer
      if (code === "call_ended") return deliver(ctx, id, { error: { code: "call_ended", error: ENDED, hint: "" } });
      // A refusal about the link itself goes on the chip in the page's words. A tool's own refusal (bad args, an
      // unknown submission) is the op's business: its words go to the serve as KernelBox wrote them, as they would
      // from the server's own KernelBox, and the serve's reply is what a pane shows.
      const ctxRow = { limit: S.status && S.status.usd_per_day, said: code === "budget" ? budgetWords(j) : "" };
      const linkLevel = LINK_CODES.has(code);
      if (code === "unknown_key") await keyGone(j);
      else if (linkLevel) setErr(code, ctxRow);
      const words = !linkLevel && typeof j.error === "string" && j.error ? clip(j.error) : errorRow(code, ctxRow).text;
      return deliver(ctx, id, { error: { code: codeWord(j.code || code), error: words,
                                         hint: !linkLevel && typeof j.hint === "string" ? clip(j.hint) : "" } });
    }
    function cancelRun(sub, keepalive, link) {
      return signed("/page/v1/call", { tool: "batch_cancel", args: { submission_id: sub }, timeout_s: 30 }, 40000,
                    link || null, null, keepalive);
    }
    // The answer to a call of the op ``ctx``, in parts of at most 4 MiB, one request at a time. -> true, or the
    // serve's refusal code; any delivery that did not end in a 200 counts as call_ended.
    async function deliver(ctx, id, answer) {
      const parts = answerParts(typeof answer === "string" ? answer : JSON.stringify(answer));
      // A part the serve did not take leaves its count where it was (serve/own_gpu.py), so one that failed on the
      // network or with a 5xx is sent once more with the same k, and one the rate refused (429) is sent again after
      // its Retry-After (TOO_FAST_TRIES); any other refusal (4xx) ends the delivery. Once the op's stream has closed
      // (ctx.closed) nothing waits for the answer, so no part is sent again; an op the tab ended (endWithout, as
      // Disconnect does) while its stream is still open has a serve that waits for each call's answer still.
      const send = (k) => win.fetch("api/gpu_relay/answer", { method: "POST", cache: "no-store", body: parts[k],
        signal: AbortSignal.timeout(PART_TIMEOUT_MS),
        headers: { "X-KScope-Call": id, "X-KScope-Part": k + "/" + parts.length,
                   "Content-Type": "application/octet-stream" } }).catch(() => null);
      // the seconds a 429's Retry-After names, 1 when it names none
      const retryAfterS = (r) => {
        const said = String(r.headers.get("Retry-After") || "").trim();
        return /^[0-9]{1,6}$/.test(said) ? Math.min(Number(said), TOO_FAST_WAIT_MAX_S) : 1;
      };
      for (let k = 0; k < parts.length; k++) {
        let r = await send(k);
        if ((!r || r.status >= 500) && !ctx.closed) r = await send(k);
        for (let tries = 0; r && r.status === 429 && tries < TOO_FAST_TRIES && !ctx.closed; tries++) {
          await new Promise((wake) => setTimeout(wake, retryAfterS(r) * 1000));
          if (!ctx.closed) r = await send(k);
        }
        if (!r) return "call_ended";
        if (!r.ok) {
          const j = await r.json().catch(() => null);
          return j && j.code === "answer_too_large" ? "answer_too_large" : "call_ended";
        }
      }
      return true;
    }

    // -- step 3: one GPU container of the chosen type, started on the person's KernelBox
    function warmGpu() {
      const B = win.Boundary;
      const gt = B && B.ownGpu ? B.ownGpu() : null;
      if (gt) return gt;
      const c = S.link && S.link.catalog;
      const gpus = c && Array.isArray(c.gpus) ? c.gpus.filter((g) => g && g.selectable !== false) : [];
      return (c && c.default_gpu_type) || (gpus[0] && gpus[0].gpu_type) || null;
    }
    async function startGpu() {
      if (S.warm && S.warm.ms == null && !S.warm.err) return;
      const gpu = warmGpu();
      S.warm = { gpu, startedAt: performance.now(), ms: null, err: null };
      paintDialog();
      const w = S.warm, warmCall = (action, timeoutS) => signed("/page/v1/call", { tool: "gpu_warm",
        args: gpu ? { action, gpu_type: gpu } : { action }, timeout_s: timeoutS }, (timeoutS + 10) * 1000);
      const failed = (j) => !(j.ok === true && isObj(j.result) && j.result.ok !== false);
      const fail = (code, j) => {
        w.ms = performance.now() - w.startedAt;
        w.err = { code, ctx: { said: code === "budget" && j ? budgetWords(j.ok === true ? j.result : j) : "" } };
        paintDialog();
      };
      let j = await warmCall("boot", WARM_TIMEOUT_S);
      if (failed(j)) return fail(rowCode(j.ok === true ? (j.result && j.result.code) : j.code, j.http), j);
      // A boot only queues an empty input to the pool (gpu_warm's own words), so the GPU is up once the pool's status
      // says a container is alive (warm); a pool of single-use containers keeps none, so its boot is all there is.
      for (;;) {
        j = await warmCall("status", 30);
        if (failed(j)) return fail(rowCode(j.ok === true ? (j.result && j.result.code) : j.code, j.http));
        if (j.result.warm === true || j.result.supported === false) break;
        if (performance.now() - w.startedAt + WARM_POLL_MS > WARM_TIMEOUT_S * 1000) return fail("not_started");
        await new Promise((r) => setTimeout(r, WARM_POLL_MS));
        if (S.warm !== w) return;                        // the dialog was opened anew
      }
      w.ms = performance.now() - w.startedAt;
      paintDialog();
      setTimeout(() => { if (dlg && dlg.open && S.warm && !S.warm.err) dlg.close(); }, 1600);
    }

    // -- Your Modal GPU's own controls (studio/kernelbox/docs/PAGE_LINK.md "The GPU route"): the warm pools, every page's queued work,
    // keep-warm, the daily limit and a stop, signed by this page's own UI and never by a relayed call (callOnce).
    // boundary.js asks while the GPU popover is open, at this server's own pace (its liveTick and warmTick): the queue
    // every 3 s through the gpu_queue page tool, which reads only the router's memory, and the route's whole status
    // every 20 s, which reads every pool. A KernelBox from before the route answers it 404 not_found (api 1): then the
    // chosen pool is read with gpu_warm status, its queue shows read-only, and keep-warm and the limit say they need an
    // update, which the bundle line's button gets. One link's answers never show under another.
    const G = { id: null };
    function gs() {
      const id = linkId();
      if (G.id !== id) Object.assign(G, { id, api: null, actions: null, warm: null, warmFor: null, known: {}, err: null,
                                         rawQ: null, qErr: null, at: performance.now() });
      return G;
    }
    const gpuLabel = (gt) => (win.Boundary && win.Boundary.gpuName ? win.Boundary.gpuName(gt) : gt) || gt;
    const isPageAgent = (a) => typeof a === "string" && a.startsWith("page:");
    const oldKbox = (j) => j.ok === false && j.code === "not_found" && j.http === 404;
    // A queue's rows as the GPU chip draws them: every page's row is the person's own, and where the route is served a
    // cancel stops any page's row it would stop now.
    function rowsOf(entries, api) {
      return entries.filter(isObj).map((e) => Object.assign({}, e, {
        mine: e.mine === true || isPageAgent(e.agent),
        cancellable: api === 2 && (e.cancellable === true || (e.stoppable === true && isPageAgent(e.agent))) }));
    }
    // A pool as the KernelBox last reported it, kept by GPU type, so a later status that leaves it out (its read
    // failed) shows what was last known rather than a made-up cold pool.
    function know(pools) { for (const w of pools) gs().known[w.gpu_type] = w; }
    // The latest the person's KernelBox said: api (2 with the route, 1 without, null before it answered), warm (the
    // pools the last status listed, or the chosen pool's gpu_warm status, warmFor naming its GPU type), known (each
    // pool's last report, whatever read it came from), the queue's rows, each read's refusal in the page's words, the
    // limit in force, `link`, which a new link changes, and stopWarm: the route takes a stop of a warm pool (its status
    // lists the stop_warm action; an install from before it lists no actions).
    function stopWarmTaken(g) { return g.api === 2 && Array.isArray(g.actions) && g.actions.indexOf("stop_warm") >= 0; }
    function gpuState() {
      const g = gs();
      return { api: g.api, stopWarm: stopWarmTaken(g), warm: g.warm, warmFor: g.warmFor,
               known: Object.assign({}, g.known), err: g.err,
               queue: g.rawQ ? rowsOf(g.rawQ, g.api) : null, qErr: g.qErr, askedAt: g.at, link: g.id,
               limit: S.status && finiteNum(S.status.usd_per_day) ? S.status.usd_per_day : null };
    }
    // The spend block of a route answer laid over the signed status, so the spend line and the limit follow it.
    function adoptSpend(sp) {
      if (!isObj(sp) || !S.status) return;
      const keep = {};
      for (const k of ["usd_per_day", "usd_today", "resets_at", "usd_ceiling"]) if (k in sp) keep[k] = sp[k];
      S.status = Object.assign({}, S.status, keep);
    }
    // One route action; a refusal of the key forgets it, as every signed call's does.
    async function gpuAct(body, timeoutMs, link) {
      const j = await signed("/page/v1/gpu", body, timeoutMs, link);
      if (j.ok === false && j.code === "unknown_key") await keyGone(j);
      return j;
    }
    async function gpuQueue() {
      const g = gs(), id = g.id;
      if (!S.link) return gpuState();
      const j = await signed("/page/v1/call", { tool: "gpu_queue", args: {}, timeout_s: QUEUE_TIMEOUT_S },
                             (QUEUE_TIMEOUT_S + 10) * 1000);
      if (gs().id !== id) return gpuState();
      const r = j.ok === true && isObj(j.result) ? j.result : null;
      if (r && Array.isArray(r.entries)) { g.rawQ = r.entries; g.qErr = null; }
      else {
        if (j.code === "unknown_key") await keyGone(j);
        g.qErr = gpuRefusal("status", rowCode(r ? r.code : j.code, j.http));
      }
      return gpuState();
    }
    async function gpuStatus() {
      const g = gs(), id = g.id;
      if (!S.link) return gpuState();
      if (g.api !== 1) {
        const j = await gpuAct({ action: "status" }, GPU_STATUS_MS);
        if (gs().id !== id) return gpuState();
        if (j.ok === true) {
          g.api = 2; g.err = null;
          g.actions = Array.isArray(j.actions) ? j.actions.filter((a) => typeof a === "string") : null;
          g.warm = (Array.isArray(j.warm) ? j.warm : []).filter((w) => isObj(w) && typeof w.gpu_type === "string");
          know(g.warm);
          if (Array.isArray(j.queue)) { g.rawQ = j.queue; g.qErr = null; }
          adoptSpend(j.spend);
          return gpuState();
        }
        if (!oldKbox(j)) { g.err = gpuRefusal("status", rowCode(j.code, j.http)); return gpuState(); }
        g.api = 1;
      }
      const gt = warmGpu();
      const j = await signed("/page/v1/call", { tool: "gpu_warm", args: gt ? { action: "status", gpu_type: gt }
        : { action: "status" }, timeout_s: 30 }, 40000);
      if (gs().id !== id) return gpuState();
      const r = j.ok === true && isObj(j.result) ? j.result : null;
      if (r && r.ok !== false) {
        g.warm = [Object.assign({}, r, { gpu_type: typeof r.gpu_type === "string" ? r.gpu_type : gt })];
        know(g.warm);
        g.warmFor = gt; g.err = null;
      } else {
        if (j.code === "unknown_key") await keyGone(j);
        g.warm = null; g.err = gpuRefusal("status", rowCode(r ? r.code : j.code, j.http));
      }
      return gpuState();
    }
    // `seconds`: the window to keep, from 0 (Modal's 2 s floor) to 600, or null for the KernelBox's own deploy window.
    // -> {ok: true} or {ok: false, error: the page's words}
    async function gpuKeepWarm(gpuType, seconds) {
      const g = gs(), id = g.id;
      if (g.api === 1) return { ok: false, error: UPDATE_TEXT };
      const j = await gpuAct({ action: "keep_warm", gpu_type: gpuType, keep_warm_s: seconds }, GPU_ACT_MS);
      if (j.ok === true) {
        if (gs().id !== id) return { ok: true };
        g.api = 2;
        // the pool holds the window its answer names now: the chip shows it before the next status reads it again
        const was = g.known[gpuType] || (g.warm || []).find((w) => w.gpu_type === gpuType);
        const now = Object.assign({ ok: true, supported: true, gpu_type: gpuType }, was || {},
          { keep_warm_s: j.keep_warm_s !== undefined ? j.keep_warm_s : seconds,
            window_s: finiteNum(j.window_s) ? j.window_s : seconds == null ? null : Math.max(2, seconds) });
        g.known[gpuType] = now;
        if (g.warm && g.warm.some((w) => w.gpu_type === gpuType))
          g.warm = g.warm.map((w) => (w.gpu_type === gpuType ? now : w));
        return { ok: true };
      }
      if (oldKbox(j)) { if (gs().id === id) g.api = 1; return { ok: false, error: UPDATE_TEXT }; }
      return { ok: false, code: j.code, error: gpuRefusal("keep_warm", rowCode(j.code, j.http),
                                                          { limit: S.status && S.status.usd_per_day, seconds }) };
    }
    // Stop the warm containers of the person's `gpuType` pool now; `force` cuts their runs on it too, which a plain stop
    // refuses with pool_busy, naming how many run and wait. -> KernelBox's reply ({ok: true, stop_at, was, cancelled,
    // not_stopped, note}), or {ok: false, code, running, waiting, error: the page's words}, or {ok: false, stale: true}
    // when another link took this one's place meanwhile. An install whose status lists no stop_warm is not sent one.
    async function gpuStopWarm(gpuType, force) {
      const g = gs(), id = g.id;
      if (!stopWarmTaken(g)) return { ok: false, code: "update", error: STOP_UPDATE_TEXT };
      const j = await gpuAct({ action: "stop_warm", gpu_type: gpuType, force: !!force }, GPU_STOP_MS);
      if (gs().id !== id) return { ok: false, stale: true };
      if (j.ok === true) {
        // the pool says a stop was asked before the next status reads it again, so the chip says "stopping…" meanwhile
        const was = g.known[gpuType];
        if (was && finiteNum(j.stop_at)) {
          const now = Object.assign({}, was, { stop_at: j.stop_at });
          g.known[gpuType] = now;
          if (g.warm) g.warm = g.warm.map((w) => (w.gpu_type === gpuType ? now : w));
        }
        return j;
      }
      if (oldKbox(j)) { g.api = 1; return { ok: false, code: "update", error: STOP_UPDATE_TEXT }; }
      return { ok: false, code: j.code, running: j.running, waiting: j.waiting,
               error: gpuRefusal("stop_warm", rowCode(j.code, j.http), { seconds: j.retry_after_s }) };
    }
    // -> {ok: true, freed} or {ok: false, error: the page's words}, as the serve's gpu_queue_cancel answers boundary.js
    async function gpuCancel(rowId) {
      const g = gs(), id = g.id;
      if (g.api === 1) return { ok: false, error: UPDATE_TEXT };
      const j = await gpuAct({ action: "cancel", id: rowId }, GPU_ACT_MS);
      if (j.ok === true) return { ok: true, freed: j.freed };
      if (oldKbox(j)) { if (gs().id === id) g.api = 1; return { ok: false, error: UPDATE_TEXT }; }
      return { ok: false, error: gpuRefusal("cancel", rowCode(j.code, j.http)) };
    }
    // The connected state's Set: the daily limit in force, anywhere from just above 0 up to the ceiling, which KernelBox
    // decides; past it, the script with a higher limit (new_limit), when the script takes that limit.
    async function setLimit() {
      const inp = dlg && dlg.querySelector("#kbxLimit");
      if (!inp || (S.lim && S.lim.busy) || !S.link) return;
      const t = String(inp.value).trim(), v = Number(t);
      const row = (text, script, want) => { S.lim = { err: text, script: !!script, want }; paintDialog(); };
      if (!t || !Number.isFinite(v) || v <= 0) return row("Type a number above 0.");
      const usd = Math.round(v * 100) / 100 || 0.01;
      const g = gs();
      if (g.api === 1) return row(UPDATE_TEXT);
      S.lim = { busy: true, at: performance.now(), want: usd };
      paintDialog();
      const j = await gpuAct({ action: "limit", usd_per_day: usd }, GPU_ACT_MS);
      if (j.ok === true) {
        g.api = 2;
        adoptSpend(j);
        S.lim = { ok: "Your daily limit is " + usdText(usd) + " USD now." };
        // a spent limit that the new one lifts is no longer the chip's error
        if (S.err && S.err.code === "budget" && !(S.status && S.status.usd_today >= usd)) S.err = null;
        inp.value = usdText(usd);
        paint();
        return;
      }
      if (oldKbox(j)) { g.api = 1; return row(UPDATE_TEXT); }
      // KernelBox's own words name its ceiling, which the status this page holds may not have caught up with
      if (j.code === "above_ceiling" && typeof j.error === "string" && j.error) {
        return row(j.error + ".", usd <= MAX_USD, usd);       // the script takes no more than MAX_USD
      }
      row(gpuRefusal("limit", rowCode(j.code, j.http), { ceiling: S.status && S.status.usd_ceiling }),
          j.code === "above_ceiling" && usd <= MAX_USD, usd);
    }

    // -- Your Modal GPU's capabilities (see the header). panes_base.js lays the blocks given here over every status it
    // reads, and null gives the serve's own back. An ask belongs to one generation, which a change of choice or link
    // ends, so an answer that lands after one is dropped.
    const own = { key: null, gen: 0, asking: false, laid: "null", timer: null,
                  mem: { id: null, kept: null, why: null, backoff: 0, nextAt: 0 } };
    const linkId = () => (S.link ? S.link.kbox + " " + S.link.key_id : null);
    function capsOverlay() {
      if (!ownOn()) return null;
      const m = own.mem.id !== null && own.mem.id === linkId() ? own.mem : null;
      if (m && m.kept) return keptBlocks(m.kept);
      const block = m && m.why && m.backoff >= CAPS_BACKOFF_MAX_MS ? { unavailable: m.why } : { checking: true };
      return { phased_timing: marked(Object.assign({}, block)), power_samples: marked(Object.assign({}, block)) };
    }
    function syncCaps() {
      const P = win.PanesBase;
      if (!P || !P.overlayStatus) return;
      const on = ownOn(), id = linkId();
      const key = on ? "on " + id : "off";
      if (key !== own.key) {
        own.key = key; own.gen++; own.asking = false;
        if (on && id !== own.mem.id) own.mem = { id, kept: null, why: null, backoff: 0, nextAt: 0 };
      }
      layCaps();
      clearTimeout(own.timer); own.timer = null;
      if (!on || id === null || S.phase !== "connected" || own.asking) return;
      const wait = own.mem.nextAt - Date.now();
      if (wait > 0) own.timer = setTimeout(syncCaps, wait);
      else askCaps(own.gen, own.mem);
    }
    function layCaps() {
      const P = win.PanesBase;
      const blocks = capsOverlay(), sig = JSON.stringify(blocks);
      if (sig === own.laid) return;
      const wasOn = own.laid !== "null";
      own.laid = sig;
      P.overlayStatus(blocks);
      if (!blocks && wasOn && P.refreshStatus) P.refreshStatus().catch(() => {});
    }
    async function askCaps(gen, mem) {
      own.asking = true;
      let kept = null, why = null;
      const j = await signed("/page/v1/call", { tool: "server_status", args: {}, timeout_s: CAPS_TIMEOUT_S },
                             (CAPS_TIMEOUT_S + 10) * 1000, null, () => gen === own.gen);
      if (gen !== own.gen) return;
      if (j.ok === true) ({ kept, why } = capsKept(j.result));
      else why = "the KernelBox server answered its status with an error (" + codeWord(j.code) + ")";
      own.asking = false;
      const now = Date.now();
      if (kept) Object.assign(mem, { kept, why: null, backoff: 0, nextAt: now + CAPS_TTL_MS });
      else {
        mem.backoff = Math.min(CAPS_BACKOFF_MAX_MS, mem.backoff * 2 || CAPS_BACKOFF_MS);
        mem.nextAt = now + (mem.kept ? CAPS_RETRY_MS : mem.backoff);
        if (!mem.kept) mem.why = why;
      }
      syncCaps();
    }

    // ---- what the GPU chip shows (boundary.js reads it on every paint) ----
    // settled: the chip may paint its final face. Until the status, the stored link and (with no catalog kept) the
    // KernelBox's answer are in, a reload holds "probing…" rather than show the Included GPU or a bare "GPU".
    function view() {
      const chosen = !!(KS && KS.gpu && KS.gpu() === "own");
      const cat = (S.status && isObj(S.status.gpu_catalog) && S.status.gpu_catalog) || (S.link && S.link.catalog);
      const settled = !chosen || (S.statusRead && (!S.own || (S.read && (!S.link || !!cat || S.phase === "error"))));
      return { offered: !!S.own, setup: !!(S.own && S.own.setup),
               pinned: S.own && isObj(S.own.pinned) ? S.own.pinned : null,
               on: ownOn(), chosen, settled, linked: !!S.link, phase: S.phase,
               catalog: cat && Array.isArray(cat.gpus) ? cat : null, spend: spendText(S.status),
               // chosen with no link (disconnected elsewhere, or revoked): said plainly, with its buttons
               err: S.err ? errView(S.err)
                 : chosen && S.own && S.read && !S.link && S.phase !== "linking"
                   ? errView({ code: "unknown_key" }) : null };
    }
    function errView(e) {
      const row = errorRow(e.code, e.ctx);
      return { code: e.code, text: row.text, buttons: row.acts.map((a) => ({ act: a, label: ACTS[a] })) };
    }
    // The toggle's choice. A browser with no link opens setup instead, and switches once the link arrives.
    function choose(gpu) {
      if (gpu !== "own") {
        try { KS.setGpu("server"); } catch (e) {}
        S.err = null;
        paint();
        return true;
      }
      if (!S.link) {
        if (S.own && S.own.setup) openDialog("setup");
        else setErr("no_setup");
        return false;
      }
      try { KS.setGpu("own"); } catch (e) { setErr("storage"); return false; }
      if (S.phase !== "connected") refresh();
      paint();
      return true;
    }
    // A button of an error row, wherever it is drawn.
    function act(name, btn) {
      if (name === "retry") { setErr(null); S.linkErr = null; return S.link ? refresh() : paintDialog(); }
      if (name === "server") { setErr(null); return choose("server"); }
      if (name === "copy_link") return copy(S.foreign || "", btn);
      if (name === "connect_again") { setErr(null); return openDialog("setup", "kbxPaste"); }
      if (name === "disconnect_anyway") return disconnect(true);
      if (name === "stop_again") return disconnect();
      if (name === "change_limit") return openDialog("manage", "kbxLimit");
      // a limit past this KernelBox's ceiling, asked in the connected state, goes into the script
      if (name === "new_limit" && S.lim && Number.isFinite(S.lim.want) && S.lim.want > 0) {
        S.usdAsk = Math.min(S.lim.want, MAX_USD);
      }
      // every other button shows the script again, in step 1, ready to copy or download
      return openDialog("setup", name === "new_limit" ? "kbxUsd" : "kbxCopyScript");
    }

    // ---- the setup dialog ----
    const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;",
      '"': "&quot;", "'": "&#39;" }[c]));
    // A button whose label changes keeps its widest label's room with a hidden copy, as the proof badge does.
    const roomBtn = (id, cls, label, wide) => '<button type="button" id="' + id + '" class="' + cls + ' kbx-roomy">' +
      '<span class="kbx-lbl">' + esc(label) + '</span><span class="kbx-room" aria-hidden="true">' + esc(wide) +
      "</span></button>";
    const step = (n, title, body) => '<li class="kbx-step" id="kbxStep' + n + '"><div class="kbx-stephead">' +
      '<span class="kbx-mark" aria-hidden="true">✓</span><span class="kbx-steptitle">' + esc(title) + "</span></div>" +
      body + '<p class="kbx-said" role="status"></p></li>';
    function dialogHtml() {
      return '<div class="ks-wn-head"><h2 id="kbxTitle">Use your own Modal GPU</h2>' +
        '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div><div class="kbx-body">' +
        '<p class="kbx-lead">' + esc(LEAD) + "</p>" +
        '<ol class="kbx-steps" id="kbxSetupPane">' +
        step(1, STEP1,
          '<div class="kbx-cmdbtns">' +
          roomBtn("kbxCopyScript", "ks-wn-go", "Copy script", "Copy script") +
          roomBtn("kbxDownload", "ks-wn-go", "Download script", "Download script") + "</div>" +
          '<p class="kbx-note">' + SCRIPT_NOTE_HTML + "</p>" +
          '<label class="kbx-limit">Daily GPU spend limit: <input type="number" id="kbxUsd" min="1" max="' + MAX_USD + '" ' +
          'step="1" value="' + DEFAULT_USD + '" data-not-setting="the person\'s own daily limit, in the script">' +
          " USD (at most " + MAX_USD + " USD a day)</label>" +
          '<p class="kbx-note">' + esc(FIRST_RUN) + "</p>" +
          '<details class="kbx-nouv" id="kbxNoUv"><summary>No uv? Install it</summary><a href="' + UV_URL +
          '" target="_blank" rel="noopener noreferrer">uv\'s install page</a></details>') +
        step(2, "Paste the code from the script.",
          '<div class="kbx-paste"><input type="text" id="kbxPaste" class="kbx-code" ' +
          'aria-label="What the script printed" ' +
          'data-not-setting="a link typed to connect" placeholder="name.modal.run/code" spellcheck="false" ' +
          'autocomplete="off" autocapitalize="off">' +
          roomBtn("kbxConnect", "ks-wn-go", "Connect", /* not a wait: the room a button keeps */ "Connecting…") +
          "</div>") +
        step(3, "Try it.", '<div class="kbx-acts">' +
          roomBtn("kbxWarm", "ks-wn-go", "Start a GPU", /* not a wait: the room a button keeps */ "Starting…") +
          "</div>") +
        "</ol>" +
        '<div class="kbx-manage" id="kbxManagePane" hidden><div id="kbxManageBody">' +
        '<p class="kbx-line" id="kbxConnLine"></p>' +
        '<div class="kbx-limitrow" id="kbxLimitRow"><label class="kbx-limit">Daily GPU spend limit: ' +
        '<input type="number" id="kbxLimit" min="0.01" step="any" ' +
        'data-not-setting="the person\'s own daily limit, kept by their KernelBox"> USD</label>' +
        '<button type="button" class="ks-wn-go" id="kbxLimitSet">Set</button>' +
        // past the ceiling the line ends with a link to the script with a higher limit, in the room kept for the line
        '<p class="kbx-said" id="kbxLimitSaid" role="status"></p>' +
        '<p class="kbx-ceil" id="kbxCeilLine"></p></div>' +
        '<ul class="kbx-keylist" id="kbxKeys"></ul><div class="kbx-acts">' +
        '<button type="button" class="ks-wn-go" id="kbxDropOthers">Disconnect every other browser</button>' +
        // it stops every browser's work on the KernelBox, not only this one's, so it says so
        '<button type="button" class="ks-wn-go" id="kbxDisconnect">Stop everything and disconnect</button></div></div>' +
        '<p class="kbx-said kbx-acts-below" id="kbxManageSaid" role="status"></p></div></div>';
    }
    let dlg = null, mode = "setup", openedAt = 0;
    // `text` into `host`, each GPU name and each spend ("0.12 of 5 USD today") kept on one line
    const WHOLE = /(\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b|\d+(?:\.\d+)? (?:of \d+(?:\.\d+)? )?USD today)/;
    function words(host, text) {
      const parts = String(text).split(WHOLE);
      parts.forEach((t, i) => {
        if (!t) return;
        if (i % 2 === 0) { host.append(doc.createTextNode(t)); return; }
        const n = doc.createElement("span");
        n.className = "kbx-whole"; n.textContent = t;
        host.append(n);
      });
    }
    // A step's line: its check words, or its error row with the row's buttons.
    function said(host, row, okText, busy) {
      if (!host) return;
      host.classList.toggle("kbx-bad", !!row);
      if (busy) { KElapsed.show(host, esc(busy.label), true, busy.at); return; }
      host.textContent = "";
      if (!row) { words(host, okText || ""); return; }
      // only the part that warns is red: what worked before or after it keeps the muted colour
      const at = row.bad ? row.text.indexOf(row.bad) : -1;
      if (at < 0) words(host, row.text);
      else {
        const fine = (t) => { if (!t) return; const n = doc.createElement("span"); n.className = "kbx-fine"; words(n, t);
                              host.append(n); };
        fine(row.text.slice(0, at));
        words(host, row.bad);
        fine(row.text.slice(at + row.bad.length));
      }
      if (!row.acts.length) return;
      // a link that ends the sentence (row.link), where a button's line would cost the room kept for it
      if (row.link) {
        for (const a of row.acts) {
          const b = doc.createElement("button");
          b.type = "button"; b.className = "kbx-linkbtn kbx-act"; b.dataset.act = a; b.textContent = ACTS[a];
          host.append(" ", b);
        }
        return;
      }
      // the buttons after the words, or on a line of their own where the line keeps room for them (.kbx-acts-below)
      const acts = doc.createElement("span");
      acts.className = "kbx-said-acts";
      for (const a of row.acts) {
        const t = doc.createElement("template");
        t.innerHTML = roomBtn("", "ks-wn-go kbx-act", ACTS[a], a === "copy_link" ? "Copied" : ACTS[a]);
        const b = t.content.firstElementChild;
        b.removeAttribute("id"); b.dataset.act = a;
        acts.append(" ", b);
      }
      host.append(acts);
    }
    const rowOf = (e) => (e ? errorRow(e.code, e.ctx) : null);
    function gpuNames(cat) {
      const B = win.Boundary;
      const name = (gt) => (B && B.gpuName ? B.gpuName(gt) : gt);
      const pin = S.own && isObj(S.own.pinned) ? S.own.pinned.sm_arch : null;
      return (cat && Array.isArray(cat.gpus) ? cat.gpus : [])
        .filter((g) => g && g.selectable !== false && (!pin || !B || !B.archLoads || B.archLoads(g.sm_arch, pin)))
        .map((g) => name(g.gpu_type)).join(", ");
    }
    function paintDialog() {
      if (!dlg) return;
      const q = (sel) => dlg.querySelector(sel);
      q("#kbxSetupPane").hidden = mode !== "setup";
      q("#kbxManagePane").hidden = mode !== "manage";
      const arrived = !!S.link && S.arrivedAt > openedAt;
      const connected = S.phase === "connected";
      // step 1: the script, from the serve's install cell and this browser's waiting setup id
      const ready = !!(S.cell && S.setup);
      q("#kbxCopyScript").disabled = q("#kbxDownload").disabled = !ready || !!S.usdBad;
      // the script a connected page offers carries the limit in force, because a run of it starts from the script's
      // limit, unless the person typed or asked for another since the dialog opened
      if (mode === "setup" && !S.usdHeld && S.link && S.status && finiteNum(S.status.usd_per_day) &&
          S.status.usd_per_day > 0) {
        S.usd = Math.min(S.status.usd_per_day, MAX_USD);
      }
      q("#kbxStep1 .kbx-mark").classList.toggle("on", arrived);
      said(q("#kbxStep1 .kbx-said"), S.setupErr ? errorRow("storage")
        : S.cellErr && !S.cell ? errorRow("no_setup") : null, "");
      // step 2: the paste and Connect, then "Connected to your KernelBox"
      const linking = S.phase === "linking";
      const cb = q("#kbxConnect");
      cb.disabled = linking;
      cb.querySelector(".kbx-lbl").textContent = linking
        ? /* not a wait: the step's line carries the clock */ "Connecting…" : "Connect";
      q("#kbxPaste").disabled = linking;
      q("#kbxStep2 .kbx-mark").classList.toggle("on", arrived && connected);
      const st = S.status, line2 = arrived && connected
        ? ["Connected to your KernelBox", spendText(st), gpuNames(st && st.gpu_catalog)].filter(Boolean).join(" · ")
        : "";
      said(q("#kbxStep2 .kbx-said"), rowOf(S.linkErr) || (arrived && S.err ? rowOf(S.err) : null), line2,
           linking ? { label: "Connecting to your KernelBox", at: S.linkAt } : null);
      // step 3: Start a GPU, one clock while it runs, then that clock's last reading
      const w = S.warm, running = !!(w && w.ms == null);
      const wb = q("#kbxWarm");
      wb.disabled = !connected || running;
      wb.querySelector(".kbx-lbl").textContent = running
        ? /* not a wait: the step's line carries the clock */ "Starting…" : "Start a GPU";
      const gname = (gt) => (win.Boundary && Boundary.gpuName ? Boundary.gpuName(gt) : gt) || "Your GPU";
      q("#kbxStep3 .kbx-mark").classList.toggle("on", !!(w && w.ms != null && !w.err));
      said(q("#kbxStep3 .kbx-said"), w && w.err ? rowOf(w.err) : null,
           w && w.ms != null
             ? gname(w.gpu) + " is ready (started in " + (Math.floor(w.ms / 100) / 10).toFixed(1) + " s)" : "",
           running ? { label: "Starting " + gname(w.gpu), at: w.startedAt } : null);
      // the script carries the limit typed there, whoever set it (the limit's own "higher limit" button too)
      const usdBox = q("#kbxUsd");
      if (!S.usdBad && (doc.activeElement !== usdBox || !S.usdHeld) && Number(usdBox.value) !== S.usd) {
        usdBox.value = String(S.usd);                   // a field typed into keeps what is typed, even mid-word
      }
      // the connected state: the daily limit, the linked browsers, and once disconnected only what Disconnect said
      if (mode === "manage") {
        q("#kbxManageBody").hidden = !S.link;
        // whether the KernelBox answers: after a call it did not answer, it is "not answering" until one is answered
        const conn = q("#kbxConnLine");
        conn.textContent = "";
        if (S.link) words(conn, ["Your KernelBox: " + (S.silent ? "not answering" : "connected"), spendText(st)]
          .filter(Boolean).join(" · "));
        const capped = !!(st && typeof st.usd_per_day === "number" && Number.isFinite(st.usd_per_day));
        q("#kbxLimitRow").hidden = !capped;
        const old = gs().api === 1, lim = S.lim || {};
        q("#kbxCeilLine").textContent = ceilingLine(st) || "";
        q("#kbxLimit").disabled = q("#kbxLimitSet").disabled = !connected || old || !!lim.busy;
        said(q("#kbxLimitSaid"), lim.err ? { text: lim.err, acts: lim.script ? ["new_limit"] : [], link: true } : null,
             old ? UPDATE_TEXT : lim.ok || "", lim.busy ? { label: "Setting your daily limit", at: lim.at } : null);
        const bye = S.bye || {};
        q("#kbxDisconnect").disabled = !!bye.busy;
        const list = q("#kbxKeys");
        list.textContent = "";
        for (const k of S.keys || []) {
          const li = doc.createElement("li");
          const lab = doc.createElement("span");
          lab.className = "kbx-klabel"; lab.textContent = k.label || "A browser";
          li.append(lab);
          const mine = k.this || (S.link && k.key_id === S.link.key_id);
          if (mine) {
            const t = doc.createElement("span");
            t.className = "kbx-dim"; t.textContent = "(this browser)";
            li.append(" ", t);
          } else {
            const b = doc.createElement("button");
            b.type = "button"; b.className = "ks-wn-go kbx-revoke"; b.dataset.key = String(k.key_id);
            b.textContent = "Revoke";
            li.append(" ", b);
          }
          list.append(li);
        }
        const others = (S.keys || []).some((k) => !(k.this || (S.link && k.key_id === S.link.key_id)));
        q("#kbxDropOthers").disabled = !others || !!bye.busy;
        // Disconnect's words: a warning when nothing was stopped there (with "Disconnect anyway" until it goes on)
        const byeRow = bye.text && bye.warn ? { text: bye.text, bad: bye.bad, acts: bye.acts || [] } : null;
        // while the row offers Try again and Disconnect anyway, Stop everything is not drawn a second time
        q("#kbxDisconnect").style.visibility = byeRow && byeRow.acts.length && !bye.busy ? "hidden" : "";
        said(q("#kbxManageSaid"), byeRow || (bye.text || bye.busy ? null : rowOf(S.keysErr) || rowOf(S.err)),
             byeRow ? "" : bye.text || "", bye.busy ? { label: "Stopping everything on your GPU", at: bye.at } : null);
      }
    }
    function ensureDialog() {
      if (dlg || !doc.body) return dlg;
      dlg = doc.createElement("dialog");
      dlg.id = "kbxDlg";
      dlg.className = "ks-wn kbx-dlg";
      dlg.setAttribute("aria-labelledby", "kbxTitle");
      dlg.innerHTML = dialogHtml();
      doc.body.appendChild(dlg);
      dlg.addEventListener("click", onDialogClick);
      dlg.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && ev.target && ev.target.id === "kbxPaste") { ev.preventDefault(); connectPasted(); }
        if (ev.key === "Enter" && ev.target && ev.target.id === "kbxLimit") { ev.preventDefault(); setLimit(); }
      });
      dlg.querySelector("#kbxUsd").addEventListener("input", (ev) => {
        const v = Math.min(Number(ev.target.value), MAX_USD);   // the script refuses more, so the field never holds it
        if (Number(ev.target.value) > MAX_USD) ev.target.value = String(MAX_USD);
        // the script takes any amount above 0, as the limit row does
        // the script takes any amount above 0, as the limit row does; an empty or bad field copies nothing
        S.usdHeld = true; S.usdBad = !(Number.isFinite(v) && v > 0);
        if (!S.usdBad) S.usd = Math.round(v * 100) / 100 || 0.01;
        paintDialog();
      });
      return dlg;
    }
    // `which`: "setup" or "manage"; `focus`: the id of the control to put the focus on.
    async function openDialog(which, focus) {
      if (previewing()) { if (win.KPreview) win.KPreview.ask(); return; }   // setup, Limit and disconnect: actions
      await domReady();
      if (!ensureDialog()) return;
      if (win.KChrome && win.KChrome.closeAll) win.KChrome.closeAll(true);
      mode = which === "manage" && S.link ? "manage" : "setup";
      if (!dlg.open) openedAt = performance.now();
      // a dialog opened anew says nothing of a limit set or a Disconnect before it
      S.lim = null;
      if (!(S.bye && S.bye.busy)) S.bye = null;
      // a field typed into holds only while the dialog stays open; an ask past the ceiling (S.usdAsk) fills it
      if (!dlg.open || S.usdAsk != null) { S.usdHeld = S.usdAsk != null; S.usdBad = false; }
      if (S.usdAsk != null) { S.usd = S.usdAsk; S.usdAsk = null; }
      if (mode === "manage") {
        const st = S.status, inp = dlg.querySelector("#kbxLimit");
        inp.value = st && typeof st.usd_per_day === "number" ? usdText(st.usd_per_day) : "";
        // the limit in force, which another browser may have moved, and whether this KernelBox takes a new limit at all,
        // from its GPU route (an old one does not); a field typed in since it opened
        // stays what was typed, even when that equals what it held
        const typed = { yes: false };
        inp.addEventListener("input", () => { typed.yes = true; }, { once: true });
        if (S.link) gpuStatus().then(() => {
          const now = S.status;
          if (!typed.yes && now && typeof now.usd_per_day === "number") inp.value = usdText(now.usd_per_day);
          paintDialog();
        }, () => {});
      }
      // the dialog opens with its script buttons (or the list of browsers) in place, so nothing grows after it opens; a
      // serve or a KernelBox that is slow to answer gets 2 s
      const by = (ms) => new Promise((r) => setTimeout(r, ms));
      if (mode === "setup") {
        S.warm = S.warm && S.warm.ms == null ? S.warm : null;
        await Promise.race([Promise.all([setupId(), cellInfo().catch(() => {})]), by(2000)]);
      } else await Promise.race([listKeys().catch(() => {}), by(2000)]);
      paintDialog();
      if (!dlg.open) dlg.showModal();
      const f = focus && dlg.querySelector("#" + focus);
      if (f && !f.disabled) f.focus();
    }
    async function connectPasted() {
      const inp = dlg && dlg.querySelector("#kbxPaste");
      if (!inp || S.phase === "linking") return;
      await ready;
      const got = parsePaste(inp.value, pageUrl());
      if (!got || got.error) { S.linkErr = { code: got ? got.error : "bad_paste" }; paintDialog(); return; }
      // a pasted whole link names a setup: only this browser's own, as an opened link does
      if (got.setup && got.setup !== (await storedSetup())) {
        S.foreign = inp.value.trim(); S.linkErr = { code: "wrong_browser" }; paintDialog(); return;
      }
      linkWith(got.kbox, got.code).catch(() => failLink("unreachable"));
    }
    // The copy buttons say "Copied" for a moment, in the room their hidden copy keeps, so nothing moves.
    function copy(text, btn) {
      const lbl = btn && btn.querySelector(".kbx-lbl");
      const said = (ok) => {
        if (!lbl) return;
        const was = lbl.dataset.label || lbl.textContent;
        lbl.dataset.label = was;
        lbl.textContent = ok ? "Copied" : was;
        clearTimeout(btn._kbxCopied);
        btn._kbxCopied = setTimeout(() => { lbl.textContent = was; }, 1400);
      };
      const board = win.navigator.clipboard;
      if (board && board.writeText) return board.writeText(text).then(() => said(true), () => said(false));
      if (win.KChrome && win.KChrome.copyText) win.KChrome.copyText(text, null);
      said(true);
    }
    // The filled script as a file named kbox_install.py, the name the note runs.
    function download(text) {
      const url = win.URL.createObjectURL(new win.Blob([text], { type: "text/x-python;charset=utf-8" }));
      const a = doc.createElement("a");
      a.href = url;
      a.download = SCRIPT_FILE;
      a.hidden = true;
      dlg.append(a);
      a.click();
      a.remove();
      win.setTimeout(() => win.URL.revokeObjectURL(url), 10000);
    }
    function onDialogClick(ev) {
      const t = ev.target;
      if (t === dlg || t.closest(".ks-wn-x")) { dlg.close(); return; }
      const b = t.closest("button");
      if (!b) return;
      if (b.dataset.act) act(b.dataset.act, b);
      else if (b.id === "kbxConnect") connectPasted();
      else if ((b.id === "kbxCopyScript" || b.id === "kbxDownload") && S.cell && S.setup) {
        const script = fillScript(S.cell.script, pageUrl(), bundleUrl(), S.setup, S.usd);
        if (b.id === "kbxCopyScript") copy(script, b); else download(script);
      }
      else if (b.id === "kbxWarm") startGpu();
      else if (b.classList.contains("kbx-revoke")) revokeKey(b.dataset.key);
      else if (b.id === "kbxDropOthers") dropOthers();
      else if (b.id === "kbxDisconnect") disconnect();
      else if (b.id === "kbxLimitSet") setLimit();
    }

    // Painting never stops the protocol: a paint that throws is logged, and the answer or cancel that asked for it
    // goes on.
    function paint() {
      try { syncCaps(); paintDialog(); } catch (e) { if (win.console) win.console.error(e); }
      // the GPU chip (boundary.js) draws the toggle, its face and the popover's rows from view()
      try { doc.dispatchEvent(new win.CustomEvent("kscope:kbox-gpu")); } catch (e) {}
    }

    const ready = reload();
    // -> true when the link was this browser's to take, tried
    async function takeLink(l) {
      // a serve that relays nobody's runs, such as an install with Your Modal GPU off, opens no setup for a link
      if (!S.own) return false;
      if (!l.error && l.setup === (await storedSetup())) {
        // only the browser whose waiting setup this link names takes it; the dialog opens first, so its checks
        // hold as the link arrives
        await openDialog("setup");
        if (await linkWith(l.kbox, l.code).catch(() => failLink("unreachable"))) return true;
        if (S.link && chosen()) await refresh();
        return true;
      }
      if (l.error) S.linkErr = { code: l.error };
      else {
        S.foreign = pageUrl() + "#kbox-link=" + host(l.kbox) + "/" + l.code + "/" + l.setup;
        S.linkErr = { code: "wrong_browser" };
      }
      await openDialog("setup");
      return false;
    }
    async function start() {
      await Promise.all([ready, statusReady]);
      if (previewing()) return;
      if (fromLink && await takeLink(fromLink)) return;
      if (S.link) S.phase = "linked";
      paint();
      if (S.link && chosen()) await refresh();
    }
    const host = (o) => String(o || "").replace(/^https:\/\//, "");
    start().catch(() => {}).then(paint);
    // A link pasted into this tab's own address bar changes only the hash, so no load reads it.
    if (win.addEventListener) win.addEventListener("hashchange", () => {
      const l = parseLink(win.location.hash);
      if (!l || previewing()) return;
      wipe();
      Promise.all([ready, statusReady]).then(() => takeLink(l)).catch(() => {}).then(paint);
    });

    Object.assign(api, { ready, view, choose, act, refresh, openDialog, runStamped, serverOnly, disconnect, dropOthers,
      revokeKey, listKeys, ownCatalog: () => (ownOn() ? view().catalog || { gpus: [] } : null),
      // what the GPU chip reads and asks while its popover is open with Your Modal GPU on (boundary.js)
      gpuState, gpuQueue, gpuStatus, gpuKeepWarm, gpuStopWarm, gpuCancel });
    return S;
  }

  return { install, b64url, unb64url, kboxOrigin, parseLink, parsePaste, signedText, browserLabel,
           validateInstallInfo, fillScript, answerParts, submissionIds, codeWord, errorRow, capsBlocks,
           spendText, ceilingLine, budgetWords, clip, gpuRefusal, stopOutcome, windowText, RELAYED_TOOLS,
           INCLUDED_GPU, STOP_UPDATE_TEXT };
});
