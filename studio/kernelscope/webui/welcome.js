"use strict";
// window.KWelcome: the first-run Welcome dialog (docs/WELCOME.md). Its text is the Welcome section of
// webui/first_words.md, fetched uncached as a page file so a release changes it without a rebuild, and so the visitor
// preview records it as the repo's own bytes (studio/cloud/preview_build.py scan): its words, "password" among them,
// are no piece of a builder's secret there, as they would be in the page shell. It opens by itself on the first visit
// and whenever the text's id changes, and from Help or the palette any time. FALLBACK stands in without the file.
// In a visitor's tab that can sign up here, it also opens as an invite's link lands, and holds the sign-up form near
// its top (:::register), which Register in the top bar opens again (openSignUp).
// Shared links never open it automatically. Automated browsers are left alone unless ?welcome=auto,
// ?welcome=show or #welcome. ?welcome=off quiets it.
// Where the file also holds the Public introduction, the Welcome of www.cudaexplorer.com, a button in the footer shows
// it in the same box, and a button there goes back.
(function () {
  // Read the landing address as app.js does, before a failed share or a later navigation can replace it.
  const sharedLanding = !!(window.KSubject && KSubject.parseHash(location.hash).share);
  const URL_MD = "first_words.md";      // relative: the gateway mounts the app under a prefix
  const SEEN_KEY = "ks:welcome:seen";
  const OPENED_KEY = "ks:welcome:opened";
  const FETCH_MS = 8000;
  const MAX_CHARS = 20000;              // a runaway text is cut, not rendered whole

  // Shown when first_words.md or its Welcome cannot be read. Same format as the Welcome's text.
  const FALLBACK = [
    "id: fallback", "title: Welcome to CUDA Explorer", "update: show", "---",
    "CUDA Explorer shows the SASS your CUDA compiles to, line by line, and can run, time or trace it on a GPU server.",
    "",
    "- [The guide](guide.html) is an illustrated manual with a quickstart.",
    "- Pin a build with **ref** and turn on **diff** in SASS to compare an edit.",
    "",
    "The `?` in the header opens help, and **Welcome** there brings this page back.",
  ].join("\n");

  const $ = (id) => document.getElementById(id);
  const lsGet = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } };
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KS = () => window.KSettings;

  // Front matter, then a Markdown subset (## headings, - lists, paragraphs, **bold**, `code`, [text](url), :::name
  // blocks), everything escaped first.
  function hash(s) {                     // FNV-1a: a stable id for a file with none
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return "h" + h.toString(16);
  }

  function parse(text) {
    text = String(text == null ? "" : text).replace(/\r\n?/g, "\n").slice(0, MAX_CHARS);
    let meta = {}, body = text;
    const m = /^(?:[^\n]*\n)*?---[ \t]*(?:\n|$)/.exec(text);
    if (m) {
      const head = text.slice(0, m.index + m[0].length).replace(/---[ \t]*\n?$/, "");
      const lines = head.split("\n").filter((l) => l.trim() && !/^#/.test(l.trim()));
      // Only our own keys make a head.
      if (lines.length && lines.every((l) => /^(id|title|notice|update)\s*:/i.test(l))) {
        lines.forEach((l) => { const i = l.indexOf(":"); meta[l.slice(0, i).trim().toLowerCase()] = l.slice(i + 1).trim(); });
        body = text.slice(m.index + m[0].length);
      }
    }
    return {
      id: meta.id || hash(text),
      title: meta.title || "Welcome to CUDA Explorer",
      notice: meta.notice || "",
      update: meta.update === "quiet" ? "quiet" : "show",
      body,
    };
  }

  // Targets: a path beside this page, http(s), or viewer: (the ISA viewer, where there is one).
  function viewerHref() {
    // The same answer every ISA link gets; the gateway sibling alone without the panes module.
    try {
      if (window.Panes && Panes.sassIsaBase) return Panes.sassIsaBase() || "";
      return (window.IsaLinks && IsaLinks.gatewayViewerBase(location)) || "";
    } catch (e) { return ""; }
  }
  function safeHref(u) {
    if (u === "viewer:") return viewerHref() || null;
    // The URL parser normalises control characters and backslashes into something else (`\\host` -> https://host): refuse them.
    if (/[\u0000-\u0020\u007f\\]/.test(u) || u.startsWith("//")) return null;
    let r;
    try { r = new URL(u, location.href); } catch (e) { return null; }
    if (r.protocol !== "http:" && r.protocol !== "https:") return null;
    // beside this page, or an explicit http(s) link
    return /^https?:/i.test(u) || r.origin === location.origin ? u : null;
  }
  // A shortcut the Welcome writes for both systems ("Ctrl/⌘+K") reads anywhere; the dialog spells it for this one, as
  // the header gear's tip does (chrome.js): "Ctrl+K" on Linux and Windows, "⌘K" on a Mac. The file's id is its front
  // matter, so this changes no one's "seen".
  const keysHere = (s) => String(s).replace(/Ctrl\/\u2318\+([^\s`*)]+)/g, (_, k) =>
    (window.KChrome && KChrome.isMac ? "\u2318" : "Ctrl+") + k);
  function inline(s) {
    const codes = [];
    let t = esc(keysHere(s)).replace(/`([^`]+)`/g, (_, c) => { codes.push("<code>" + c + "</code>"); return "\u0000" + (codes.length - 1) + "\u0000"; });
    t = t.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
      const href = safeHref(url.replace(/&#39;/g, "'").replace(/&amp;/g, "&"));   // undo esc: escHtml escapes ' too
      return href ? '<a href="' + esc(href) + '" target="_blank" rel="noopener">' + label + "</a>" : label;
    });
    t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // {*:words}: a small * whose tooltip is the words (wireTips shows it); {small:words}: smaller, lighter words
    t = t.replace(/\{\*:([^{}]+)\}/g, (_, tip) => {
      const id = "ksWcTip" + (++tipSeq);
      return '<span class="ks-wc-ast"><button type="button" class="ks-wc-ast-btn" aria-label="note" ' +
        'aria-expanded="false" ' +
        'aria-describedby="' + id + '">*</button><span class="ks-wc-tip" role="tooltip" id="' + id + '">' +
        tip.trim() + "</span></span>";
    });
    t = t.replace(/\{small:([^{}]+)\}/g, '<small class="ks-wc-small">$1</small>');
    return t.replace(/\u0000(\d+)\u0000/g, (_, i) => codes[+i]);
  }
  let tipSeq = 0;

  const phone = () => document.body.classList.contains("ks-mobile");
  const acctShown = () => { const a = $("ksAcct"); return !!a && !a.hidden; };
  // The header's target menu, which lists every demo (breadcrumb.js); a phone hides the breadcrumb and picks the kernel
  // with the header's native select instead (index.html .ks-kernel-native).
  function targetMenu() {
    const el = phone() ? $("kernel") : document.querySelector('#ksCrumb .ks-crumb-seg[data-level="target"]');
    return el && el.offsetParent !== null ? el : null;
  }
  // The kernels that menu offers, as the header's native select lists them (app_nav.js fills it on every width), so a
  // preview of one kernel is not told to pick another. None listed yet counts as many, as before.
  function oneKernel() {
    const sel = $("kernel");
    return !!sel && [...sel.options].filter((o) => o.value && !o.disabled).length === 1;
  }

  function tipsToggle() {
    const el = document.querySelector("[data-kscope-tooltips-toggle]") || $("ksTipsBtn");
    return el && !el.hidden ? el : null;
  }

  // What each pointing block rings. `has`: the page has the place at all (else the block is left out); `find`: the
  // control; `pane`: the pane it lives in, shown first; `near`: the first of these that shows when the control cannot
  // (bringOut). The SM Latency Model button's way is the SASS header's ⋯; the columns button shows only over a listing with
  // columns (sasscols.js syncPresence), so its way is the SASS pane itself. `say`: the control, in the sentence said
  // aloud when its ring lights.
  const pill = (id) => document.querySelector('.pane-pill[data-pane="' + id + '"]');
  const PLACES = {
    targets: { has: () => !!targetMenu() && !oneKernel(), find: targetMenu,
               say: () => (phone() ? "the kernel menu" : "the target menu") + " at the top of the page" },
    tooltips: { has: () => !!tipsToggle(), find: tipsToggle, say: () => "the Tips switch in the header" },
    columns: { has: () => !!$("sassPane"), pane: "sass", find: () => $("sassColBtn"),
               near: () => [$("sassPane"), pill("sass")], say: () => "the columns button in the SASS header" },
    perfmodel: { has: () => !!$("sassPipeToggle"), pane: "sass", find: () => $("sassPipeToggle"),
                 near: () => [document.querySelector("#sassPane > .pane-head .tb-more"), pill("sass")],
                 say: () => "the SM Latency Model button in the SASS header" },
    // behind the door the workspace item is folded into the account box (account.js), whose button says it
    workspace: { has: () => !!$("wsChip"), find: () => (acctShown() ? $("ksAcctBtn") : $("wsChip")),
                 say: () => (acctShown() ? "your account button in the header" : "the workspace button in the header") },
  };

  // The person's own workspace on a hosted studio (serve/status.py `workspace`, server.py workspace_report): its idle
  // window and data limit, or null on a plain local serve, at the owner's root, or before the status answers.
  function personalWorkspace() {
    // the workspace item's newest status first (wsdata.js reads it again on its own), else the page's
    const shown = window.KWsData && KWsData.workspace ? KWsData.workspace() : undefined;
    const st = shown === undefined && window.Panes && Panes.statusSync ? Panes.statusSync() : null;
    const w = shown !== undefined ? shown : st && st.workspace;
    if (!w || w.policy !== "personal" || w.shared !== false || !(w.ttl_hours > 0) || !(w.max_mib > 0)) return null;
    const words = window.KWsData || null;      // the workspace popover's own words for the same numbers
    return { idle: words ? words.hoursText(w.ttl_hours) : w.ttl_hours + " hours",
             size: words ? words.limitText(w.max_mib) : w.max_mib + " MiB" };
  }
  // a visitor's preview (preview.js, docs/VISITOR_PREVIEW.md): the door's stamp, or the status once it answers
  const previewing = () => !!(window.Panes && Panes.preview && Panes.preview());
  // the door's stamp alone (<html data-kg-preview="1">), which only a visitor's page carries: a person's or the
  // owner's tab whose session ended reads the preview's status for a moment, and is no visitor
  const stampedPreview = () => document.documentElement.getAttribute("data-kg-preview") === "1";

  // A note's words, with {grip}, {maximise} and {columns} drawn as the page shows those controls, so the reader knows
  // them on sight.
  const noteHtml = (text) => inline(text.trim())
    .replace(/\{(grip|maximise|columns)\}/g, (_, k) => FACES[k]());
  // A block's paragraphs (render parts them at a blank line), each a <p> of class ``cls``.
  const paras = (html, cls) => html.split("\n\n")
    .map((t) => "<p" + (cls ? ' class="' + cls + '"' : "") + ">" + t + "</p>").join("");

  // A card that points at a place on the page: any control of its own and "Show me where" at its top right, in the
  // same spot in every card, with its words flowing round them (welcome.css .ks-wc-ctl). `cls` names its classes
  // (ks-wc-<cls>, ks-wc-<cls>-t, ks-wc-<cls>-show). The words are one child of the card, so a phone's width, which
  // turns the card's children round to put the controls under the words, keeps its paragraphs in their order.
  function pointCard(place, cls, html, own) {
    const div = document.createElement("div");
    div.className = "ks-wc-card ks-wc-" + cls;
    div.innerHTML = '<div class="ks-wc-ctl">' + (own || "") +
      '<button type="button" class="ks-wc-btn ks-wc-show ks-wc-' + cls + '-show">Show me where</button></div>' +
      '<div class="ks-wc-words">' + paras(html, "ks-wc-" + cls + "-t") + "</div>";
    div.querySelector(".ks-wc-show").addEventListener("click", (e) => showWhere(e.currentTarget, place));
    return div;
  }

  // The guest bar (docs/WELCOME.md "The guest bar"): where the door holds a public invite (KPreview.publicInvite, any
  // state but "off"), one highlighted line above the opening paragraph, which a visitor opens to read what a guest can
  // do here and how to register. It is closed at every opening of the dialog, and a body drawn again keeps it as the
  // reader left it (barOpen). Its closed line says what the preview is, that registering is free and, under them and
  // only once fewer than ten are left, the places left. Opened, it holds the preview's note, which is then not drawn
  // at its own place, and the bar's own words with the register link. A signed-in person, a person in line and a
  // door with no public invite get no bar, and the Welcome is drawn as it was. The words are here and not in
  // first_words.md, so a tab that still runs an older welcome.js never draws them as a plain note.
  // The register link's words and the places left are the page's one way of saying them (KPreview.publicSays): the
  // places approximately and never as the exact count or the limit, and in the Welcome only once fewer than ten are
  // left, as "Fewer than 10 places left" (its `few`). From ten places up the bar says no count.
  const GUEST_BAR = {
    builds: "Guest preview: compile only", looks: "Guest preview: one example kernel",
    full: "Registration is full", closed: "Registration is closed for now",
    register: "**Registration is open while places last.** {places}{register}, or {login} if you have an account.",
    gone: "**No free accounts are left right now.** If you have an account, {login}.",
  };
  const publicInvite = () => (previewing() && window.KPreview && KPreview.publicInvite && KPreview.publicSays
    ? KPreview.publicInvite() : null);
  const visitorState = () => (previewing() && window.KPreview && KPreview.offersTemporary &&
    KPreview.offersTemporary() && KPreview.visitorState
    ? [KPreview.visitorState(), !!(KPreview.makingTemporary && KPreview.makingTemporary())] : null);
  let barOpen = false;
  function guestBar() {
    const pub = publicInvite();
    if (!pub || pub.state === "off" || (window.KLine && KLine.on())) return null;
    const bar = document.createElement("details"), sum = document.createElement("summary");
    const body = document.createElement("div"), words = document.createElement("div");
    const open = pub.state === "open", says = open ? KPreview.publicSays() : null;
    bar.className = "ks-wc-guestbar" + (open ? "" : " ks-wc-gb-gone");
    body.className = "ks-wc-gb-body";
    // while places are left, the closed line's second half is the register link itself, so a press on it goes
    // straight to the join page, and a press anywhere else on the line opens the bar; once fewer than ten places
    // are left, they follow on a line of their own
    const few = open && says.few ? esc(says.few) : "";
    sum.innerHTML = '<span class="ks-wc-gb-what">' + esc(KPreview.builds() ? GUEST_BAR.builds : GUEST_BAR.looks) +
      '</span><span class="ks-wc-gb-dot" aria-hidden="true">·</span>' +
      (open ? KPreview.publicLinkHtml(says.register, "ks-wc-gb-reg") +
          (few ? '<span class="ks-wc-gb-left">' + few + "</span>" : "")
        : '<span class="ks-wc-gb-reg">' + esc(GUEST_BAR[pub.state]) + "</span>");
    // the bar's own words, after the preview's note (render): how to register, with the few places as a sentence
    // of their own, or that no place is left and, where the visitor holds no invite, the door's words on asking
    // for one
    const fill = { register: open ? KPreview.publicLinkHtml(says.register) : "", login: KPreview.linkHtml("login"),
                   places: few ? few + ". " : "" };
    words.className = "ks-wc-gb-words";
    words.innerHTML = "<p>" + inline(open ? GUEST_BAR.register : GUEST_BAR.gone)
      .replace(/\{(register|login|places)\}/g, (_, k) => fill[k]) + "</p>";
    if (!open && KPreview.byInvite()) KPreview.appendNotPublic(words);
    bar.appendChild(sum);
    bar.appendChild(body);
    bar.open = barOpen;
    bar.addEventListener("toggle", () => { barOpen = bar.open; });
    return { el: bar, body, words, open };
  }

  // Keep the open choice across redraws, including the availability check and the temporary account request.
  const cpuOnly = () => !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  let openEntry = "";
  function visitorEntry(bar) {
    const P = window.KPreview;
    if (bar || !previewing() || !P || !P.offersTemporary || !P.offersTemporary()) return null;
    if ((window.KLine && KLine.on()) || (P.signUpHere && P.signUpHere())) return null;
    const st = P.visitorState ? P.visitorState() : { available: true, reason: "", code: "" };
    const builds = !!(P.builds && P.builds());
    const canShare = !!(P.shares && P.shares());
    const box = document.createElement("div");
    box.className = "ks-wc-entry";
    const grid = document.createElement("div");
    grid.className = "ks-wc-entry-grid";
    box.appendChild(grid);

    const choices = [];
    function expand(key) {
      openEntry = key;
      for (const { button, section } of choices) {
        const open = button.dataset.wcEntry === key;
        button.setAttribute("aria-expanded", String(open));
        section.hidden = !open;
      }
    }
    function choice(key, label, tip) {
      const button = document.createElement("button"), section = document.createElement("section");
      button.type = "button";
      button.className = "ks-wc-entry-btn";
      button.id = "ksWcChoice-" + key;
      button.dataset.wcEntry = key;
      button.textContent = label;
      button.title = tip;
      section.id = "ksWcEntry-" + key;
      section.className = "ks-wc-note ks-wc-entry-" + key;
      section.setAttribute("aria-labelledby", button.id);
      button.setAttribute("aria-controls", section.id);
      button.addEventListener("click", () => {
        expand(openEntry === key ? "" : key);
        // Cancelling a pending captcha during click capture can redraw Welcome before this handler runs.
        if (!button.isConnected) redraw();
      });
      choices.push({ button, section });
      grid.appendChild(button);
      box.appendChild(section);
      return section;
    }

    // the guest's choice holds unless another is pressed, so it has no button of its own to choose it (welcome.css
    // draws its name a shade stronger)
    const guest = choice("guest", "Guest (compile only)", builds
      ? (canShare ? "Compile CUDA and share a link." : "Compile CUDA without an account.")
      : "Explore the example kernel.");

    const temp = choice("temporary", "Temporary Account" + (cpuOnly() ? "" : " (GPU)"), "Try a private workspace.");
    // the temporary account's one text, which the marker's Create account dialog shows too (preview.js)
    const details = document.createElement("div");
    details.className = "ks-wc-temp-words";
    details.innerHTML = P.temporaryParagraphs().map((p) => "<p>" + esc(p) + "</p>").join("");
    const tempBtn = document.createElement("button");
    tempBtn.type = "button";
    tempBtn.className = "ks-wc-entry-btn ks-wc-entry-primary";
    tempBtn.textContent = "Start a temporary account";
    tempBtn.disabled = !st.available || !!(P.makingTemporary && P.makingTemporary());
    const err = document.createElement("div");
    err.id = "ksWcTempReason";
    err.className = "ks-wc-entry-err";
    err.setAttribute("role", "alert");
    err.hidden = st.available;
    if (!st.available) {
      err.textContent = st.reason || "Temporary accounts are unavailable right now.";
      temp.setAttribute("aria-describedby", err.id);
      tempBtn.setAttribute("aria-describedby", err.id);
    }
    tempBtn.addEventListener("click", () => P.makeTemporary && P.makeTemporary(tempBtn, err, (msg) => {
      const liveErr = dlg && dlg.querySelector(".ks-wc-entry-err");
      if (liveErr) { liveErr.textContent = msg; liveErr.hidden = false; }
    }));
    temp.append(details, tempBtn, err);

    const login = choice("login", "Login", "Return to your saved workspace.");
    const saved = document.createElement("p");
    saved.textContent = "Existing account: log in to your saved workspace and kernels.";
    const loginLink = document.createElement("a");
    loginLink.className = "ks-wc-entry-btn";
    loginLink.href = P.doorUrl("login");
    loginLink.dataset.pv = "login";                       // a plain press opens the Login dialog (preview.js)
    loginLink.textContent = "Login";
    login.append(saved, loginLink);

    expand(openEntry);
    return { el: box, guest, loginLink };
  }

  // A temporary account's Welcome starts with its two ways out, which are the account box's own buttons (account.js
  // KAccount): Make my account permanent, where the door lets it be kept (the account state's can_set), and Log out and
  // delete my account, which opens the Log out dialog as the box's Log out does.
  function accountEntry() {
    if (!temporary || !window.KAccount) return null;
    const box = document.createElement("div"), grid = document.createElement("div");
    box.className = "ks-wc-entry ks-wc-account";
    grid.className = "ks-wc-entry-grid ks-wc-two";
    const button = (id, look, words, act) => {
      const b = document.createElement("button");
      b.type = "button";
      b.id = id;
      b.className = "ks-wc-entry-btn " + look;
      b.textContent = words;
      b.addEventListener("click", () => { close(); act(); });
      grid.appendChild(b);
    };
    if (keepable) button("ksWcKeep", "ks-wc-keep", "Make my account permanent", () => KAccount.keep());
    button("ksWcLeave", "ks-wc-leave", "Log out and delete my account", () => KAccount.logOut());
    box.appendChild(grid);
    return box;
  }

  // `bar` is the guest bar this body is drawn with (guestBar), or null.
  function block(name, bodyText, bar) {
    const div = document.createElement("div");
    const place = PLACES[name];
    if (name === "workspace") {
      // Data & Privacy, folded. Where the serve reports this person's own hosted workspace it is the card that points
      // at the workspace button, with its numbers. A visitor of a door's preview gets the same words as a plain note,
      // without numbers the page does not know, since they are about to get such a workspace (owner). A
      // local serve or the owner's root shows none of it, because none of it is true there.
      const w = personalWorkspace();
      if (!w && !previewing() && !stampedPreview()) return null;
      const html = noteHtml(bodyText).replace(/\{(idle|size)\}/g,
        (_, k) => esc(w ? w[k] : k === "idle" ? "a set time" : "a set size"));
      if (w && place.has()) return pointCard(place, "workspace", html);
      div.className = "ks-wc-note ks-wc-workspace";
      div.innerHTML = paras(html, "ks-wc-workspace-t");
      return div;
    }
    // a block that points at a place the page lacks (a static host, a page without the SASS pane) is left out
    if (place && !place.has()) return null;
    if (name === "tooltips") {
      // the header pill itself (helptips.js), so the sentence above names what the reader sees there
      const card = pointCard(place, "tips", noteHtml(bodyText),
        '<button type="button" class="hdr-tips ks-wc-tips-switch" aria-label="Tooltips"></button>');
      if (window.KHelpTips) KHelpTips.pill(card.querySelector(".ks-wc-tips-switch"));
      return card;
    }
    if (place) return pointCard(place, name, noteHtml(bodyText));
    if (name === "register") return signUpBlock(bodyText);
    if (name === "preview" || name === "compile-only") {
      // only in a visitor's preview, where {login} and {join} are the sign-in dialog's own links (preview.js): the
      // compile-only note where the door lets visitors build one file (KPreview.builds), the preview's note elsewhere
      if (!previewing() || !window.KPreview) return null;
      if ((name === "compile-only") !== !!(KPreview.builds && KPreview.builds())) return null;
      div.className = "ks-wc-note ks-wc-preview";
      // a person waiting for a seat (line.js) is signed in already: the door's words for them, which it puts on the
      // line's page (frontdoor.py LINE_WELCOME, door_preview.Snapshot.in_line)
      if (window.KLine && KLine.on()) {
        const words = document.documentElement.getAttribute("data-kg-line-welcome");
        if (!words) return null;
        div.innerHTML = "<p>" + esc(words) + "</p>";
        return div;
      }
      // where sign-up needs an invite the visitor holds none of (KPreview.byInvite), Login alone and the door's words.
      // In the guest bar, Register is the public invite's link while it has places, and the door's words on asking
      // for an invite are the bar's own to say (guestBar).
      const byInvite = !!(KPreview.byInvite && KPreview.byInvite());
      const tempFirst = !!(KPreview.offersTemporary && KPreview.offersTemporary() && !bar);
      const offered = (!byInvite && !tempFirst) || !!(bar && bar.open);
      // {share:words} shows only where the door makes share links (KPreview.shares); a blank line parts paragraphs
      const shares = !!(KPreview.shares && KPreview.shares());
      // where a temporary account is offered in Register's place, pressing an action offers that account (preview.js)
      const text = (offered ? bodyText : bodyText.replace(" and {join}", tempFirst ? " and a temporary account" : ""))
        .replace(/\{share:([^{}]*)\}/g, (_, part) => (shares ? part : ""));
      const link = (k) => (k === "join" && bar ? KPreview.publicLinkHtml() : KPreview.linkHtml(k));
      div.innerHTML = paras(noteHtml(text).replace(/\{(login|join)\}/g, (_, k) => link(k)));
      if (byInvite && !bar) KPreview.appendNotPublic(div);
      return div;
    }
    if (name === "theme") {
      // the Settings theme, chosen from the start: dark, light or the system's (high contrast stays listed when chosen)
      if (!KS() || !KS().spec || !KS().spec("ui.theme")) return null;
      div.className = "ks-wc-note ks-wc-theme";
      div.innerHTML = '<label class="ks-wc-theme-row"><span>' + inline(bodyText.trim()) + "</span>" +
        '<select class="ks-wc-theme-sel"></select></label>';
      const sel = div.querySelector("select");
      paintThemeSel(sel);
      sel.addEventListener("change", (e) => KS().set("ui.theme", e.target.value, "welcome"));
      // the theme changed elsewhere (Settings, another tab) shows here too, so the select never names a stale one
      if (!themeWatched && KS().on) { themeWatched = true; KS().on("ui.theme", () => {
        const s = dlg && dlg.querySelector(".ks-wc-theme-sel");
        if (s) paintThemeSel(s);
      }); }
      return div;
    }
    // a phone shows one pane at a time, full screen, with no lines between panes and no maximise button; both notes
    // are drawn and the page's mobile mode (body.ks-mobile) shows one, so a window that crosses it says the right one
    div.className = "ks-wc-note" + (name === "panes" ? " ks-wc-on-computer" : name === "panes-phone" ? " ks-wc-on-phone" : "");
    div.innerHTML = paras(noteHtml(bodyText));
    return div;
  }
  // The sign-up block, :::register (docs/WELCOME.md). In a visitor's tab that can sign up here (KPreview.signUpHere):
  // the door's word on the tab's invite, the file's words, and the sign-up form. The form is the door's own join page
  // in a frame, so the one sign-up script runs it (studio/cloud/_frontdoor_pages.py JOIN_HTML); the frame is made only
  // once the block is on screen (mountFrame). An invite the door said is used, expired, withdrawn or not valid gets
  // its one line and no form. Anywhere else the block is left out.
  function signUpBlock(bodyText) {
    const P = window.KPreview;
    if (!previewing() || !P || !P.signUpHere) return null;
    const inv = P.invite(), here = P.signUpHere();
    if (!here && !(inv && !inv.ok)) return null;
    const div = document.createElement("div");
    div.className = "ks-wc-note ks-wc-register";
    // what the block says, so a body drawn again keeps the same block, and its frame, in place (putBody)
    div.dataset.says = here ? "form" : "gone";
    const word = !inv ? "" : inv.ok ? "<p><strong>" + esc(inv.text) + "</strong>" +
      (inv.places ? " " + esc(inv.places) : "") + "</p>" : "<p>" + esc(inv.text) + "</p>";
    div.innerHTML = word + (here ? "<p>" + noteHtml(bodyText) + '</p><div class="ks-wc-join"></div>' : "");
    return div;
  }
  // The join page in the sign-up block's slot, made once that block is in the dialog and the page has loaded, so it
  // never delays the page. It is made once: a body drawn again keeps the block where it is (putBody), since a frame
  // that moves in the page loads again and loses what was typed in it. The join page sizes the frame to its form, and
  // once the account is made it moves this whole tab on into the studio.
  function mountFrame(main) {
    const slot = main.querySelector(".ks-wc-register .ks-wc-join");
    if (!slot || slot.firstChild) return;
    if (document.readyState !== "complete") {
      addEventListener("load", () => mountFrame(main), { once: true });
      return;
    }
    const f = document.createElement("iframe");
    f.title = "Create your account";
    f.addEventListener("load", () => dressFrame(f));
    f.src = KPreview.doorUrl("join");
    slot.appendChild(f);
    // settings.js writes every theme and colour change on <html>, as its data-theme or its style (a pick in the Welcome
    // or Settings, the OS's own change under "system", custom colours), so the form is dressed again on each
    const watch = new MutationObserver(() => {
      if (!f.isConnected) { watch.disconnect(); return; }
      dressFrame(f);
    });
    watch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "style"] });
  }
  // The join page in the dialog's own colours and type: the dialog's computed values, given to the frame's page as one
  // style sheet. The page is the door's and of this origin, so this page may reach into it.
  function dressFrame(f) {
    let d = null;
    try { d = f.contentDocument; } catch (e) { d = null; }
    if (!d || !d.head || !dlg) return;
    const cs = getComputedStyle(dlg), v = (name) => cs.getPropertyValue(name).trim();
    // one sheet, written again when the theme changes (a pick in the Welcome's theme select, or anywhere else)
    const st = d.getElementById("ks-wc-dress") || d.createElement("style");
    st.id = "ks-wc-dress";
    st.textContent =
      ":root{color-scheme:" + (cs.colorScheme || "normal") + "}" +
      "body{background:transparent;color:" + cs.color + ";font-family:" + cs.fontFamily + "}" +
      "input{background:" + (v("--bg") || "transparent") + ";color:inherit;border-color:" + (v("--border") || "#888") + "}" +
      "button{background:" + (v("--accent") || "#2b6cb0") + ";color:" + (v("--bg") || "#fff") + "}" +
      "a{color:" + (v("--accent") || "inherit") + "}p.e{color:" + (v("--bad") || "#c53030") + "}";
    d.head.appendChild(st);
  }
  // The body drawn again in the dialog. A sign-up block that says what it said before stays where it is, with the
  // rest drawn around it, so its frame keeps the form as the person left it.
  function putBody(main, fresh) {
    const poster = main.querySelector(".ks-wc-film video");
    if (poster) releaseVideo(poster);
    const old = main.querySelector(":scope > .ks-wc-body > .ks-wc-register");
    const now = fresh.querySelector(":scope > .ks-wc-register");
    if (old && now && old.dataset.says === now.dataset.says) {
      const kids = [...fresh.childNodes], at = kids.indexOf(now);
      for (const n of [...old.parentNode.childNodes]) if (n !== old) n.remove();
      old.before(...kids.slice(0, at));
      old.after(...kids.slice(at + 1));
    } else main.replaceChildren(fresh);
    mountFrame(main);
  }
  // every theme Settings offers, in its words less the "(default)" mark (settings_schema.js ui.theme), with the
  // system's last, after the themes themselves
  let themeWatched = false;
  function paintThemeSel(sel) {
    const now = KS().get("ui.theme");
    const all = KS().spec("ui.theme").options.map((o) => [o.v, o.l.replace(/ \(default\)$/, "")]);
    const opts = all.filter(([v]) => v !== "system").concat(all.filter(([v]) => v === "system"));
    sel.innerHTML = opts.map(([v, l]) => '<option value="' + v + '">' + esc(l) + "</option>").join("");
    sel.value = now;
  }
  const icon = (n, size) => (window.KIcons && KIcons.svg ? KIcons.svg(n, { size }) : "");
  const FACES = {
    grip: () => '<span class="ks-wc-face ks-wc-face-win" role="img" aria-label="grip">' + (icon("grip", 12) || "⋮⋮") +
      "</span>",
    maximise: () => '<span class="ks-wc-face ks-wc-face-win" role="img" aria-label="maximise">' +
      (icon("maximize", 14) || "⤢") + "</span>",
    columns: () => '<span class="ks-wc-face ks-wc-face-cols" role="img" aria-label="columns">' + icon("columns", 11) +
      "<span>columns</span>" + (icon("chevron", 11) || " ▾") + "</span>",
  };

  // a line that is only links, joined by " · "
  const LINK_ROW = /^\s*\[[^\]]+\]\([^)\s]+\)(\s*·\s*\[[^\]]+\]\([^)\s]+\))*\s*$/;
  // what the status said when the body was last drawn (Good to know's workspace words, and whether this is a visitor's
  // preview), so a status that changes either draws it again
  // ...and whether the target menu offers one kernel alone (oneKernel: Pick a demo), which a slow list settles late
  // ...and the door's word on its public invite (guestBar), which comes after the page and again at each opening
  // ...and whether this is a temporary account, and one it can keep (accountEntry), from the account state
  const statusWords = () => JSON.stringify([personalWorkspace(), previewing(), oneKernel(), publicInvite(), visitorState(),
                                            cpuOnly(), temporary, keepable]);
  let drawnStatus = "";
  // whether the body was last drawn with the film's poster leading the text (render), so a window that crosses the
  // small-window rule draws it again (init). An Overview keeps the stage ahead of the text even if playback fails.
  // The tutorial alone leads on a small window only.
  const posterLeads = () => !!stageFilm() && (overviews.length > 0 || smallWindow());
  let drawnLeading = false;
  // {gpu} and {arch} in the text: the GPU a visitor's preview offers to registered people, from the door's marks on
  // the page (data-kg-preview-gpu, shortened as the Execution line and the GPU chip shorten it, and
  // data-kg-preview-arch). A part written {gpu:…} holds words that promise that GPU, and shows only where the door
  // marks one, so the Welcome promises no GPU the studio may not have: no mark, a cpu-only box, or no preview.
  // Inside a shown part, a part in brackets that names an unknown value is left out, and a lone unknown value goes
  // with the space before it.
  function previewGpu() {
    const mark = (k) => (previewing() && document.documentElement.getAttribute(k)) || "";
    const dev = mark("data-kg-preview-gpu");
    return { gpu: dev && window.Boundary && Boundary.boardName ? Boundary.boardName(dev) : dev,
             arch: mark("data-kg-preview-arch") };
  }
  function gpuText(text) {
    const known = previewGpu();
    const unknownIn = (part) => (part.match(/\{(gpu|arch)\}/g) || []).some((p) => !known[p.slice(1, -1)]);
    return text.replace(/\{gpu:((?:[^{}]|\{(?:gpu|arch)\})*)\}/g, (_, part) => (known.gpu ? part : ""))
      .replace(/ ?\([^()]*\)/g, (part) => (unknownIn(part) ? "" : part))
      .replace(/ ?\{(gpu|arch)\}/g, (all, k) => (known[k] ? all.replace("{" + k + "}", known[k]) : ""));
  }
  // A heading, "## Words" or "##+ Words" for a folded section (docs/WELCOME.md): [whether it folds, its words].
  const HEADING = /^#{1,6}(\+?)\s+(.*)$/;
  // Discover More starts open. A redraw keeps each section as the reader left it.
  const DISCOVER = "Discover More";
  const openFolds = new Set([DISCOVER]);
  // A heading at the end of `root`, and where the lines under it go: `root` itself, or the body of the folded section
  // the heading opens and closes.
  function section(root, folds, words) {
    const h = document.createElement("h3");
    h.innerHTML = inline(words);
    if (!folds) { root.appendChild(h); return root; }
    const fold = document.createElement("details"), sum = document.createElement("summary");
    const key = h.textContent, inner = document.createElement("div");
    fold.className = "ks-wc-fold";
    if (key === DISCOVER) fold.classList.add("ks-wc-discover");
    inner.className = "ks-wc-fold-body";
    sum.appendChild(h);
    fold.appendChild(sum);
    fold.appendChild(inner);
    fold.open = openFolds.has(key);
    fold.addEventListener("toggle", () => { if (fold.open) openFolds.add(key); else openFolds.delete(key); });
    root.appendChild(fold);
    return inner;
  }
  // a line that is only a picture, ![alt](path beside the page)
  const PICTURE = /^\s*!\[([^\]]*)\]\(([^)\s]+)\)\s*$/;
  function picture(alt, url) {
    const href = safeHref(url);
    if (!href) return null;
    const fig = document.createElement("figure"), img = document.createElement("img");
    fig.className = "ks-wc-shot";
    img.src = href;
    img.alt = alt;
    img.decoding = "async";
    fig.appendChild(img);
    // The Welcome's own picture holds the place of the first frame while it loads.
    return url === POSTER && stageFilm() ? stage(fig) : fig;
  }

  function render(doc) {
    drawnStatus = statusWords();
    const root = document.createElement("div");
    root.className = "ks-wc-body";
    const lines = gpuText(String(doc.body || "")).split("\n");
    // sink: where the lines go now, the body or a folded section's (section); listTag: the open list's, UL or OL
    let para = [], list = null, listTag = "", item = null, itemText = "", dropped = false, sink = root;
    const foldBodies = [];
    const heading = (folds, words) => {
      const s = section(root, folds, words);
      if (s !== root) foldBodies.push(s);
      return s;
    };
    // The visitor entry or guest bar, or a temporary account's two buttons, come before the written blocks. They are
    // this server's, so the public introduction (doc.elsewhere) has none.
    const here = !doc.elsewhere;
    const bar = here ? guestBar() : null;
    if (bar) root.appendChild(bar.el);
    const entry = here ? visitorEntry(bar) : null;
    if (entry) root.appendChild(entry.el);
    const account = here && !entry ? accountEntry() : null;
    if (account) root.appendChild(account);
    const top = entry ? entry.el : account;
    const flush = () => {
      if (para.length) {
        const p = document.createElement("p");
        const text = para.join(" ");
        // A line of links joined by " · " is a row of links. welcome.css draws each dot in the gap before a link and
        // clips it at the row's edge, so a wrapped row never ends or starts a line on a dot.
        const links = LINK_ROW.test(text) ? text.match(/\[[^\]]+\]\([^)\s]+\)/g) : null;
        if (links && links.length > 1) {
          p.className = "ks-wc-links";
          p.innerHTML = links.map(l => '<span class="ks-wc-li">' + inline(l) + "</span>").join("");
        } else p.innerHTML = inline(text);
        sink.appendChild(p); para = [];
      }
      list = null; item = null;
    };
    for (let i = 0; i < lines.length; i++) {
      let l = lines[i];
      // the indented lines of a dropped bullet go with it, never onto the bullet before
      if (dropped && /^\s+\S/.test(l)) continue;
      dropped = false;
      const b = /^:::\s*([\w-]+)\s*$/.exec(l);
      if (b) {
        flush();
        const buf = [];
        while (++i < lines.length && !/^:::\s*$/.test(lines[i])) buf.push(lines[i]);
        // a block may open with its own heading, drawn above it and left out with it (and which ends the section
        // before it either way); a blank line in it parts its paragraphs ("\n\n" in its text), and its other line ends
        // are spaces, as in a paragraph
        const head = buf.length ? HEADING.exec(buf[0].trim()) : null;
        const body = (head ? buf.slice(1) : buf).join("\n").trim().replace(/\n\s*\n/g, "\u0001").replace(/\n/g, " ")
          .replace(/\u0001/g, "\n\n");
        const el = block(b[1], body, bar);
        if (el && (b[1] === "preview" || b[1] === "compile-only")) {
          if (bar) { bar.body.appendChild(el); continue; }
          if (entry) {
            // Move the rendered paragraphs, preserving the markdown and the door's links: the note's own into the
            // guest's section, and the door's words on asking for an invite (KPreview.appendNotPublic) into Login's.
            const parts = [...el.children];
            const invite = parts.filter((p) => p.matches(".ks-visitor-invite, .ks-visitor-contact"));
            entry.guest.prepend(...parts.filter((p) => !invite.includes(p)));
            entry.loginLink.before(...invite);
            continue;
          }
        }
        if (head) sink = el ? heading(!!head[1], head[2]) : root;
        // A theme row immediately before the bullets starts their list.
        if (el && b[1] === "theme" && /^[-*]\s+/.test(lines[i + 1])) {
          listTag = "ul";
          list = document.createElement(listTag);
          list.appendChild(document.createElement("li")).appendChild(el);
          sink.appendChild(list);
        } else if (el) sink.appendChild(el);
        continue;
      }
      const h = HEADING.exec(l);
      if (h) { flush(); sink = heading(!!h[1], h[2]); continue; }
      const pic = PICTURE.exec(l);
      if (pic) { flush(); const fig = picture(pic[1], pic[2]); if (fig) sink.appendChild(fig); continue; }
      // a bullet: [its number in a numbered list, its words]
      const li = /^(?:[-*]|(\d+)\.)\s+(.*)$/.exec(l);
      // A link to a missing ISA viewer leads nowhere: drop its bullet or a line it leads, which is about the viewer, or
      // the link and its " · " from a line that is only links (inside a sentence it stays as its plain label).
      if (/\]\(viewer:\)/.test(l) && !viewerHref()) {
        if (li) { item = null; dropped = true; continue; }
        if (/^\s*\[[^\]]*\]\(viewer:\)/.test(l)) continue;
        if (LINK_ROW.test(l))
          l = l.replace(/\s*·\s*\[[^\]]*\]\(viewer:\)|\[[^\]]*\]\(viewer:\)(\s*·)?\s*/g, "");
        if (!l.trim()) continue;
      }
      // a bullet whose whole text was a {gpu:…} part left out (gpuText) is left out too
      if (li && !li[2].trim()) { item = null; dropped = true; continue; }
      if (li) {
        const tag = li[1] ? "ol" : "ul";
        if (!list || listTag !== tag) {
          para.length && flush();
          list = document.createElement(tag);
          listTag = tag;
          if (li[1] && li[1] !== "1") list.start = +li[1];
          sink.appendChild(list);
        }
        item = document.createElement("li"); itemText = li[2]; item.innerHTML = inline(itemText); list.appendChild(item);
        continue;
      }
      // An indented line continues the bullet above it, as in Markdown.
      if (item && /^\s+\S/.test(l)) { itemText += " " + l.trim(); item.innerHTML = inline(itemText); continue; }
      if (!l.trim()) { flush(); continue; }
      if (list) { list = null; item = null; }
      para.push(l.trim());
    }
    flush();
    if (bar) bar.body.appendChild(bar.words);
    // a folded section whose blocks were all left out (a page without the places they point at) goes with them
    foldBodies.forEach((body) => { if (!body.children.length) root.removeChild(body.parentNode); });
    // The three choices and their open section, or a temporary account's two buttons, stay first. The separate guest
    // bar stays below a leading stage.
    drawnLeading = posterLeads();
    const poster = drawnLeading ? root.querySelector(":scope > .ks-wc-film") : null;
    if (poster) {
      if (top) top.after(poster);
      else root.insertBefore(poster, root.firstChild);
      const firstParagraph = root.querySelector(":scope > p");
      if (firstParagraph) firstParagraph.before(document.createElement("hr"));
    }
    return root;
  }

  // ------------------------------------------------------------------ loading
  let docP = null, doc = null, isReady = false, dlg = null, shownHere = false;
  // whether the open dialog shows the public introduction (doc.intro) in place of this server's Welcome
  let showingIntro = false;
  const shownDoc = () => (showingIntro && doc && doc.intro) || doc;
  const FIRST_KEY = "ks:welcome:first-open";     // this page session showed the Welcome (firstOpen)

  // A section of first_words.md: the lines after "# <heading>" up to the next message's heading
  // (lineinfo_split/first_words.py MESSAGES), or "" without one.
  const MESSAGE = /^# (Welcome|Public introduction|About|Login page|Sign in to do this)[ \t]*$/;
  function sectionOf(text, heading) {
    const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
    const at = lines.findIndex((l) => (MESSAGE.exec(l) || [])[1] === heading);
    if (at < 0) return "";
    const end = lines.findIndex((l, i) => i > at && MESSAGE.test(l));
    return lines.slice(at + 1, end < 0 ? lines.length : end).join("\n");
  }
  async function fetchDoc() {
    let text = null, intro = "";
    const ctl = typeof AbortController === "function" ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), FETCH_MS) : 0;
    try {
      // no-store, not no-cache: a 304 rides Last-Modified, which a rewrite inside one second leaves unchanged.
      const r = await fetch(URL_MD, { cache: "no-store", signal: ctl ? ctl.signal : undefined });
      // An HTML page instead of the markdown (a proxy's own page) falls back too, whatever it quotes; the file's own
      // notes before its first heading may open with an HTML comment, which is no page.
      if (r.ok) {
        const raw = await r.text();
        if (!/^\s*<(!doctype|html|head|body)\b/i.test(raw)) {
          text = sectionOf(raw, "Welcome");
          intro = sectionOf(raw, "Public introduction");
        }
      }
    } catch (e) { text = null; } finally { clearTimeout(timer); }
    if (text == null || !text.trim()) text = FALLBACK;
    // the Welcome of www.cudaexplorer.com, which the footer's button shows in this one's place, or null without it
    return { ...parse(text), intro: intro.trim() ? { ...parse(intro), elsewhere: true } : null };
  }
  const load = () => (docP || (docP = fetchDoc().then((d) => (doc = d))));

  // ------------------------------------------------------------------ dialog
  const helpBtn = () => $("ksHelpBtn"), helpRow = () => $("ksHelpWelcome");
  function paintDot(on) {
    if (helpBtn()) helpBtn().classList.toggle("ks-has-welcome", on);
    if (helpRow()) helpRow().classList.toggle("ks-mi-new", on);
  }

  // A press on a dialog's backdrop (the dialog element itself, outside its box) calls `then`, but only one that also
  // went down there: a press that starts inside and is let go over the backdrop (a selection or the film's scrub
  // dragged out) does not. The Welcome closes so, and the film's player as at Escape.
  function onBackdropPress(d, then) {
    let downOutside = false;
    const outside = (e) => e.target === d && !inBox(d.getBoundingClientRect(), e);
    d.addEventListener("pointerdown", (e) => { downOutside = outside(e); });
    d.addEventListener("click", (e) => {
      const was = downOutside;
      downOutside = false;
      if (was && outside(e)) then();
    });
    d.addEventListener("close", () => { downOutside = false; });
  }

  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksWelcome";
    dlg.className = "ks-wc";
    dlg.setAttribute("aria-labelledby", "ksWcTitle");
    dlg.innerHTML =
      '<div class="ks-wc-head"><div class="ks-wc-heading"><h2 id="ksWcTitle"></h2>' +
      '<span class="ks-wc-notice"></span></div>' +
      '<button type="button" class="ks-wc-x" aria-label="Close">×</button></div>' +
      '<div class="ks-wc-main"></div>' +
      '<div class="ks-wc-foot"><span class="ks-wc-hint"></span>' +
      '<button type="button" class="ks-wc-btn ks-wc-switch" hidden></button>' +
      '<button type="button" class="ks-wc-ok">Got it</button></div>' +
      // A screen reader announces the selected film and the place Show me where rings.
      '<p class="ks-wc-said" role="status" aria-live="polite"></p>';
    document.body.appendChild(dlg);
    dlg.querySelector(".ks-wc-x").addEventListener("click", close);
    dlg.querySelector(".ks-wc-ok").addEventListener("click", close);
    dlg.querySelector(".ks-wc-switch").addEventListener("click", () => switchIntro(!showingIntro));
    onBackdropPress(dlg, close);
    // a close by any route ends a flash, any Show me where still bringing its place out, and a press being swallowed
    dlg.addEventListener("close", () => {
      pointSeq++; pending = 0; redrawDue = false;
      endPointing("close");
      if (swallowing) swallowing.done();
    });
    // A key held through the end of a flash (holdKey): its repeats do nothing, so a held Escape does not close the
    // dialog and a held Enter does not start the flash again, and while the Escape that ended a flash is down, the
    // close it asks for is refused. This runs before onFlashKey, since it is added first.
    addEventListener("keydown", (e) => { if (held && e.repeat && e.key === held.key) stopEvent(e); }, true);
    dlg.addEventListener("cancel", (e) => { if (held && held.key === "Escape") e.preventDefault(); });
    wireTips();
    paintHint();
  }

  // The {*:words} tooltips (inline). Hover or keyboard focus shows one (welcome.css), and a press or tap pins it until
  // the next press elsewhere, since a phone has no hover. Each is placed under its * inside the text's scroll box, kept
  // within the box's width.
  function wireTips() {
    const main = dlg.querySelector(".ks-wc-main");
    const place = (ast) => {
      const tip = ast.querySelector(".ks-wc-tip");
      if (!tip) return;
      const a = ast.getBoundingClientRect(), m = main.getBoundingClientRect();
      const w = Math.min(300, main.clientWidth - 16);
      tip.style.width = w + "px";
      tip.style.left = Math.max(8, Math.min(a.left - m.left + a.width / 2 - w / 2, main.clientWidth - w - 8)) + "px";
      // touching the star's box, so the pointer keeps :hover on its way down into the tip
      tip.style.top = (a.bottom - m.top + main.scrollTop) + "px";
    };
    const pinned = () => [...main.querySelectorAll('.ks-wc-ast-btn[aria-expanded="true"]')];
    const unpin = () => pinned().forEach((b) => b.setAttribute("aria-expanded", "false"));
    // a shown tip that Escape hid (data-hush) stays hidden until the pointer or the focus leaves its star
    const show = (e) => { const ast = e.target.closest(".ks-wc-ast"); if (ast) { delete ast.dataset.hush; place(ast); } };
    const hushOff = (e) => {
      const ast = e.target.closest(".ks-wc-ast");
      if (ast && !(e.relatedTarget && ast.contains(e.relatedTarget))) delete ast.dataset.hush;
    };
    main.addEventListener("mouseover", show);
    main.addEventListener("focusin", show);
    main.addEventListener("mouseout", hushOff);
    main.addEventListener("focusout", hushOff);
    main.addEventListener("click", (e) => {
      const btn = e.target.closest(".ks-wc-ast-btn");
      if (!btn) return;
      const on = btn.getAttribute("aria-expanded") !== "true";
      unpin();
      if (on) { delete btn.parentNode.dataset.hush; place(btn.parentNode); }
      btn.setAttribute("aria-expanded", on ? "true" : "false");
    });
    // a click elsewhere puts a pinned tip away; a touch that only scrolls the text does not
    dlg.addEventListener("click", (e) => { if (!(e.target.closest && e.target.closest(".ks-wc-ast"))) unpin(); });
    // Escape hides a shown tip first, and closes the dialog only when none shows (WCAG 1.4.13)
    dlg.addEventListener("cancel", (e) => {
      const shown = [...main.querySelectorAll(".ks-wc-ast:not([data-hush])")]
        .filter((ast) => getComputedStyle(ast.querySelector(".ks-wc-tip")).display !== "none");
      if (!shown.length) return;
      e.preventDefault();
      unpin();
      shown.forEach((ast) => { ast.dataset.hush = "1"; });
    });
  }

  // The body drawn again (a late target menu, the ISA viewer found, the status come) at the place the reader had
  // scrolled to, with the focus on the same control as before. While a Show me where runs, it waits for the flash to
  // end, so the button the reader pressed and the card they read stay put.
  let redrawDue = false;
  function redraw() {
    if (!(dlg && dlg.open && doc)) return;
    if (pointing || pending) { redrawDue = true; return; }
    redrawDue = false;
    const main = dlg.querySelector(".ks-wc-main"), y = main.scrollTop, back = focusSpot(main);
    putBody(main, render(shownDoc()));
    main.scrollTop = y;
    if (back) focusSpot.restore(main, back);
  }
  const flushRedraw = () => { if (redrawDue && !pointing && !pending) redraw(); };

  // Where the focus sits in the body: its block (a card or a note, by its classes) and its role there (its tag and
  // classes, and which one of those it is). A link is known by where it goes, then by its words, since a link that
  // comes late (the ISA viewer) moves the others along. The same spot in a body drawn again is the equivalent control;
  // where that block is gone, the focus goes to Got it, never to the page.
  function focusSpot(main) {
    const a = document.activeElement;
    if (!a || a === main || !main.contains(a)) return null;
    const sel = (el) => el.tagName.toLowerCase() + [...el.classList].map((c) => "." + CSS.escape(c)).join("");
    const box = a.closest(".ks-wc-card, .ks-wc-note");
    const role = sel(a);
    return { block: box ? sel(box) : null, role, nth: [...(box || main).querySelectorAll(role)].indexOf(a),
             href: a.tagName === "A" ? a.getAttribute("href") : null, text: a.textContent };
  }
  focusSpot.restore = (main, s) => {
    const box = s.block ? main.querySelector(s.block) : main;
    let el = null;
    if (box && s.href !== null) {
      const links = [...box.querySelectorAll("a")];
      el = links.find((l) => l.getAttribute("href") === s.href) || links.find((l) => l.textContent === s.text);
    } else if (box) el = box.querySelectorAll(s.role)[s.nth] || box.querySelector(s.role);
    (el || dlg.querySelector(".ks-wc-ok")).focus({ preventScroll: true });
  };

  function show(d) {
    // a visitor who pressed Login or Create account while the words loaded is busy with it (preview.js openLogin,
    // openCreate): nothing opens over it
    if (document.querySelector("dialog#ksLogin[open], dialog#ksVisitorCreate[open]")) return;
    if (!dlg) build();
    pointSeq++;                               // a Show me where still bringing its place out belongs to the last opening
    pending = 0;
    redrawDue = false;
    endPointing("close");
    say("");
    showingIntro = false;                     // each opening starts with this server's own Welcome
    paintHead(d);
    openFolds.clear();
    openFolds.add(DISCOVER);
    barOpen = false;
    openEntry = "";
    // the places left and live temporary-account availability may have changed since the page loaded
    if (previewing() && window.KPreview && KPreview.askPublic) KPreview.askPublic();
    if (previewing() && window.KPreview && KPreview.askVisitorState) KPreview.askVisitorState();
    askFilm();                                // the first opening learns whether the door has a film
    const main = dlg.querySelector(".ks-wc-main");
    putBody(main, render(d));                 // rebuilt each time: the tooltips state is live
    if (!dlg.open) dlg.showModal();
    shownHere = true;
    welcomeBtn()?.classList.remove("ks-wb-pulse");
    lsSet(OPENED_KEY, "1");
    // any Welcome this page session showed counts as its first-open one (firstOpen), so a reload does not reopen it
    try { sessionStorage.setItem(FIRST_KEY, "1"); } catch (e) { /* none */ }
    lsSet(SEEN_KEY, d.id);                    // opening it is reading it
    paintDot(false);
    dlg.querySelector(".ks-wc-ok").focus();
  }
  // The title, the notice and the footer's switch for the text `d`, which is shown now.
  function paintHead(d) {
    // a last word in brackets ("Welcome to CUDA Explorer [BETA]") is a small tag after the title
    const title = dlg.querySelector("#ksWcTitle"), tag = /^(.*\S)\s*\[([^\][]+)\]\s*$/.exec(d.title);
    title.textContent = tag ? tag[1] : d.title;
    if (tag) {
      const t = document.createElement("span");
      t.className = "ks-wc-tag";
      t.textContent = tag[2];
      title.append(" ", t);
    }
    dlg.querySelector(".ks-wc-notice").textContent = d.notice;
    // the public introduction's notice says whose text it is, which is no request to the reader (welcome.css)
    dlg.classList.toggle("ks-wc-public", showingIntro);
    const sw = dlg.querySelector(".ks-wc-switch");
    sw.hidden = !(doc && doc.intro);
    sw.textContent = showingIntro ? "Back to the self-hosted welcome" : "See public deployment's introduction";
  }
  // The footer's switch: the public introduction in this server's Welcome's place, or back, from its top.
  function switchIntro(on) {
    if (!(dlg && dlg.open && doc && doc.intro)) return;
    showingIntro = on;
    pointSeq++;
    pending = 0;
    redrawDue = false;
    endPointing("close");
    openFolds.clear();
    openFolds.add(DISCOVER);
    paintHead(shownDoc());
    const main = dlg.querySelector(".ks-wc-main");
    putBody(main, render(shownDoc()));
    main.scrollTop = 0;
  }
  async function open() {
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
    show(await load());
  }
  // Register (preview.js): the Welcome opened at its sign-up block, with the focus in the form's first box once the
  // join page shows it there. False when the Welcome holds no form, as its FALLBACK text, shown when first_words.md
  // did not load, has no :::register block: Register then opens the join page itself.
  async function openSignUp() {
    await open();
    const card = dlg.querySelector(".ks-wc-register");
    if (!card || card.dataset.says !== "form") return false;
    card.scrollIntoView({ block: "nearest" });
    const f = card.querySelector("iframe");
    let box = null;
    try { box = f && f.contentDocument && f.contentDocument.getElementById("u"); } catch (e) { box = null; }
    if (box && !box.closest("[hidden]") && !box.disabled) box.focus();
    return true;
  }
  function close() { if (dlg && dlg.open) dlg.close(); }

  // ------------------------------------------------------------------ the film
  // The door serves each film as an AV1 WebM, an H.264 MP4 and a WebVTT file (studio/cloud/door_film.py).
  // The first available Overview supplies its stage's poster. Each version plays straight through from the start.
  const POSTER = "welcome.png";                 // the Welcome's own picture, also shown if a frame cannot load
  const FILM_KEY = "ks:welcome:film";           // localStorage: {line, at}, the second the reader left the film at
  const VOLUME_KEY = "ks:welcome:volume";
  const OVERVIEWS = { promo: "Chiptune", "promo-plain": "Not Chiptune" };
  const SILENCE = "Blissful Silence";
  const FILM_NAME = /^(welcome|promo|promo-plain)\.[0-9a-f]{16}\.(webm|mp4|vtt)$/;
  // the WebM's codec, named so that a browser without AV1 skips it for the MP4 without fetching a byte of it: AV1
  // Main profile, level 4.0, 8 bit, which holds the film's 1080p
  const WEBM_TYPE = 'video/webm; codecs="av01.0.08M.08"';
  const SEEK_S = 5;                             // an arrow key's step through the film
  const KEEP_S = 2;                             // how often a playing film's second is kept
  const SMALL_H = 800;                          // a window shorter than this, or a phone's, puts the film before the text
  const TURN_SLACK_S = 0.5;                     // a turn this close after where the film starts from is passed by
  const FRAME_S = 1 / 30;                       // a turn stops the film this early, so its chapter's last frame shows
  const CUT_HOLD_MS = 8000;                     // longest the old picture can cover a stalled cut
  const INSIDE_S = 0.0002;                      // and leaves it this far inside the end: the end's millisecond (clock)
  const FILM_TRIES = 3;                         // a film that fails this often in one page load loses its button
  const FILM_BUSY = "The film is busy just now. Try again in a moment.";
  const SETTLE_MS = 250;                        // a leave from Picture-in-Picture waits this long to see the film's state
  const CHAPTERS_TRIES = 4;                     // a chapters file the door answers 503 (busy) is asked this often in all
  const CHAPTERS_WAIT_MS = 1000;                // and this far apart
  // a cue's time as WebVTT writes it, whole: [hh:]mm:ss.ttt, its minutes and seconds under 60
  const VTT_TIME = /^(?:(\d{2,}):)?([0-5]\d):([0-5]\d)\.(\d{3})$/;
  // Each film has {kind, webm, mp4, vtt, line, length, lengthAsked, fails, broke, note}
  // (filmsOf): its three names and their line, its length in seconds from its WebVTT file (askLength) or 0 until known,
  // whether the page asked for that file, the presses whose film would not load or play (filmFailed), whether it
  // failed FILM_TRIES times (the stage then leaves it out), and the poster's line after such a press (FILM_BUSY).
  let film = null;              // the tutorial
  let overviews = [];           // the versions the door holds, in button order
  let filmAsked = false;        // this page asked the door, or read its mark, once (askFilm)
  let filmHeld = null;          // {line, at}: this page's own copy of FILM_KEY, so a browser without storage resumes
  let player = null;            // the open player (playFilm), or null
  let tutorialTab = false;      // reopening keeps the stage, reloading starts with the Overview

  const shown = (f) => !!f && !f.broke;
  const filmShown = () => shown(film);
  function stageFilm() {
    if (tutorialTab && filmShown()) return film;
    return overviews.find(shown) || (filmShown() ? film : null);
  }
  const smallWindow = () => phone() || innerHeight < SMALL_H;
  const filmUrl = (name) => (window.OwnerLink ? OwnerLink.doorRoot() : location.origin) + "/_kg/film" +
    (name ? "/" + name : "");
  // Each film has its own "<webm> <mp4> <vtt>" line. An unknown, duplicate or missing file invalidates the whole list.
  function filmsOf(line) {
    const sets = {}, out = {};
    for (const n of String(line || "").trim().split(/\s+/).filter(Boolean)) {
      const m = FILM_NAME.exec(n);
      if (!m) return {};
      const s = sets[m[1]] ||= {};
      if (s[m[2]]) return {};
      s[m[2]] = n;
    }
    for (const [word, s] of Object.entries(sets)) {
      if (!s.webm || !s.mp4 || !s.vtt) return {};
      out[word] = { ...s, kind: word === "welcome" ? "tutorial" : word, line: [s.webm, s.mp4, s.vtt].join(" "),
                    length: 0, lengthAsked: false, fails: 0, broke: false, note: "" };
    }
    return out;
  }
  function takeFilms(line) {
    const f = filmsOf(line);
    film = f.welcome || null;
    overviews = Object.keys(OVERVIEWS).map((key) => f[key]).filter(Boolean);
    return !!stageFilm();
  }
  // Which film the door has, learned once per page load, at the Welcome's first opening. A preview page, which the
  // door stamps data-kg-preview="1", reads the door's mark and asks nothing: the snapshot's builder walks that page
  // with no mark, so its walk never asks the door. Any other page asks GET <door root>/_kg/film, which a self-hosted
  // install answers from its film folder (KG_HOME/film, or install.json's welcome_film). Its 404 (no film, or a serve
  // with no door) and any failure leave no film. A film learned late draws the open Welcome again.
  function askFilm() {
    if (filmAsked) return;
    filmAsked = true;
    if (stampedPreview()) {
      takeFilms(document.documentElement.getAttribute("data-kg-film"));
      return;
    }
    if (typeof fetch !== "function") return;
    fetch(filmUrl(), { cache: "no-store", credentials: "same-origin" })
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => { if (takeFilms(j && j.film)) redraw(); })
      .catch(() => { /* no film: the Welcome stays as it is */ });
  }

  // The bar, chapter row and Resume button share one clock. It rounds to the chapters file's millisecond before
  // showing whole seconds as m:ss or h:mm:ss. A turn stops INSIDE_S before the chapter ends, still in the same
  // millisecond, so the kept time (keepAt) and the chapter boundary display the same second.
  function clock(s) {
    s = Math.floor(Math.max(0, Math.round((Number(s) || 0) * 1000)) / 1000);
    const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, ss = String(s % 60).padStart(2, "0");
    return h ? h + ":" + String(m).padStart(2, "0") + ":" + ss : m + ":" + ss;
  }
  // The second the reader left this film at, or 0: for a film not played yet, one played to its end, or one whose
  // names changed since (a new film starts again). This page's own copy first, then the browser's. The browser's may
  // have crossed from a visitor's storage into a person's (personstore.js KEPT_FROM_VISITOR), so it is read as if it
  // could hold anything: a finite number above 0, short of the film's length once the page knows it (askLength), for
  // exactly the door's three names; anything else is 0. A second past the end of the film the player loads starts it
  // from 0 (onMedia). Every Overview starts from 0.
  function resumeAt(f) {
    if (!film || f !== film) return 0;
    let held = filmHeld;
    if (!held) { try { held = JSON.parse(lsGet(FILM_KEY) || "null"); } catch (e) { held = null; } }
    const at = held && typeof held === "object" && held.line === film.line ? held.at : 0;
    return typeof at === "number" && Number.isFinite(at) && at > 0 && (!film.length || at < film.length) ? at : 0;
  }
  // The play button gets the film's length from the end of its last WebVTT cue. The stage asks once per film
  // per page load. If that fails, the player's own read at play can supply the length (readChapters).
  function askLength(f) {
    if (!f || f.length || f.lengthAsked || typeof fetch !== "function") return;
    f.lengthAsked = true;
    fetchChapters(f.vtt)
      .then((text) => learnLength(f, chaptersOf(text)))
      .catch(() => { /* no number until the player reads the file */ });
  }
  function learnLength(f, chapters) {
    const end = Math.max(0, ...chapters.map((c) => c.end));
    if (f.length || !(Number.isFinite(end) && end > 0)) return;
    f.length = end;
    // Blissful Silence shares the first available cut's cue.
    for (const b of playButtonsFor(f)) paintPlayButton(b, f);
  }
  // A film's length as its play button says it: the tutorial's in whole minutes, and an Overview's in
  // whole seconds under PROMO_SECONDS_S, else in minutes too; "" while the page does not know it.
  const PROMO_SECONDS_S = 100;
  function lengthWords(f) {
    if (!f || !f.length) return "";
    if (f !== film && f.length < PROMO_SECONDS_S) return Math.max(1, Math.round(f.length)) + "s";
    return Math.max(1, Math.round(f.length / 60)) + " min";
  }
  // The tutorial's own second, as it is, so the play button says what the bar said (clock),
  // kept in this page and in localStorage (lsSet: inside try/catch), so it outlives a page load, Register's included.
  function keepAt(f, at) {
    if (!film || f !== film) return;
    filmHeld = { line: film.line, at: Math.max(0, Number(at) || 0) };
    lsSet(FILM_KEY, JSON.stringify(filmHeld));
  }
  // the second an open player leaves its film at: 0 once it has ended, and where it was to start until it plays or
  // the reader moves it
  const leftAt = (p) => (p.video.ended ? 0 : p.played || p.moved ? p.video.currentTime : p.startAt);

  // the page's kind of icon (chrome.css): 24-unit strokes in currentColor, a solid one for play and pause
  const svg = (inner, solid) => '<svg class="ks-fp-ico' + (solid ? " ks-fp-solid" : "") +
    '" viewBox="0 0 24 24" aria-hidden="true">' + inner + "</svg>";
  const FILM_ICONS = {
    arrow: svg('<path d="M3 12h18M13 4l8 8-8 8"/>'),
    play: svg('<path d="M8 5.2v13.6L19 12z"/>', true),
    pause: svg('<path d="M7 5h3.6v14H7zM13.4 5H17v14h-3.6z"/>', true),
    sound: svg('<path d="M3 9h4l5-4v14l-5-4H3zM16 9a5 5 0 0 1 0 6M19 6a9 9 0 0 1 0 12"/>'),
    muted: svg('<path d="M3 9h4l5-4v14l-5-4H3zM16 9l6 6m0-6-6 6"/>'),
    pip: svg('<rect x="3" y="5" width="18" height="14" rx="2"/><rect class="ks-fp-solid" x="12" y="11.5" width="6.5" ' +
             'height="5" rx="1"/>'),
    full: svg('<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>'),
    unfull: svg('<path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"/>'),
    close: svg('<path d="M6 6l12 12M18 6 6 18"/>'),
  };

  // Each press plays the same film that supplied this button's length.
  const playButtonsFor = (f) => dlg ? dlg.querySelectorAll('.ks-wc-play[data-film="' + f.kind + '"]') : [];
  function playButton(f, muted = false) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ks-wc-play";
    b.dataset.film = f.kind;
    b.toggleAttribute("data-muted", muted);
    b.addEventListener("click", () => playFilm(b, f, muted));
    askLength(f);
    paintPlayButton(b, f);
    return b;
  }
  function paintPlayButton(b, f) {
    const length = lengthWords(f);
    const disc = '<span class="ks-wc-play-disc" aria-hidden="true">' + FILM_ICONS.play + "</span>";
    if (f !== film) {
      const label = b.hasAttribute("data-muted") ? SILENCE : OVERVIEWS[f.kind];
      b.innerHTML = disc + '<span class="ks-wc-play-words"><b>' + label + '</b> <span class="ks-wc-duration">' + length +
        "</span></span>";
      b.setAttribute("aria-label", "Play the Overview, " + label + (length ? ", " + length : ""));
      return;
    }
    const at = resumeAt(f), when = clock(at);
    const dot = length ? ' <span class="ks-wc-play-dot" aria-hidden="true">·</span> ' + length : "";
    b.innerHTML = disc + "<span>" + (at ? "<b>Resume</b> " + when : "<b>Tutorial</b>" + dot) + "</span>";
    b.setAttribute("aria-label", at ? "Resume the tutorial at " + when
      : "Play the tutorial" + (length ? ", " + length : ""));
  }

  const filmTitle = (f) => f === film ? "Tutorial" : "Overview";
  const filmName = (f) => filmTitle(f).toLowerCase();

  // The poster and player offer the same two files in the same order. The browser keeps the time fragment
  // to itself, so the door sees the plain file name even when the browser seeks to the first frame.
  function filmSources(video, f, fragment = "") {
    for (const [file, type] of [[f.webm, WEBM_TYPE], [f.mp4, "video/mp4"]]) {
      const s = document.createElement("source");
      s.src = filmUrl(file) + fragment;
      s.type = type;
      video.appendChild(s);
    }
  }
  function releaseVideo(video) {
    video.pause();
    video.querySelectorAll("source").forEach((s) => s.remove());
    video.removeAttribute("src");
    video.load();
  }
  function copyFrame(v) {
    if (!v.videoWidth || !v.videoHeight) return null;
    const frame = document.createElement("canvas");
    frame.width = v.videoWidth;
    frame.height = v.videoHeight;
    frame.setAttribute("aria-hidden", "true");
    try {
      frame.getContext("2d").drawImage(v, 0, 0);
      return frame;
    } catch (e) { return null; }
  }
  // A decoder can supply a black frame. Check a small copy so only a few pixels need reading back.
  function hasPicture(frame) {
    const sample = document.createElement("canvas");
    sample.width = 32;
    sample.height = 18;
    try {
      const ctx = sample.getContext("2d");
      ctx.drawImage(frame, 0, 0, sample.width, sample.height);
      const pixels = ctx.getImageData(0, 0, sample.width, sample.height).data;
      let sum = 0;
      for (let i = 0; i < pixels.length; i += 4) sum += pixels[i] + pixels[i + 1] + pixels[i + 2];
      return sum / (sample.width * sample.height * 3) >= 2;
    } catch (e) { return false; }
  }
  // A separate paused video leaves playback, the tutorial's kept second and failed play counts alone.
  // The picture underneath stays visible until this film has a frame of its own.
  function paintPoster(fig, f) {
    const v = document.createElement("video");
    v.className = "ks-wc-poster";
    v.dataset.film = f.kind;
    v.setAttribute("aria-hidden", "true");
    v.muted = true;
    v.playsInline = true;
    v.preload = "metadata";
    v.hidden = true;
    // A paused video can stay blank even after presentation. Keep its first picture independently of the decoder.
    const show = () => {
      const frame = copyFrame(v);
      if (!frame || !hasPicture(frame)) { v.hidden = false; return; }
      frame.className = v.className;
      frame.dataset.film = v.dataset.film;
      v.replaceWith(frame);
      releaseVideo(v);
    };
    if (typeof v.requestVideoFrameCallback === "function") v.requestVideoFrameCallback(show);
    else v.addEventListener("seeked", show, { once: true });
    v.addEventListener("error", () => { v.hidden = true; });
    filmSources(v, f, "#t=0.001");
    fig.querySelector("img").after(v);
  }

  // The active arrow comes after Play on both stages, so redraw restores focus to it when it changes sides.
  function stage(fig) {
    const f = stageFilm(), tutorial = f === film;
    fig.classList.add("ks-wc-film");
    fig.id = "ksWcFilmPanel";
    fig.setAttribute("aria-label", filmTitle(f));
    paintPoster(fig, f);
    if (tutorial) fig.appendChild(playButton(f));
    else {
      const title = document.createElement("figcaption");
      title.textContent = "Overview";
      fig.prepend(title);
      const row = document.createElement("div");
      row.className = "ks-wc-overviews";
      for (const version of overviews.filter(shown)) row.appendChild(playButton(version));
      row.appendChild(playButton(f, true));
      fig.appendChild(row);
    }
    const other = tutorial ? overviews.find(shown) : film;
    if (shown(other)) {
      askLength(other);
      const arrow = document.createElement("button");
      arrow.type = "button";
      arrow.className = "ks-wc-arrow";
      arrow.dataset.film = tutorial ? "overview" : "tutorial";
      arrow.setAttribute("aria-controls", fig.id);
      arrow.setAttribute("aria-label", "Show the " + filmName(other));
      arrow.innerHTML = FILM_ICONS.arrow + filmTitle(other);
      arrow.addEventListener("click", () => {
        tutorialTab = !tutorial;
        redraw();
        say(filmTitle(other));
      });
      fig.appendChild(arrow);
    }
    if (tutorial) {
      const next = document.createElement("button");
      next.type = "button";
      next.className = "ks-wc-arrow ks-wc-next";
      next.disabled = true;
      next.setAttribute("aria-disabled", "true");
      next.innerHTML = FILM_ICONS.arrow + "<span>Next<br><small>(coming soon)</small></span>";
      fig.appendChild(next);
    }
    paintNote(fig, f);
    return fig;
  }
  // the poster's busy line for film f, after a press that found it busy (filmFailed), or none
  function paintNote(fig, f) {
    let note = fig.querySelector(".ks-wc-film-note");
    const busy = f === film ? film : overviews.find((v) => v.note);
    if (!(busy && busy.note)) { if (note) note.remove(); return; }
    if (!note) {
      note = document.createElement("p");
      note.className = "ks-wc-film-note";
      note.setAttribute("role", "status");
      fig.appendChild(note);
    }
    note.textContent = busy === film ? busy.note : OVERVIEWS[busy.kind] + " · " + busy.note;
  }

  // The player: the film at 16:9, its bar under it and the chapter row under that, never over the film, whose
  // captions are part of its frames. The "your turn" card is the one thing over the film, while it is paused.
  const PLAYER_HTML =
    '<div class="ks-fp-box"><div class="ks-fp-screen">' +
    '<video class="ks-fp-video" playsinline tabindex="0"></video>' +
    '<div class="ks-fp-turn" role="group" aria-label="Your turn" hidden>' +
    '<p class="ks-fp-turn-head"><span class="ks-fp-tag">Your turn</span><span class="ks-fp-turn-of"></span></p>' +
    '<div class="ks-fp-turn-acts"><button type="button" class="ks-fp-go">Continue<span class="ks-fp-next"></span>' +
    '</button><button type="button" class="ks-fp-try">Try it now</button>' +
    '<span class="ks-fp-keys"><kbd>Space</kbd> continues</span></div></div></div>' +
    '<div class="ks-fp-bar"><button type="button" class="ks-fp-toggle" aria-label="Play"></button>' +
    '<span class="ks-fp-time"><b class="ks-fp-now">0:00</b><span class="ks-fp-of"> / ' +
    '<span class="ks-fp-length">–:––</span></span></span>' +
    '<span class="ks-fp-track"><input type="range" class="ks-fp-scrub" min="0" max="0" step="any" value="0" ' +
    'aria-label="Where in the film"><span class="ks-fp-ticks" aria-hidden="true"></span></span>' +
    '<div class="ks-fp-cuts" role="group" aria-label="Overview audio" hidden></div>' +
    '<button type="button" class="ks-fp-btn ks-fp-speaker" aria-label="Mute"></button>' +
    '<input type="range" class="ks-fp-volume" min="0" max="1" step="0.01" aria-label="Volume">' +
    '<button type="button" class="ks-fp-btn ks-fp-pip" aria-label="Picture in picture" hidden>' + FILM_ICONS.pip +
    '</button><button type="button" class="ks-fp-btn ks-fp-full" aria-label="Full screen" hidden>' +
    FILM_ICONS.full + '</button><span class="ks-fp-sep" aria-hidden="true"></span>' +
    '<button type="button" class="ks-fp-btn ks-fp-x" aria-label="Close, back to the Welcome">' +
    '<kbd aria-hidden="true">Esc</kbd>' + FILM_ICONS.close + "</button></div>" +
    '<div class="ks-fp-chapters" role="group" aria-label="Chapters" hidden></div></div>';

  // Play opens a modal player above the Welcome. Call play() inside the press so the browser counts it as the
  // reader's. The WebM comes first, its codec named, then the MP4. The WebVTT file is
  // read alongside for the tutorial's chapter row and "your turn" pauses. The film playing on
  // in Picture-in-Picture (park) comes back into the player instead; the other film playing on there is closed first,
  // as its window's own close closes it, and then this one plays.
  function playFilm(btn, f, muted = false) {
    if (player && player.parked) {
      if (player.film === f) {
        if (f !== film) player.video.muted = muted;
        unpark(player, btn);
        return;
      }
      closePlayer();
    }
    if (player || !shown(f)) return;
    if (f === film) f.note = "";
    else for (const v of overviews) v.note = "";
    const fig = dlg && dlg.querySelector(".ks-wc-film");
    if (fig) paintNote(fig, stageFilm());
    const box = document.createElement("dialog");
    box.className = "ks-fp";
    box.setAttribute("aria-label", filmTitle(f) + " film");
    box.innerHTML = PLAYER_HTML;
    const video = box.querySelector("video");
    video.setAttribute("aria-label", "The " + filmName(f) + " film");
    video.muted = muted;
    const volume = Number(lsGet(VOLUME_KEY) || "1");
    if (volume >= 0 && volume <= 1) video.volume = volume;
    const startAt = resumeAt(f);
    const p = player = { box, video, film: f, back: btn, startAt, from: startAt, chapters: [], turns: [], turn: null,
                         nextTurn: Infinity, raf: 0, played: false, moved: false, parked: false, keptAt: -1,
                         dragging: false, ticksFor: -1, settle: 0, switching: null, frame: null,
                         stop: typeof AbortController === "function" ? new AbortController() : null };
    playerSources(p);
    wirePlayer(p);
    document.body.appendChild(box);
    if (dlg && dlg.open) dlg.classList.add("ks-wc-under");
    box.showModal();
    // where the reader left it: before the film has loaded this sets where it starts, once its length is known
    if (p.startAt) video.currentTime = p.startAt;
    const started = video.play();
    if (started && started.catch) started.catch(() => paintPlayer(p));    // refused: paused, every control there
    readChapters(p);
    video.focus({ preventScroll: true });
    paintPlayer(p);
  }

  // Each cut gets the same fallback. Ignore errors queued by a source that has since been replaced.
  function playerSources(p) {
    const v = p.video;
    v.replaceChildren();
    filmSources(v, p.film);
    const last = v.lastElementChild;
    last.addEventListener("error", () => { if (last.parentNode === v) filmFailed(p); });
  }

  function wireAudio(p) {
    const { box, video } = p, cuts = box.querySelector(".ks-fp-cuts");
    const speaker = box.querySelector(".ks-fp-speaker"), volume = box.querySelector(".ks-fp-volume");
    if (p.film !== film) {
      box.querySelector(".ks-fp-box").classList.add("ks-fp-overview");
      cuts.hidden = false;
      // The last button always mutes the current cut, even while another cut is loading.
      for (const cut of [...overviews.filter(shown), null]) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = cut ? OVERVIEWS[cut.kind] : SILENCE;
        b.dataset.cut = cut ? cut.kind : "";
        b.addEventListener("click", () => {
          if (cut && cut !== p.film) switchCut(p, cut);
          video.muted = !cut;
          paintAudio();
        });
        cuts.appendChild(b);
      }
    }
    let selected;
    function paintAudio() {
      const active = video.muted ? "" : p.film.kind;
      volume.value = String(video.volume);
      if (selected === active) return;
      selected = active;
      for (const b of cuts.children) b.setAttribute("aria-pressed", String(b.dataset.cut === active));
      speaker.innerHTML = video.muted ? FILM_ICONS.muted : FILM_ICONS.sound;
      speaker.setAttribute("aria-label", video.muted ? "Unmute" : "Mute");
    }
    speaker.addEventListener("click", () => {
      video.muted = !video.muted;
      paintAudio();
    });
    volume.addEventListener("input", () => {
      video.volume = volume.valueAsNumber;
      video.muted = false;
      lsSet(VOLUME_KEY, String(video.volume));
      paintAudio();
    });
    video.addEventListener("volumechange", paintAudio);
    paintAudio();
  }

  // load() clears the picture, clock and play state. Hold all three across even a quick series of changes.
  function switchCut(p, cut) {
    const v = p.video;
    if (!p.switching) p.switching = { at: v.currentTime, playing: !v.paused && !v.ended, length: v.duration };
    if (p.frame) cancelFrameWait(p);     // keep the original picture and its deadline across a second switch
    else if (v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      const canvas = copyFrame(v);
      if (canvas) {
        v.after(canvas);
        p.frame = { canvas, wait: null, timer: setTimeout(() => dropFrame(p), CUT_HOLD_MS) };
      }
    }
    p.film = cut;
    playerSources(p);
    v.load();
  }

  function cancelFrameWait(p) {
    const wait = p.frame.wait;
    if (wait && wait.request != null && p.video.cancelVideoFrameCallback) p.video.cancelVideoFrameCallback(wait.request);
    p.frame.wait = null;
  }
  function dropFrame(p) {
    if (!p.frame) return;
    cancelFrameWait(p);
    clearTimeout(p.frame.timer);
    p.frame.canvas.remove();
    p.frame = null;
  }
  // The new source can present its opening frame before the seek lands, even with data ready at the target.
  function waitForCut(p, at) {
    const v = p.video, wait = { at, seeked: false, request: null };
    p.frame.wait = wait;
    if (typeof v.requestVideoFrameCallback !== "function") return;   // onMedia watches seeked then timeupdate
    const presented = (now, metadata) => {
      if (!p.frame || p.frame.wait !== wait) return;
      if (metadata.mediaTime >= at - 0.25) dropFrame(p);
      else wait.request = v.requestVideoFrameCallback(presented);
    };
    wait.request = v.requestVideoFrameCallback(presented);
  }

  function wirePlayer(p) {
    const { box, video } = p, q = (sel) => box.querySelector(sel);
    wireAudio(p);
    video.addEventListener("error", () => filmFailed(p));
    for (const type of ["loadedmetadata", "canplay", "durationchange", "play", "playing", "pause", "seeking", "seeked",
                        "timeupdate", "ended"]) video.addEventListener(type, () => onMedia(p, type));
    q(".ks-fp-toggle").addEventListener("click", () => toggle(p));
    q(".ks-fp-go").addEventListener("click", () => goOn(p));
    q(".ks-fp-try").addEventListener("click", () => { closePlayer(); close(); });
    q(".ks-fp-x").addEventListener("click", () => closePlayer());
    const pip = q(".ks-fp-pip"), full = q(".ks-fp-full"), scrub = q(".ks-fp-scrub");
    pip.hidden = !(document.pictureInPictureEnabled && video.requestPictureInPicture);
    pip.addEventListener("click", () => pictureInPicture(p));
    // full screen: the player's box, or the film alone on iPhone Safari, which has no Element.requestFullscreen
    full.hidden = !(q(".ks-fp-box").requestFullscreen ? document.fullscreenEnabled : video.webkitEnterFullscreen);
    full.addEventListener("click", () => fullScreen(p));
    scrub.addEventListener("input", () => seekTo(p, Number(scrub.value)));
    scrub.addEventListener("pointerdown", () => { p.dragging = true; });
    for (const type of ["pointerup", "pointercancel", "change"])
      scrub.addEventListener(type, () => { p.dragging = false; });
    // Escape, a press on the backdrop (a touch screen's way out), and any other close bring the Welcome back with the
    // film paused where it was (a box's close event comes a task after closePlayer closed it, or after park closed
    // it, so it closes nothing it should not)
    box.addEventListener("cancel", () => { if (player === p) closePlayer(); });
    onBackdropPress(box, () => { if (player === p) closePlayer(); });
    box.addEventListener("close", () => { if (player === p && !p.parked) closePlayer(); });
    box.addEventListener("keydown", (e) => onPlayerKey(p, e));
    p.onFull = () => paintPlayer(p);
    p.onHide = () => keepAt(p.film, leftAt(p));
    p.onWelcomeClose = () => { if (!p.parked) closePlayer(); };
    document.addEventListener("fullscreenchange", p.onFull);
    // Picture-in-Picture: the film goes on in the browser's window with the page free (park), and leaving that window
    // while the player is away either brings the player back or closes it (leftWindow)
    video.addEventListener("enterpictureinpicture", () => park(p));
    video.addEventListener("leavepictureinpicture", () => { if (p.parked) leftWindow(p); else paintPlayer(p); });
    addEventListener("pagehide", p.onHide);
    if (dlg) dlg.addEventListener("close", p.onWelcomeClose);
  }

  // The film's events. A play from anywhere (the bar, Space, Continue, the Picture-in-Picture window, a media key, the
  // element's own menu) puts a "your turn" card away, so every play is a Continue. The next turn is aimed after a play
  // or a seek and watched once the film plays; the second is kept every KEEP_S and at each pause once it has played (0
  // once it has ended, so its button says its length again); and the bar is painted. Nothing is kept or stopped before
  // it plays, so a film resumed near a turn, whose start is a seek the browser makes as it loads, neither stops at
  // that turn nor has its kept second written over by a 0.
  function onMedia(p, type) {
    if (player !== p) return;
    const v = p.video;
    if (p.switching) {
      if (type !== "loadedmetadata" || !v.readyState) return;
      const { at, playing } = p.switching;
      p.switching = null;
      const target = Math.min(at, v.duration);
      v.currentTime = target;
      if (p.frame) waitForCut(p, target);
      if (playing) goOn(p);
    }
    const wait = p.frame && p.frame.wait;
    if (wait && wait.request == null) {
      if (type === "seeked") wait.seeked = true;
      if (type === "timeupdate" && wait.seeked && !v.seeking && v.currentTime >= wait.at) dropFrame(p);
    }
    // where it was to start, once its length is known, unless the reader moved it before that (a chapter's button, an
    // arrow key): their choice wins over the kept second
    if (type === "loadedmetadata" && p.startAt && !p.moved) {
      if (!(p.startAt < v.duration)) p.startAt = 0;            // a kept second past this film's end: from its start
      if (Math.abs(v.currentTime - p.startAt) > 1) v.currentTime = p.startAt;
    }
    if (type === "play") hideTurn(p);
    if (type === "play" || type === "seeking" || type === "seeked") aim(p, v.currentTime);
    if (type === "playing") {
      p.played = true;
      watch(p);
    }
    if (type === "ended" || (type === "pause" && v.ended)) keepAt(p.film, 0);
    else if (p.played && !v.ended && (type === "pause" || Math.abs(v.currentTime - p.keptAt) >= KEEP_S)) {
      p.keptAt = v.currentTime;
      keepAt(p.film, v.currentTime);
    }
    // a hidden tab draws no frames (watch), so the film's own clock stops it at a turn there
    if (type === "timeupdate" && p.played && !v.paused && !v.seeking && v.currentTime >= p.nextTurn - FRAME_S) {
      yourTurn(p);
    }
    paintPlayer(p);
  }

  // The chapters file's text, or "" where it cannot be read. A 503 is the door's busy state, which passes (its turns,
  // studio/cloud door_film.py), so that answer is asked again CHAPTERS_WAIT_MS later, CHAPTERS_TRIES times in all; the
  // signal (the player's close) stops the asking.
  function fetchChapters(name, signal) {
    const ask = (left) => fetch(filmUrl(name), { credentials: "same-origin", signal }).then((r) => {
      if (r.ok) return r.text();
      if (r.status !== 503 || left <= 1) return "";
      return new Promise((resolve) => setTimeout(resolve, CHAPTERS_WAIT_MS)).then(() => ask(left - 1));
    });
    return ask(CHAPTERS_TRIES);
  }
  // The chapters file, read by the page for the film's length (askLength) and by the player after play: its cues in
  // order, each {name, start, end} in seconds, less the cold open, which is no chapter. A cue's two times must each be
  // a whole WebVTT time (VTT_TIME), its end after its start, or the cue is skipped. A file that cannot be read leaves
  // the film with no chapter row and no pauses, and its length unsaid.
  function chaptersOf(text) {
    // a time in seconds from its whole milliseconds, or NaN for one that is not a whole WebVTT time
    const at = (t) => {
      const m = VTT_TIME.exec(t);
      return m ? (((Number(m[1] || 0) * 60 + Number(m[2])) * 60 + Number(m[3])) * 1000 + Number(m[4])) / 1000 : NaN;
    };
    const words = (s) => s.replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&")
      .replace(/\s+/g, " ").trim();
    const out = [];
    for (const cue of String(text || "").replace(/\r\n?/g, "\n").split(/\n\s*\n/)) {
      const lines = cue.split("\n"), k = lines.findIndex((l) => l.includes("-->"));
      const m = k < 0 ? null : /^\s*(\S+)\s+-->\s+(\S+)(?:\s.*)?$/.exec(lines[k]);   // the two times, then settings
      if (!m) continue;
      const c = { name: words(lines.slice(k + 1).join(" ")), start: at(m[1]), end: at(m[2]) };
      if (c.name && Number.isFinite(c.end) && c.end > c.start && !/^cold open$/i.test(c.name)) out.push(c);
    }
    return out.sort((a, b) => a.start - b.start);
  }
  function readChapters(p) {
    const f = p.film;
    fetchChapters(f.vtt, p.stop ? p.stop.signal : undefined)
      .then((text) => {
        const chapters = chaptersOf(text);
        learnLength(f, chapters);                                 // a cut may have changed during the fetch
        if (player !== p || f !== film) return;                   // every Overview plays straight through
        p.chapters = chapters;
        p.turns = p.chapters.slice(0, -1).map((c) => c.end);      // each chapter's end but the last's
        drawChapters(p);
        aim(p);
      })
      .catch(() => { /* the film plays on without its chapters */ });
  }
  // the chapter row: one button a chapter, which plays the film from that chapter's start
  function drawChapters(p) {
    const row = p.box.querySelector(".ks-fp-chapters");
    row.replaceChildren(...p.chapters.map((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ks-fp-ch";
      b.innerHTML = '<span class="ks-fp-ch-name"></span><span class="ks-fp-ch-t"></span>';
      b.firstChild.textContent = c.name;
      b.lastChild.textContent = clock(c.start);
      b.title = c.name;                             // a name the row cuts short, whole
      b.addEventListener("click", () => { seekTo(p, c.start); goOn(p); });
      return b;
    }));
    row.hidden = !p.chapters.length;
    p.ticksFor = -1;
    paintPlayer(p);
  }

  // The next "your turn": the first chapter end that the film has not reached and that lies more than TURN_SLACK_S
  // past where it last played or was moved from (p.from, which a play, a seek and Continue set), so the turn the film
  // just stopped at (a frame before its end), one a resume starts just before, and one a seek or a chapter's button
  // went past never stop it again, while a chapters file that comes late (readChapters) keeps every turn ahead.
  function aim(p, from) {
    if (from !== undefined) p.from = from;
    const t = p.video.currentTime;
    const next = p.turns.find((end) => end > p.from + TURN_SLACK_S && end > t);
    p.nextTurn = next === undefined ? Infinity : next;
  }
  // Every frame while the film plays, so it stops a frame before a chapter's end.
  function watch(p) {
    cancelAnimationFrame(p.raf);
    const look = () => {
      if (player !== p || p.video.paused) return;
      if (!p.video.seeking && p.video.currentTime >= p.nextTurn - FRAME_S) { yourTurn(p); return; }
      p.raf = requestAnimationFrame(look);
    };
    p.raf = requestAnimationFrame(look);
  }
  // A "your turn": the film pauses itself at the end of a chapter but the last, under a small card that names the
  // chapter and offers Continue (also Space) and Try it now, which closes the Welcome and keeps the film's second.
  // The picture is the chapter's last, its hold, never the next chapter's first: the time goes just inside the cue.
  function yourTurn(p) {
    const end = p.nextTurn, k = p.chapters.findIndex((c) => c.end === end);
    p.nextTurn = Infinity;                          // until it plays on (aim)
    p.turn = p.chapters[k] || null;
    p.video.pause();
    leaveSystemPlayer(p.video);                     // iPhone Safari's own player would hide the card (fullScreen)
    if (Number.isFinite(end)) p.video.currentTime = Math.max(0, end - INSIDE_S);
    const card = p.box.querySelector(".ks-fp-turn"), next = p.chapters[k + 1], go = card.querySelector(".ks-fp-go");
    card.querySelector(".ks-fp-turn-of").textContent = p.turn ? "end of " + p.turn.name : "";
    card.querySelector(".ks-fp-next").textContent = next ? next.name : "";
    go.setAttribute("aria-label", next ? "Continue to " + next.name : "Continue");
    card.hidden = false;
    go.focus({ preventScroll: true });
    paintPlayer(p);
  }
  function hideTurn(p) {
    const card = p.box.querySelector(".ks-fp-turn");
    p.turn = null;
    if (card.hidden) return;
    const had = card.contains(document.activeElement);
    card.hidden = true;
    if (had) p.video.focus({ preventScroll: true });   // the focus stays on the film, never falls to the page
  }
  function goOn(p) {
    aim(p, p.video.currentTime);
    const started = p.video.play();                 // its play event puts the card away (onMedia)
    if (started && started.catch) started.catch(() => paintPlayer(p));
  }
  function toggle(p) {
    if (p.switching) {
      p.switching.playing = !p.switching.playing;
      paintPlayer(p);
    } else if (p.turn || p.video.paused || p.video.ended) goOn(p);
    else p.video.pause();
  }
  function seekTo(p, t) {
    if (p.switching) {
      p.switching.at = Math.max(0, Math.min(t, p.switching.length || Infinity));
      paintPlayer(p);
      return;
    }
    const v = p.video, length = Number.isFinite(v.duration) ? v.duration : Infinity;
    v.currentTime = Math.max(0, Math.min(Number(t) || 0, length));
    p.moved = true;
    hideTurn(p);
    aim(p, v.currentTime);
    paintPlayer(p);
  }
  // full screen goes with the player that holds it
  function leaveFullScreen(p) {
    if (document.fullscreenElement && p.box.contains(document.fullscreenElement)) document.exitFullscreen().catch(() => {});
    leaveSystemPlayer(p.video);
  }
  // iPhone Safari, which cannot put the player in full screen, puts the film alone in its own player. That player
  // takes the film only once its first data is there (webkitEnterFullscreen throws before), so the button is off
  // until then (paintPlayer). It hides the page, and with it a turn's card, so a turn leaves it first (yourTurn).
  function fullScreen(p) {
    const box = p.box.querySelector(".ks-fp-box");
    if (document.fullscreenElement === box) document.exitFullscreen().catch(() => {});
    else if (box.requestFullscreen) box.requestFullscreen().catch(() => {});
    else if (p.video.readyState >= HTMLMediaElement.HAVE_METADATA) {
      try { p.video.webkitEnterFullscreen(); } catch (e) { /* the system's player refused: the film stays here */ }
    }
  }
  function leaveSystemPlayer(v) {
    if (!v.webkitDisplayingFullscreen || !v.webkitExitFullscreen) return;
    try { v.webkitExitFullscreen(); } catch (e) { /* it has left already */ }
  }
  // the browser's own Picture-in-Picture, where it has one (no button where it has none, as Firefox, which offers its
  // own on the film)
  function pictureInPicture(p) {
    if (document.pictureInPictureElement === p.video) document.exitPictureInPicture().catch(() => {});
    else p.video.requestPictureInPicture().catch(() => {});
  }
  // Picture-in-Picture is how a reader follows along: the film plays on in the browser's own window, and the player
  // and the Welcome close, so the page is free to use. The <video> stays in the page, unseen in the closed player, and
  // its turns still stop it there (a play in that window is a Continue: onMedia). The Welcome's play button brings
  // the film back into the player (unpark), and so does leaving that window (leftWindow).
  function park(p) {
    if (player !== p || p.parked) return;
    p.parked = true;
    leaveFullScreen(p);
    if (p.box.open) p.box.close();
    if (dlg) dlg.classList.remove("ks-wc-under");
    close();
  }
  function unpark(p, btn) {
    p.parked = false;
    p.back = btn;
    if (document.pictureInPictureElement === p.video) document.exitPictureInPicture().catch(() => {});
    if (dlg && dlg.open) dlg.classList.add("ks-wc-under");
    p.box.showModal();
    (p.turn ? p.box.querySelector(".ks-fp-go") : p.video).focus({ preventScroll: true });   // a turn met meanwhile
    paintPlayer(p);
  }
  // The film left the browser's window while the player was away, in one of two ways, told apart by whether the film
  // still plays once the leave has settled (SETTLE_MS), whatever order the browser sends the pause and the leave in.
  // The window's "Back to tab" (Safari's restore, or a browser that ends Picture-in-Picture by itself) leaves it
  // playing: the player opens again in the page, at the film's second. The window's own close pauses it: the player
  // closes as Close does, its second kept, and the focus stays where the reader has it (closePlayer). A film already
  // paused in that window, at a turn say, counts as closed.
  function leftWindow(p) {
    clearTimeout(p.settle);
    p.settle = setTimeout(() => {
      if (player !== p || !p.parked) return;          // closed, or brought back by a press, meanwhile
      if (p.video.paused || p.video.ended) closePlayer();
      else unpark(p, p.back);
    }, SETTLE_MS);
  }

  // Keys inside the player, the only place they reach while it is open (a modal dialog). Space plays or pauses the
  // film, and continues at a "your turn"; the arrow keys step it SEEK_S back or on. A control that takes a key itself
  // keeps it: a button presses on Space, the scrub bar moves on the arrows. Escape is the dialog's cancel. A held Space
  // is one press: the page's focus rule (focusrule.js) drops its repeats before they reach any element. The keys the
  // player takes, Escape with them, go no further than the player: the page's own Escape listeners at the document
  // (panes_sass.js, sbfocus.js) clear what they hold on any Escape that no one prevented, and the dialog's cancel is
  // the key's default action, so it is not prevented.
  function onPlayerKey(p, e) {
    if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
    const on = e.target instanceof Element ? e.target : null;
    if (e.key === "Escape") {
      e.stopPropagation();
    } else if (e.key === " " && !(on && on.closest("button, a"))) {
      e.preventDefault();
      e.stopPropagation();
      toggle(p);
    } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !(on && on.closest("input"))) {
      e.preventDefault();
      e.stopPropagation();
      const at = p.switching ? p.switching.at : p.video.currentTime;
      seekTo(p, at + (e.key === "ArrowLeft" ? -SEEK_S : SEEK_S));
    }
  }

  // The bar, as the film stands: play or pause, the time, the scrub bar with a tick at each chapter's start, the
  // chapter playing lit in the row, and the full-screen and Picture-in-Picture buttons' state.
  function paintPlayer(p) {
    if (player !== p) return;
    const v = p.video, q = (sel) => p.box.querySelector(sel);
    const t = p.switching ? p.switching.at : v.currentTime || 0;
    const duration = p.switching ? p.switching.length : v.duration;
    const length = Number.isFinite(duration) && duration > 0 ? duration : 0;
    const playing = p.switching ? p.switching.playing : !v.paused && !v.ended;
    const face = playing ? "pause" : "play", toggleBtn = q(".ks-fp-toggle");
    if (toggleBtn.dataset.face !== face) {
      toggleBtn.dataset.face = face;
      toggleBtn.innerHTML = FILM_ICONS[face];
      toggleBtn.setAttribute("aria-label", face === "pause" ? "Pause" : "Play");
    }
    q(".ks-fp-now").textContent = clock(t);
    q(".ks-fp-length").textContent = length ? clock(length) : "–:––";
    const scrub = q(".ks-fp-scrub");
    if (!p.dragging) {
      scrub.max = String(length);
      scrub.value = String(Math.min(t, length));
    }
    scrub.setAttribute("aria-valuetext", clock(t) + (length ? " of " + clock(length) : ""));
    if (length && p.ticksFor !== length) {
      p.ticksFor = length;
      q(".ks-fp-ticks").replaceChildren(...p.chapters.filter((c) => c.start > 0 && c.start < length).map((c) => {
        const tick = document.createElement("i");
        tick.className = "ks-fp-tick";
        tick.style.left = (100 * c.start / length) + "%";
        return tick;
      }));
    }
    const now = p.chapters.findIndex((c, k) => t >= c.start && (t < c.end || k === p.chapters.length - 1));
    p.box.querySelectorAll(".ks-fp-ch").forEach((b, k) => {
      b.classList.toggle("ks-fp-on", k === now);
      if (k === now) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
    });
    const full = q(".ks-fp-full"), isFull = document.fullscreenElement === q(".ks-fp-box");
    if (full.dataset.face !== String(isFull)) {
      full.dataset.face = String(isFull);
      full.innerHTML = isFull ? FILM_ICONS.unfull : FILM_ICONS.full;
      full.setAttribute("aria-label", isFull ? "Leave full screen" : "Full screen");
    }
    if (!q(".ks-fp-box").requestFullscreen) full.disabled = v.readyState < HTMLMediaElement.HAVE_METADATA;
    q(".ks-fp-pip").setAttribute("aria-label", document.pictureInPictureElement === v ? "Leave picture in picture"
      : "Picture in picture");
  }

  // The player closed, by Escape, Close, Try it now, the Welcome's own close, a film that failed, or the close of the
  // Picture-in-Picture window while it was away (leftWindow): the film's second kept, its chapters' fetch stopped, its
  // sources removed and load() called before the element goes, so that its fetch ends and the door's turn comes back;
  // then the Welcome shown again, its button saying Resume, with the focus where it was before play.
  // A player that was away leaves the reader's focus alone.
  function closePlayer() {
    const p = player;
    if (!p) return;
    player = null;
    const v = p.video;
    keepAt(p.film, leftAt(p));
    if (p.stop) p.stop.abort();
    cancelAnimationFrame(p.raf);
    dropFrame(p);
    document.removeEventListener("fullscreenchange", p.onFull);
    removeEventListener("pagehide", p.onHide);
    if (dlg) dlg.removeEventListener("close", p.onWelcomeClose);
    leaveFullScreen(p);
    if (document.pictureInPictureElement === v) document.exitPictureInPicture().catch(() => {});
    releaseVideo(v);
    if (p.box.open) p.box.close();
    p.box.remove();
    const back = p.back && p.back.isConnected ? p.back : null;
    const button = playButtonsFor(p.film)[0];
    if (dlg) dlg.classList.remove("ks-wc-under");
    if (button) paintPlayButton(button, p.film);
    if (p.parked) return;
    if (dlg && dlg.open) (back || button || dlg.querySelector(".ks-wc-ok")).focus({ preventScroll: true });
  }
  // The film would not load or play. The page cannot tell why, and the likeliest cause is a busy door (a 503 for each
  // file, which passes in a moment), so the picture comes back with its play button and a line saying so, and the
  // next press tries again. A film that fails FILM_TRIES times in one page load loses its button, as with no film, and
  // the stage then offers the remaining films.
  function filmFailed(p) {
    if (player !== p) return;
    const f = p.film;
    f.fails++;
    if (f.fails >= FILM_TRIES) f.broke = true;
    else f.note = FILM_BUSY;
    closePlayer();
    redraw();
  }
  // for tests and support: the tutorial this page knows (film, its length in seconds, 0 until known, its fails and
  // whether it broke), the first Overview's line and length, the film the stage shows, and the player's state
  const filmNow = () => {
    const promo = overviews[0];
    return {
      film: film ? film.line : null, length: film ? film.length : 0, asked: filmAsked, fails: film ? film.fails : 0,
      broke: !!(film && film.broke), promo: promo ? promo.line : null, promoLength: promo ? promo.length : 0,
      promoFails: promo ? promo.fails : 0, stage: stageFilm() ? stageFilm().kind : null,
      playing: player ? player.film.kind : null,
      open: !!player, parked: !!(player && player.parked), turn: player && player.turn ? player.turn.name : null,
      chapters: player ? player.chapters.map((c) => c.name) : [],
    };
  };

  // ------------------------------------------------------------------ Show me where
  // The dialog stays open while it points (docs/WELCOME.md "Show me where"): a reader presses the first one before
  // reading the rest, and a closed dialog would send them back through Help. A ring drawn inside the dialog, so in the
  // top layer above the inert page and clipped by no pane, follows the place's box. The backdrop clears, and the
  // dialog steps aside where it covers the place and the window has room, else it fades to a trace of itself; both
  // are judged again whenever the place or the window moves. It all ends after flash.ms, at the next key or press
  // (onFlashKey, onFlashPress), or at another Show me where; the reader's scroll and focus stay where they were. A
  // pane or drawer opened to show the place stays open: the reader asked to see it.
  // How long a flash lasts. Test seam: a browser test lengthens it through window.KWelcome.flash, so a chain of steps
  // inside one flash does not race its end on a loaded machine.
  const flash = { ms: 3600 };
  const GAP = 12;        // px between the target and a dialog that stepped aside
  const EDGE = 8;        // px a dialog that stepped aside keeps from the window's edge
  const HOLD_MS = 2000;  // the longest a key that ended a flash is held for (holdKey), if its keyup never comes
  const PRESS_MS = 1000; // the longest a swallowed press is held for (swallowPress), whatever arrives
  // pointing: the flash on screen; pending: the number of a Show me where still bringing its place out; pointSeq
  // numbers each press, opening and close, so a press that a later one overtook draws nothing; lastEnd: why and when
  // the last flash ended (for tests and support)
  let pointing = null, pointSeq = 0, pending = 0, lastEnd = null;
  const frame = () => new Promise((res) => requestAnimationFrame(() => res()));
  // the keys that do nothing during a flash when pressed alone
  const MODIFIERS = new Set(["Shift", "Control", "Alt", "AltGraph", "Meta", "CapsLock"]);
  const inBox = (b, e) => e.clientX >= b.left && e.clientX < b.right && e.clientY >= b.top && e.clientY < b.bottom;

  // on screen: laid out, not hidden by CSS, and inside the window
  function inView(el) {
    if (!el || !el.isConnected || !el.getClientRects().length) return false;
    if (el.checkVisibility && !el.checkVisibility({ checkVisibilityCSS: true, visibilityProperty: true })) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 && r.left < innerWidth && r.top < innerHeight;
  }

  // The pane on screen: a hidden pane shown, another pane's maximise ended, or the phone's one pane switched to it,
  // as app_nav.js revealPane does for a pane named in the URL.
  function showPane(id) {
    if (!window.Panes || !Panes.layout) return;
    const L = Panes.layout(), p = L.panes.find((x) => x.id === id);
    if (!p) return;
    if (phone()) { if (L.focused !== id) Panes.focusPane(id); return; }
    if (L.focused && L.focused !== id) Panes.focusPane(null);
    if (!p.visible) Panes.setPaneVisible(id, true);
  }

  // The place made visible, or what leads to it: its pane first, then the ⋯ drawer a narrow header folded it into.
  async function bringOut(place) {
    if (place.pane) { showPane(place.pane); await frame(); await frame(); }
    const el = place.find();
    if (el && !inView(el) && unfold(el)) await frame();
    if (inView(el)) return el;
    return nearOf(place);
  }
  // pins the ⋯ drawer a narrow header folded `el` into; false where no drawer holds it
  function unfold(el) {
    try { return !!(window.KToolbar && KToolbar.reveal && KToolbar.reveal(el)); }
    catch (e) { return false; }   // a header without a drawer: the place's way in stands for it
  }
  const nearOf = (place) => (place.near ? place.near() : []).find(inView) || null;
  const REFOLD_FRAMES = 30;      // about half a second of a place that keeps leaving the screen before its way in stands in

  // Where the dialog goes so it no longer covers `t` (the target's box): the shortest move left, right, up or down that
  // keeps it inside the window; else above or below the place, made shorter (`h`, px) where that leaves it at least
  // MIN_H tall, its text scrolling as it always may; {dx: 0, dy: 0} when it covers nothing; null when neither fits.
  // It measures the dialog at its full height, so call it with no `h` applied (makeRoom).
  const MIN_H = 280;
  function aside(t) {
    const r = dlg.getBoundingClientRect(), cs = getComputedStyle(dlg);
    // measured where it rests: a dialog still sliding back from the last flash is part way there
    const ox = parseFloat(cs.left) || 0, oy = parseFloat(cs.top) || 0;
    const d = { left: r.left - ox, right: r.right - ox, top: r.top - oy, bottom: r.bottom - oy };
    const a = { left: t.left - GAP, right: t.right + GAP, top: t.top - GAP, bottom: t.bottom + GAP };
    if (d.right <= a.left || d.left >= a.right || d.bottom <= a.top || d.top >= a.bottom) return { dx: 0, dy: 0 };
    const moves = [{ dx: a.left - d.right, dy: 0 }, { dx: a.right - d.left, dy: 0 },
                   { dx: 0, dy: a.top - d.bottom }, { dx: 0, dy: a.bottom - d.top }]
      .filter((m) => d.left + m.dx >= EDGE && d.right + m.dx <= innerWidth - EDGE &&
                     d.top + m.dy >= EDGE && d.bottom + m.dy <= innerHeight - EDGE)
      .sort((m, n) => Math.abs(m.dx) + Math.abs(m.dy) - Math.abs(n.dx) - Math.abs(n.dy));
    if (moves.length) return moves[0];
    // the taller of the rooms above and below the place; the dialog stays centred on its own middle as it shrinks
    const below = innerHeight - EDGE - a.bottom, above = a.top - EDGE, room = Math.max(below, above);
    if (room < MIN_H) return null;
    const h = Math.min(d.bottom - d.top, room), mid = (d.top + d.bottom) / 2;
    const top = below >= above ? a.bottom : a.top - h;
    return { dx: 0, dy: top - (mid - h / 2), h };
  }

  // The dialog placed for the place's box `r`: stepped aside, left where it is (it covers nothing), or faded where
  // no move fits. It depends on the box and the window alone (aside measures where the dialog rests), so the same
  // box always gets the same answer and the dialog never swings between two.
  function makeRoom(p, r) {
    dlg.style.removeProperty("--ks-wc-h");          // measured at its full height (aside)
    const m = aside(r);
    p.how = !m ? "faded" : m.dx || m.dy ? "aside" : "clear";
    dlg.style.setProperty("--ks-wc-dx", (m ? m.dx : 0) + "px");
    dlg.style.setProperty("--ks-wc-dy", (m ? m.dy : 0) + "px");
    if (m && m.h) dlg.style.setProperty("--ks-wc-h", m.h + "px");
    dlg.classList.toggle("ks-wc-aside", p.how === "aside");
    dlg.classList.toggle("ks-wc-faded", p.how === "faded");
  }

  // What the ring goes round now. The place itself while it shows. A place that is missing or left the page (its
  // header drawn again) is looked up afresh every frame, so a control that turns up takes the ring from its way in. A
  // pane just shown lays its header out a few frames later and may fold the control into its ⋯ drawer then, so the
  // drawer is pinned again; a place that still will not show after REFOLD_FRAMES hands the ring to its way in (null:
  // nothing to ring this frame).
  function ringedNow(p) {
    if (!inView(p.target)) {
      const fresh = p.place.find();
      if (fresh && fresh !== p.target) p.target = fresh;
    }
    if (inView(p.target)) { p.misses = 0; return p.target; }
    if (p.target && p.target.isConnected && !p.target.closest(".tb-pinned")) unfold(p.target);
    if (++p.misses <= REFOLD_FRAMES) return p.el !== p.target && inView(p.el) ? p.el : null;
    return nearOf(p.place);
  }

  // Every frame: the ring follows its place, and the dialog makes room again whenever that place's box or the window
  // changed (a pane that settles, a drawer that opens, a resize, the ring handed to the way in).
  function follow() {
    const p = pointing;
    if (!p) return;
    const el = ringedNow(p);
    if (!el) {
      // nothing of the place shows: the ring hides rather than marking a corner, and gives up once the way in is gone
      if (p.misses > REFOLD_FRAMES) { endPointing("gone"); return; }
      p.ring.style.visibility = "hidden";
      p.raf = requestAnimationFrame(follow);
      return;
    }
    p.el = el;
    // said aloud when it lights, and again when it moves between the place and its way in
    const real = el === p.target;
    if (real !== p.saidReal) { p.saidReal = real; say("Ringed: " + (real ? "" : "the way to ") + p.place.say() + "."); }
    const r = el.getBoundingClientRect();
    const key = [el === p.target, r.left, r.top, r.right, r.bottom, innerWidth, innerHeight].join();
    if (key !== p.key) {
      p.key = key;
      makeRoom(p, r);
      const pad = 4;
      // kept inside the window, so a control flush with its edge (a phone's header) still shows its whole ring
      const left = Math.max(0, r.left - pad), top = Math.max(0, r.top - pad);
      const right = Math.min(innerWidth, r.right + pad), bottom = Math.min(innerHeight, r.bottom + pad);
      Object.assign(p.ring.style, { left: left + "px", top: top + "px",
                                    width: right - left + "px", height: bottom - top + "px" });
    }
    p.ring.style.visibility = "";
    p.raf = requestAnimationFrame(follow);
  }

  async function showWhere(btn, place) {
    const seq = ++pointSeq;
    pending = seq;                                 // a body redrawn now would take the pressed button away (redraw)
    endPointing();
    const main = dlg.querySelector(".ks-wc-main"), scroll = main.scrollTop;
    let el = null;
    try { el = await bringOut(place); } catch (e) { console.error(e); }   // a failure still lets held redraws run
    // another press, a close or a reopening while the page moved: that one owns the dialog now
    if (seq !== pointSeq || !dlg.open) return;
    pending = 0;
    main.scrollTop = scroll;                       // a focus or a relayout on the way never moves the reader's place
    if (document.activeElement !== btn && btn.isConnected) btn.focus({ preventScroll: true });
    if (!el) { flushRedraw(); return; }
    const ring = document.createElement("div");
    ring.className = "ks-wc-ring";
    ring.setAttribute("aria-hidden", "true");
    dlg.appendChild(ring);
    // the control itself, or null where it is missing: follow keeps looking for it while its way in is ringed
    const target = place.find();
    pointing = { el, target, place, ring, how: "clear", key: "", raf: 0, saidReal: null, since: performance.now(),
                 timer: setTimeout(() => endPointing("timeout"), flash.ms),
                 misses: el === target ? 0 : REFOLD_FRAMES + 1 };   // bringOut found only the way in
    dlg.classList.add("ks-wc-pointing");
    follow();
    if (!pointing) return;                         // the place went in the meantime
    addEventListener("keydown", onFlashKey, true);
    addEventListener("pointerdown", onFlashPress, true);
    addEventListener("click", onFlashClick, true);
  }

  // The polite live region announces a film change or a place on the page. Emptying it first lets it repeat a message.
  let sayRaf = 0;
  function say(text) {
    const live = dlg.querySelector(".ks-wc-said");
    cancelAnimationFrame(sayRaf);
    live.textContent = "";
    if (text) sayRaf = requestAnimationFrame(() => { live.textContent = text; });
  }

  // Keys during a flash. Escape only ends the flash: the dialog stays, and a second Escape closes it as usual. Enter or
  // Space on a Show me where also only ends it, rather than starting it again. A bare modifier does nothing, and any
  // other key ends the flash and does what it does. A held key's repeats neither end nor restart a flash.
  function onFlashKey(e) {
    if (!pointing || MODIFIERS.has(e.key)) return;
    const onShow = (e.key === "Enter" || e.key === " ") && e.target instanceof Element &&
      dlg.contains(e.target) && e.target.closest(".ks-wc-show");
    if (e.repeat) { if (onShow || e.key === "Escape") stopEvent(e); return; }
    endPointing("key");
    if (e.key !== "Escape" && !onShow) return;
    stopEvent(e);
    holdKey(e.key);
  }

  // The key that ended a flash, held until its keyup or HOLD_MS: its repeats are refused (build), so are the dialog's
  // close requests while it is Escape (build), and Space's keyup, which is when Space presses a button, goes too. A
  // modifier pressed meanwhile changes nothing.
  let held = null;
  function holdKey(key) {
    if (held) held.end();
    const h = held = { key };
    const up = (u) => { if (u.key !== key) return; if (key === " ") stopEvent(u); h.end(); };
    const timer = setTimeout(() => h.end(), HOLD_MS);
    h.end = () => { if (held !== h) return; held = null; clearTimeout(timer); removeEventListener("keyup", up, true); };
    addEventListener("keyup", up, true);
  }

  // The box the dialog rests at, or is sliding to: a press is judged against where the dialog will be, not where it
  // is on its way.
  function goalBox() {
    const r = dlg.getBoundingClientRect(), cs = getComputedStyle(dlg);
    const aside = dlg.classList.contains("ks-wc-aside");
    const to = (v) => (aside ? parseFloat(dlg.style.getPropertyValue(v)) || 0 : 0);
    const sx = to("--ks-wc-dx") - (parseFloat(cs.left) || 0), sy = to("--ks-wc-dy") - (parseFloat(cs.top) || 0);
    return { left: r.left + sx, right: r.right + sx, top: r.top + sy, bottom: r.bottom + sy };
  }

  // A press during a flash. Inside the dialog's box, while the dialog shows, the press goes through and the flash
  // ends at its click (onFlashClick): ending it at the press would slide the dialog away from under the pointer, and a
  // press on another Show me where then starts the next flash. Anywhere else (the backdrop, the ringed control), or
  // anywhere while the dialog is faded, the press only brings the dialog back: the flash ends and the rest of that
  // press is swallowed, so it activates nothing, neither the page's control nor the faded text.
  function onFlashPress(e) {
    const p = pointing;
    if (!p) return;
    if (inBox(goalBox(), e) && p.how !== "faded") return;
    endPointing("press");
    swallowPress(e);
  }
  function onFlashClick() { if (pointing) endPointing("click"); }

  // The rest of one swallowed press: its pointer's pointerup, its mousedown, mouseup and click. The hold ends at that
  // click, soon after the release or a context menu, at once at a pointercancel, the same pointer pressing again, any
  // key, the window losing focus or the dialog closing, and in any case PRESS_MS after the press. A click with no
  // pointer behind it (detail 0: a key or assistive technology) is never swallowed.
  let swallowing = null;
  function swallowPress(e) {
    stopEvent(e);
    if (swallowing) return;
    const id = e.pointerId, s = swallowing = { timers: [] };
    const mine = (ev) => ev.pointerId === undefined || ev.pointerId === id;
    const soon = () => s.timers.push(setTimeout(done, 400));
    const eat = (ev) => {
      if (ev.type === "click") { if (ev.detail !== 0) stopEvent(ev); done(); return; }
      if (!mine(ev)) return;
      stopEvent(ev);
      if (ev.type === "pointerup") soon();
    };
    const handlers = {
      mousedown: eat, pointerup: eat, mouseup: eat, click: eat,
      pointerdown: (ev) => { if (mine(ev)) done(); },
      pointercancel: (ev) => { if (mine(ev)) done(); },
      contextmenu: soon, keydown: () => done(), blur: (ev) => { if (ev.target === window) done(); },
    };
    function done() {
      if (swallowing !== s) return;
      swallowing = null;
      s.timers.forEach(clearTimeout);
      for (const t in handlers) removeEventListener(t, handlers[t], true);
    }
    s.done = done;
    s.timers.push(setTimeout(done, PRESS_MS));
    for (const t in handlers) addEventListener(t, handlers[t], true);
  }
  function stopEvent(e) { e.preventDefault(); e.stopImmediatePropagation(); }

  function endPointing(why) {
    const p = pointing;
    if (!p) return;
    pointing = null;
    lastEnd = { why: why || "next", at: performance.now() };
    cancelAnimationFrame(p.raf);
    clearTimeout(p.timer);
    removeEventListener("keydown", onFlashKey, true);
    removeEventListener("pointerdown", onFlashPress, true);
    removeEventListener("click", onFlashClick, true);
    p.ring.remove();
    say("");
    dlg.classList.remove("ks-wc-pointing", "ks-wc-aside", "ks-wc-faded");
    // a redraw held for the flash runs once this event is done, so a click that ended it still reaches its button
    if (redrawDue) setTimeout(flushRedraw);
  }
  // for tests and support: what the dialog points at now and how it made room, and why the last flash ended
  const pointingNow = () => (pointing ? { el: pointing.el, how: pointing.how, since: pointing.since } : null);

  // ------------------------------------------------------------------ the header's Welcome button
  // Only visitors and temporary accounts get Welcome. A person waiting for a seat sees the stamped preview too,
  // and an invite can sign a person in without a username, so check both the line and the door's temporary flag.
  const welcomeBtn = () => $("ksWelcomeBtn");
  let temporary = false, keepable = false, buttonShown = false;
  function paintWelcomeButton() {
    const inLine = document.documentElement.getAttribute("data-kg-line") === "1";
    const b = welcomeBtn(), on = !inLine && (stampedPreview() || temporary);
    if (!b || b.hidden === !on) return;
    b.hidden = !on;
    // A content id also records a Welcome opened before the separate flag existed.
    b.classList.toggle("ks-wb-pulse", on && !buttonShown && !sharedLanding && !shownHere &&
      !lsGet(OPENED_KEY) && !lsGet(SEEN_KEY));
    if (on) buttonShown = true;
    paintHint();
    // the header fits its words to its room at a resize (chrome.js sizeHeader), and the button came after the first fit
    window.dispatchEvent(new Event("resize"));
  }
  // The Welcome's footer says how to open it again: by the header's button where the reader has it, else by the ?
  // menu's row.
  const HINT_BUTTON = "Reopen any time: <b>Welcome</b>, top right.";
  const HINT_MENU = "Reopen any time: <b>?</b> in the header, then <b>Welcome</b>.";
  function paintHint() {
    const h = dlg && dlg.querySelector(".ks-wc-hint"), b = welcomeBtn();
    if (h) h.innerHTML = b && !b.hidden ? HINT_BUTTON : HINT_MENU;
  }
  function wireWelcomeButton() {
    const b = welcomeBtn();
    if (!b) return;
    b.innerHTML = '<span class="ks-wb-ico" aria-hidden="true">' + icon("info", 14) + "</span><span>Welcome</span>";
    b.addEventListener("click", open);
    addEventListener("storage", (e) => {
      if (e.key === OPENED_KEY && e.newValue) b.classList.remove("ks-wb-pulse");
    });
    document.addEventListener("kscope:account", (e) => {
      const st = e.detail;
      temporary = !!st && st.who === "person" && st.temporary === true && !st.username;
      keepable = temporary && st.can_set === true;
      paintWelcomeButton();
    });
    paintWelcomeButton();
  }

  // A temporary account's logout returns to the door root. Consume its fragment before kernel navigation
  // reads the hash, so a reload follows the usual first-visit rule.
  const welcomeRequested = location.hash === "#welcome";
  if (welcomeRequested) history.replaceState(history.state, "", location.href.split("#")[0]);
  function mode() {
    const m = /[?&]welcome=([a-z]+)/.exec(location.search);
    return m ? m[1] : welcomeRequested ? "show" : "";
  }
  const afterLoad = () => new Promise((res) => {
    if (document.readyState === "complete") res();
    else addEventListener("load", () => res(), { once: true });
  });

  function quiet() {
    const m = mode();
    return sharedLanding || m === "off" || (navigator.webdriver && m !== "auto" && m !== "show");
  }

  async function start() {
    const m = mode();
    if (quiet()) { isReady = true; return; }
    const d = await load();
    await afterLoad();
    // the first subjects list says whether this is a new person's first open (app_nav.js targetsHint), so the target
    // tip paints in its final colour; a serve that is slow to list does not hold the dialog past 3 s
    await Promise.race([window.KSubjectsKnown || Promise.resolve(), new Promise((res) => setTimeout(res, 3000))]);
    const seen = lsGet(SEEN_KEY), invite = invited();
    if (m === "show" || firstOpen.wanted || invite || seen === null || (seen !== d.id && d.update !== "quiet")) show(d);
    else if (seen !== d.id) paintDot(true);
    isReady = true;
  }

  // An invite's link just landed in this tab: the join page left the door's word on it (KPreview.invite) and cleared
  // INVITE_SHOWN, so the Welcome opens with its sign-up block whatever this browser read before, once per landing.
  const INVITE_SHOWN = "kg_invite_shown";
  function invited() {
    if (!previewing() || !window.KPreview || !KPreview.invite || !KPreview.invite()) return false;
    try {
      if (sessionStorage.getItem(INVITE_SHOWN)) return false;
      sessionStorage.setItem(INVITE_SHOWN, "1");
    } catch (e) { /* no storage: it opens as on a first visit */ }
    return true;
  }

  // A new person's very first open (first_open.py, app_nav.js): the dialog opens even where this browser has read
  // it, since its tips are theirs to see, once per page session: a reload of that page, or a dialog this page showed
  // already, does not open it again. Nor does a sign-in in a visitor's tab that showed it (personstore.js sets
  // FIRST_KEY).
  function firstOpen() {
    if (sharedLanding) return;
    let done = null;
    try { done = sessionStorage.getItem(FIRST_KEY); sessionStorage.setItem(FIRST_KEY, "1"); } catch (e) { /* none */ }
    // open already without the target tip (no kernel was on screen yet): drawn again, so it names the menu that is
    // on screen now, at the place the reader had scrolled to; a menu of one kernel leaves the tip out by design
    if (dlg && dlg.open && doc) {
      if (!dlg.querySelector(".ks-wc-main .ks-wc-targets") && PLACES.targets.has()) redraw();
      return;
    }
    if (done || shownHere) return;
    firstOpen.wanted = true;
    if (isReady && !quiet() && !(dlg && dlg.open)) open().catch((e) => console.error(e));
  }

  function init() {
    const row = helpRow();
    if (row) row.addEventListener("click", open);
    wireWelcomeButton();
    document.addEventListener("kscope:isa-base", redraw);
    // the serve's status says whether this is a person's hosted workspace, and its numbers (the Good to know block),
    // and whether this is a visitor's preview (the preview block): a dialog drawn before it answered, or before either
    // changed, is drawn again
    const statusMoved = () => { if (dlg && dlg.open && doc && statusWords() !== drawnStatus) redraw(); };
    if (window.Panes && Panes.onStatus) Panes.onStatus(statusMoved);
    document.addEventListener("kscope:workspace", statusMoved);
    // a kernel on screen comes after the list that names it, so the count of kernels the menu offers is known by then
    document.addEventListener("kscope:subject", statusMoved);
    document.addEventListener("kscope:public-invite", statusMoved);
    document.addEventListener("kscope:visitor-state", statusMoved);
    // after wireWelcomeButton's listener, which reads the account state into temporary and keepable
    document.addEventListener("kscope:account", statusMoved);
    // a window resized, or a phone turned, across the small-window rule (smallWindow) draws the body again, so the
    // poster leads the text or goes back into it as a fresh open would draw it. A phone is panes.js's body.ks-mobile,
    // which it sets a moment after the resize, so the body's class is followed too.
    const posterMoved = () => { if (dlg && dlg.open && doc && posterLeads() !== drawnLeading) redraw(); };
    addEventListener("resize", posterMoved);
    new MutationObserver(posterMoved).observe(document.body, { attributes: true, attributeFilter: ["class"] });
    // An early open can precede PersonStore's second clear of localStorage. The marks are written again, so a reload
    // or a sign-in from here opens no second Welcome.
    window.PersonStore?.ready.then(() => {
      if (!shownHere) return;
      lsSet(OPENED_KEY, "1");
      lsSet(SEEN_KEY, doc.id);
    }, () => {});
    start().catch((e) => { console.error(e); isReady = true; });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();

  window.KWelcome = {
    open, openSignUp, close, firstOpen, quiet, isOpen: () => !!(dlg && dlg.open), ready: () => isReady,
    contentId: () => (doc ? doc.id : null), parse, sectionOf, render, tipsToggle, FALLBACK, SEEN_KEY,
    pointing: pointingNow, lastEnd: () => lastEnd, flash, film: filmNow, FILM_KEY,
  };
})();
