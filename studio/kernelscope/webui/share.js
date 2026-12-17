"use strict";
// share.js — window.KShare: share links in the page.
//
// Making one: "Share public link…" in a kernel row's ⋯ menu (catalog.js act) and in the command palette (cmdk.js)
// posts share_create for that kernel, and a small dialog gives the link (<this page>#share=<id>), a Copy button and
// how long it lives. A link is the kernel's latest build on this serve, as its Source and SASS panes show it. The page
// offers it only where the serve says it makes links (api/status share_links: not on a public serve, in a personal
// workspace or with links off).
//
// Opening one: app.js main and its hashchange hand a #share=<id> (subject.js parseHash) to open(), which reads
// GET api/share, the id in its X-KScope-Share header, and shows the link's view as the kernel that lives only in this
// page (browserkernel.js), whose net answers every request that names it, so nothing of the share is saved or sent to
// the person's serve until they press an Add button.
//   * A signed-in person sees it read-only, with one strip above the source: "Shared link · <name> · read-only ·
//     expires <date> [Add to default project] [Add to project] [×]". Add to default project is the New kernel dialog's copy card
//     (app_nav.js copySourceOfScreen hands it the share's source with no kernel name); Add to project is the
//     Project pane's newProject seeded with the share's files. × or picking another kernel leaves the share.
//   * A visitor (a stamped preview, preview.js) gets the same view in compile-only mode: a one-file share is
//     editable and Build compiles the edit (liveedit.js guestBuild); a share of several files asks them to sign in.
//     On a first visit the Welcome explains the mode, as for any first visitor.
//   * A link that expired or was removed (404) says so in the strip, and the person's own kernel opens. A link that
//     could not be read for another reason says why. When a reload may help (a busy door or no answer), the person's
//     own kernel opens under the link's address, so a reload tries it again; a bad id or links that are off say so
//     and open it under its own address.
//   * A kernel picked or another link opened while a link is being read takes the screen, and that link then paints
//     nothing and says nothing.
// In a personal workspace whose people front keeps links (api/status share_guests, install.sh --share-links), a
// link's visitor may edit and compile a copy of it, which the dialog says, and "Shared links…" (the palette) lists the
// person's links, each with Copy and Revoke. A visitor reads whether they may register here from the door's
// data-kg-registration (open, invite or closed).
// A share is a stranger's text, so every string of it is put on the page as text, never as markup.
(function () {
  let SHOWN = null;            // {id, name, expires, multi, main} while a share is the kernel on screen
  let OWN = null;              // app.js: opens the person's own kernel, as the boot would

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = String(text);
    return n;
  };
  const button = (cls, text, run) => {
    const b = el("button", cls, text);
    b.type = "button";
    b.addEventListener("click", run);
    return b;
  };
  // a link lives a week, so its day and time say when it ends: "Dec 3, 10:18 PM"
  const when = (ms) => (Number.isFinite(ms) ? new Date(ms).toLocaleString(undefined,
    { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "an unknown date");
  const preview = () => !!(window.Panes && Panes.preview && Panes.preview());
  // whether this serve makes links for this person (status.py share_links)
  const statusRaw = () => (window.Panes && Panes.statusSync ? Panes.statusSync() : null);
  const status = () => statusRaw() || {};
  const on = () => !!status().share_links;
  // whether a link's visitors may edit and compile its copy, and the person lists theirs (person_links.py)
  const guests = () => !!status().share_guests;
  // whether a compile-only visitor can create a share link here (data-kg-preview-builds + data-kg-share-links)
  const canGuestShare = () => preview() && !(window.KLine && KLine.on()) &&
    !!(window.KPreview && KPreview.builds && KPreview.builds() && KPreview.shares && KPreview.shares());
  const canShare = () => (preview() ? canGuestShare() : on());
  const linkOf = (id) => location.origin + location.pathname + "#share=" + encodeURIComponent(id);
  let sharing = false;

  const cleanLabel = (raw) => String(raw || "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 64) ||
    "kernel";

  // ------------------------------------------------------------------ making a link
  // Why the kernel on screen cannot be shared, in a few words for the palette ("" when it can).
  function whyNot() {
    const file = window.KSubject ? KSubject.current().file : null;
    if (!file) return "needs a kernel: open or create one first";
    if (preview()) return canGuestShare() ? "" : "log in to share a link";
    if (window.KBrowserKernel && file === KBrowserKernel.FILE) return "this kernel lives only in this browser";
    return "";
  }
  function paintShareBtn() {
    const btn = document.getElementById("srcShareBtn");
    if (!btn) return;
    // Before /api/status resolves on a non-preview page (statusSync() === undefined), reserve width via
    // visibility:hidden so enabling Share on status does not shift the Source header after reveal.
    const pending = !preview() && statusRaw() === undefined;
    const show = pending || canShare();
    const changed = btn.hidden !== !show;
    btn.hidden = !show;
    btn.style.visibility = pending ? "hidden" : "";
    btn.disabled = pending || sharing || !show || (!preview() && !!whyNot());
    btn.textContent = sharing ? "Sharing" : "Share";
    btn.title = preview()
      ? "Compile and share a 7-day public link to this kernel"
      : "Share a 7-day public link to this kernel";
    if (changed && window.KToolbar && KToolbar.get) {
      const tb = KToolbar.get("src");
      if (tb && tb.relayout) tb.relayout();
    }
  }
  function markRebuilt() {
    if (SHOWN) SHOWN.rebuilt = true;
  }
  // `name`: a kernel row's (its ⋯ menu), else the kernel on screen (the Source toolbar or the palette), which the
  // link calls by the name its breadcrumb shows: a project target's own, never its artifact's machine name.
  async function make(name) {
    if (sharing) return;
    if (preview()) {
      if (!canGuestShare()) { if (window.KPreview) KPreview.ask(); return; }
      // whether Share may give the link on screen again: unexpired, with its code and target as it opened
      const reusable = (link) => {
        if (!link || link.rebuilt || SHOWN !== link) return false;
        const archEl = document.getElementById("edGuestArch");
        const compEl = document.getElementById("edGuestCompiler");
        const sameTarget = (!archEl || archEl.value === link.origArch) &&
          (!compEl || compEl.value === link.origCompiler);
        const unexpired = !Number.isFinite(link.expires) || link.expires > Date.now() + 60000;
        return unexpired && (link.multi || (sameTarget && link.origSource !== null &&
          window.SrcView && SrcView.isReady && SrcView.isReady() && SrcView.getText() === link.origSource));
      };
      const opened = SHOWN;
      if (reusable(opened)) {
        // only while the link still opens: one taken down or removed since it opened would give whoever gets it
        // nothing, so Share makes a new one below instead. The screen is asked again
        // after the read, as the guest may have changed it meanwhile, and a link that cannot be read now makes none.
        const address = location.hash;               // a link opening meanwhile keeps SHOWN until it has loaded
        sharing = true;
        paintShareBtn();
        let state = "unknown";
        try { state = await linkState(opened.id); }
        finally { sharing = false; paintShareBtn(); }
        if (location.hash !== address || !reusable(opened)) return;
        if (state === "live") {
          showLink(opened.name || "kernel", linkOf(opened.id), opened.expires, { multi: !!opened.multi });
          return;
        }
        if (state === "unknown") {
          if (window.KCatalog && KCatalog.alert) KCatalog.alert("Share public link",
            "This link could not be checked just now. Press Share again in a minute.", "No link was made.");
          return;
        }
      }
      // no confirm on the page, no link: a guest's link is made only on their yes below
      if (!window.LiveEdit || !LiveEdit.guestShare || !window.KCatalog || !KCatalog.confirm) return;
      const building = () => {
        if (!(LiveEdit.isBusy && LiveEdit.isBusy())) return false;
        KCatalog.alert("Share public link",
          "A build is already running. Press Share again once it finishes.", "No link was made.");
        return true;
      };
      if (building()) return;
      // what the guest says yes to: a kernel that loads behind the dialog (a restore, a link opening) is not it, so
      // it makes no link (the confirm read)
      const picked = (id) => { const el = document.getElementById(id); return el ? el.value : null; };
      const shown = () => JSON.stringify([window.KSubject ? KSubject.current() : null,
        LiveEdit.buildTexts ? LiveEdit.buildTexts() : null, picked("edGuestArch"), picked("edGuestCompiler")]);
      const asked = shown();
      // A guest's link is public and only the studio's owner can take it down before it expires
      // (person_links.py:PersonLinks.take_down), so the guest says yes to exactly that
      // first.
      const yes = await KCatalog.confirm({
        title: "Share a public link?",
        msg: "Share builds the code in the editor now and keeps it as a public link. Anyone who has the link can " +
          "see, edit and compile a copy of that code for 7 days.",
        note: "A link made without an account cannot be taken down by you before it expires, only by the studio's " +
          "owner, so share no code you want to keep private.",
        ok: "Share" });
      if (!yes || yes.choice !== "ok" || building()) return;
      if (shown() !== asked) {
        KCatalog.alert("Share public link", "The code in the editor changed while you were deciding.",
          "No link was made. Press Share again to share what the editor shows now.");
        return;
      }
      const cur = window.KSubject ? KSubject.current() : {};
      const label = cleanLabel(name || (SHOWN && SHOWN.name) ||
        (window.KBrowserKernel && KBrowserKernel.label && KBrowserKernel.label()) ||
        cur.target || (cur.file || "").replace(/\.json$/, ""));
      sharing = true;
      paintShareBtn();
      let p = null;
      try { p = await LiveEdit.guestShare(label); }
      finally { sharing = false; paintShareBtn(); }
      // no build was started: the editor's status line, or the sign-in box for a kernel of several files, says why
      if (!p) return;
      if (p.ok && p.share && p.share.id) {
        showLink(p.share.name || label, linkOf(p.share.id), Number(p.share.expires_at) * 1000);
        return;
      }
      if (!p.ok && p.stage !== "compile") {
        // a studio's answer names its stage, and a door's own refusal its code, and each says no link was made, since
        // a link is kept only after a build that worked (guests.py); an answer lost on the way, in the browser
        // (browserkernel.js compile's "unreachable") or at the door (a 502 with neither, or the door's answers_busy,
        // which replaces an answer the studio already gave), may come after the studio kept the link, so the page
        // says only what it knows
        const lost = p.stage === "unreachable" || (!p.stage && (!p.code || p.code === "answers_busy"));
        KCatalog.alert("Share public link", p.error || "The server said no.", lost
          ? "The answer was lost, so this page cannot tell whether a link was made." : "No link was made.");
      }
      return;
    }
    let label = name;
    if (!name) {
      if (whyNot()) return;
      const cur = KSubject.current();
      name = cur.file.replace(/\.json$/, "");
      label = cur.target || name;
    }
    sharing = true;
    paintShareBtn();
    let r = null;
    try { r = await Panes.op("share_create", label === name ? { name } : { name, label }); }
    finally { sharing = false; paintShareBtn(); }
    if (!r || !r.ok) {
      if (window.KCatalog) KCatalog.alert("Share public link", (r && r.error) || "The server said no.", "No link was made.");
      return;
    }
    showLink(label, linkOf(r.id), Number(r.expires_at) * 1000);
  }

  let dlg = null;
  function showLink(name, url, expires, opts) {
    if (!dlg) {
      dlg = el("dialog", "kc-dlg ks-share-dlg");
      dlg.id = "ksShareDlg";
      dlg.setAttribute("aria-labelledby", "ksShareTitle");
      const frame = el("form", "kc-frame");
      frame.method = "dialog";
      const head = el("div", "kc-head");
      head.appendChild(el("h2")).id = "ksShareTitle";
      const body = el("div", "kc-body");
      const row = body.appendChild(el("div", "ks-share-row"));
      const field = row.appendChild(el("input", "ks-share-url"));
      field.id = "ksShareUrl";
      field.readOnly = true;
      field.setAttribute("aria-label", "The link");
      field.dataset.notSetting = "a link to copy";
      row.appendChild(button("kc-btn", "Copy", copy)).id = "ksShareCopy";
      body.appendChild(el("p", "kc-msg")).id = "ksShareSays";
      const foot = el("div", "kc-foot");
      foot.appendChild(el("span", "kc-gap"));
      foot.appendChild(button("kc-btn kc-primary", "Done", () => dlg.close())).id = "ksShareDone";
      frame.append(head, body, foot);
      dlg.appendChild(frame);
      document.body.appendChild(dlg);
    }
    dlg.querySelector("#ksShareTitle").textContent = "Share " + name;
    dlg.querySelector("#ksShareUrl").value = url;
    dlg.querySelector("#ksShareCopy").textContent = "Copy";
    dlg.querySelector("#ksShareSays").textContent = preview()
      ? (opts && opts.multi
          ? "Anyone with this link can see this multi-file kernel until " + when(expires) + ", without an account."
          : "Anyone with this link can see, edit and compile a copy of this kernel until " + when(expires) +
            ", without an account.")
      : guests()
      ? "Anyone with this link can see, edit and compile a copy of this kernel's latest build until " + when(expires) +
        ", without an account. Their edits and builds never reach your kernel. Nothing else of yours is shared."
      : "Anyone with this link can see the source and SASS of this kernel's latest build until " + when(expires) +
        ", without signing in. Nothing else of yours is shared.";
    if (window.Picker && Picker.close) Picker.close();       // the kernel menu it came from has done its part
    if (!dlg.open) dlg.showModal();
    const field = dlg.querySelector("#ksShareUrl");
    field.focus();
    field.select();
    field.scrollLeft = 0;                                    // all of it selected, showing its start
  }
  async function copy() {
    const field = dlg.querySelector("#ksShareUrl"), b = dlg.querySelector("#ksShareCopy");
    try { await navigator.clipboard.writeText(field.value); }
    catch (e) { field.select(); try { document.execCommand("copy"); } catch (e2) { /* the link stays selected */ } }
    b.textContent = "Copied";
  }

  // ------------------------------------------------------------------ the person's links (Shared links…)
  let listDlg = null;
  async function list() {
    if (!listDlg) {
      listDlg = el("dialog", "kc-dlg ks-share-dlg");
      listDlg.id = "ksShareList";
      listDlg.setAttribute("aria-labelledby", "ksShareListTitle");
      const frame = el("form", "kc-frame");
      frame.method = "dialog";
      const head = el("div", "kc-head");
      head.appendChild(el("h2", null, "Shared links")).id = "ksShareListTitle";
      const body = el("div", "kc-body");
      body.appendChild(el("p", "kc-msg", "A link opens for anyone who has it until it expires. A revoked link " +
                                          "opens nothing from that moment."));
      body.appendChild(el("ul", "ks-share-links")).id = "ksShareLinks";
      const foot = el("div", "kc-foot");
      foot.appendChild(el("span", "kc-gap"));
      foot.appendChild(button("kc-btn kc-primary", "Done", () => listDlg.close()));
      frame.append(head, body, foot);
      listDlg.appendChild(frame);
      document.body.appendChild(listDlg);
    }
    const ul = listDlg.querySelector("#ksShareLinks");
    const reading = el("li", "ks-share-none");
    reading.innerHTML = KElapsed.wait("Reading your links…");   // the list's read, timed as every wait is
    ul.replaceChildren(reading);
    if (!listDlg.open) listDlg.showModal();
    const r = await Panes.op("share_list", {});
    ul.replaceChildren();
    if (!r.ok) { ul.appendChild(el("li", "ks-share-none", r.error || "Your links could not be read.")); return; }
    for (const link of r.links || []) ul.appendChild(linkRow(link));
    if (!ul.children.length) ul.appendChild(el("li", "ks-share-none", "You have no share links."));
  }
  function linkRow(link) {
    const li = el("li", "ks-share-link");
    li.appendChild(el("span", "ks-share-says", String(link.name) + " · expires " +
                                              when(Number(link.expires_at) * 1000)));
    const copied = button("ed-btn", "Copy link", async () => {
      try { await navigator.clipboard.writeText(linkOf(link.id)); copied.textContent = "Copied"; }
      catch (e) { copied.textContent = "Copy failed"; }
    });
    li.appendChild(copied).dataset.share = "copy";
    li.appendChild(button("ed-btn", "Revoke", async () => {
      const r = await Panes.op("share_revoke", { id: link.id });
      // a link that was already gone is gone all the same
      if (r.ok || r.code === "share_not_found") {
        const ul = li.parentNode;
        li.remove();
        if (ul && !ul.children.length) ul.appendChild(el("li", "ks-share-none", "You have no share links."));
      }
    })).dataset.share = "revoke";
    return li;
  }

  // ------------------------------------------------------------------ opening a link
  // What link `id` answers now, read as open() reads it, with the id in a header and never from the browser's cache,
  // where a serve of links alone keeps them (share_ops.py): "live" when it opens, "gone" when it was removed or taken
  // down (404), and "unknown" when the serve is busy, did not answer, or sent no link whole.
  async function linkState(id) {
    try {
      const res = await fetch("api/share", { headers: { "X-KScope-Share": id }, cache: "no-store" });
      if (res.status === 404) return "gone";
      if (!res.ok) return "unknown";
      const bundle = await res.json().catch(() => null);
      return bundle && bundle.view && typeof bundle.view === "object" ? "live" : "unknown";
    } catch (e) { return "unknown"; }
  }
  // `own(keepAddress)` opens the person's own kernel: when they leave the share or the link is gone, and under the
  // link's address when it could not be read.
  async function open(id, own) {
    OWN = own;
    // the navigation this opening is, begun before the read, so a newer one is seen when the link answers
    const navigation = KSubject.acceptHash(location.hash, true);
    let res = null, bundle = null;
    try {
      // the id in a header, never the URL, where a log, a proxy or the history could keep it (share_store.SHARE_HEADER)
      res = await fetch("api/share", { headers: { "X-KScope-Share": id } });
      bundle = await res.json();
    } catch (e) { /* no answer, or not JSON: said below */ }
    if (!KSubject.ownsNavigation(navigation)) return false;
    const view = res && res.ok && bundle && bundle.view && typeof bundle.view === "object" ? bundle.view : null;
    if (!view) {
      if (res && res.status === 404) return failed("This shared link has expired or was removed.", false);
      const why = (bundle && typeof bundle.error === "string" && bundle.error) ||
        (res ? "the server answered HTTP " + res.status : "the server did not answer");
      // only a busy or absent server may answer otherwise later; a bad id (400) or links that are off (403) never do
      const later = !res || res.status === 429 || res.status >= 500;
      const then = later ? " Reload the page to try again." : res.status === 400 ? " Check that the whole link was " +
        "copied." : "";
      return failed("This shared link could not be read: " + why.replace(/\.$/, "") + "." + then, later);
    }
    const files = Array.isArray(view.files) ? view.files : [];
    const origSource = files[0] && typeof files[0].orig_source === "string" ? files[0].orig_source : null;
    const share = { id, name: String(bundle.name || ""), expires: Date.parse(res.headers.get("Expires") || ""),
                    multi: files.length > 1, main: (files[0] && files[0].path) || null, origSource };
    const visitor = preview(), builds = visitor && !!(window.KPreview && KPreview.builds && KPreview.builds());
    const subject = "share-" + id;
    const kept = builds ? KBrowserKernel.storedSource(subject) : null;
    const painted = await KBrowserKernel.show(view, { navigation, subject, label: share.name,
                                                      editable: builds && !share.multi, source: kept,
                                                      strip: strip(share, visitor) });
    if (!painted) return false;          // a newer navigation took the screen
    // a visitor builds the link for the arch it was built for (its view's), compile only (2026-12-16)
    if (builds && window.LiveEdit && LiveEdit.pickGuestArch) LiveEdit.pickGuestArch(view.arch);
    const archEl = document.getElementById("edGuestArch");
    const compEl = document.getElementById("edGuestCompiler");
    share.origArch = archEl ? archEl.value : "";
    share.origCompiler = compEl ? compEl.value : "";
    share.rebuilt = false;
    SHOWN = share;
    return true;
  }
  function strip(share, visitor) {
    const s = el("span", "ks-share-strip");
    const said = ["Shared link", share.name].concat(visitor ? [] : ["read-only"], ["expires " + when(share.expires)]);
    if (visitor && share.multi) said.push("view-only, since a kernel of several files builds only in an account");
    s.appendChild(el("span", "ks-share-says", said.join(" · ")));
    if (visitor) {
      // the door's word on whether a visitor may register here (data-kg-registration: open, invite or closed). Where
      // sign-up needs an invite this tab does not hold, the visitor dialog's own words and the owner's line on how to
      // ask for one (preview.js byInvite, appendNotPublic); where the door has no sign-up, that it has none.
      // While the door's public invite is open, Register is that invite's link (preview.js joinLink). Its answer may
      // come after the strip is drawn, or change while the strip shows, so the offer is drawn again in its place.
      const reg = document.documentElement.getAttribute("data-kg-registration");
      const offer = () => {
        const old = [...s.querySelectorAll(".ks-share-reg, .ks-visitor-invite, .ks-visitor-contact")];
        const next = old.length ? old[old.length - 1].nextSibling : null;
        old.forEach((n) => n.remove());
        const made = document.createDocumentFragment();
        if (window.KPreview && KPreview.byInvite()) {
          KPreview.appendNotPublic(made);
        } else if ((reg === "open" || reg === "invite") && window.KPreview) {
          KPreview.joinLink(made.appendChild(el("a", "ks-share-reg", "Register to keep your work")));
        } else if (reg === "closed") {
          made.appendChild(el("span", "ks-share-reg", "Registration is not publicly available right now."));
        }
        s.insertBefore(made, next);
      };
      offer();
      // also while the strip is not yet in the page: it is shown once its kernel has loaded (browserkernel.js show)
      document.addEventListener("kscope:public-invite", offer);
    }
    if (!visitor) {
      s.appendChild(button("ed-btn ks-share-add", "Add to default project", () => window.KCatalog &&
        KCatalog.newKernel({ copy: true }))).dataset.share = "scratch";
      s.appendChild(button("ed-btn ks-share-add", "Add to project", addToProject)).dataset.share = "project";
    }
    s.appendChild(closeButton(leave));
    return s;
  }
  function closeButton(run) {
    const x = button("ks-share-x", "×", run);
    x.dataset.share = "leave";
    x.setAttribute("aria-label", run === leave ? "Leave the shared link" : "Dismiss");
    if (run === leave) x.title = "Leave the shared link and open your own kernel";
    return x;
  }
  function addToProject() {
    const bag = window.LiveEdit && LiveEdit.sourceBag ? LiveEdit.sourceBag() : null;
    if (!SHOWN || !bag || !(window.ProjectPane && ProjectPane.newProject)) return;
    const main = SHOWN.main || "main.cu";
    const seed = bag.files ? { files: bag.files, main: bag.main } : { files: { [main]: bag.source }, main };
    if (typeof revealPane === "function") revealPane("proj", true);
    ProjectPane.newProject(Object.assign(seed, { name: SHOWN.name }));
  }
  function leave() {
    SHOWN = null;
    KBrowserKernel.strip(null);
    if (OWN) OWN();
  }
  // A link that could not be shown: the strip says `words` over the person's own kernel, which loading hides, so it
  // is painted again once that kernel is on screen, and only that one: a kernel the person picked while it loaded
  // keeps its own screen. OWN names the file it opens; a ready inside its own call is that file's.
  // A link on screen stays SHOWN until the fallback takes the screen (the listener below drops it then), so a function
  // pick that cancels the fallback keeps that link, its address (keepAddress) and its
  // strip.
  function failed(words, underLink) {
    const s = el("span", "ks-share-strip ks-share-gone");
    let fallback;
    const again = (e) => {
      if (!e.detail || e.detail.phase !== "ready") return;
      document.removeEventListener("kscope:subject", again);
      if (fallback === undefined || e.detail.file === fallback) KBrowserKernel.strip(s);
      else if (e.detail.file === KBrowserKernel.FILE && SHOWN) KBrowserKernel.strip(strip(SHOWN, preview()));
      // any other kernel keeps its own screen, the one already on it too, whose ready hides no
      // strip, unless a newer strip has taken this one's place
      else if (s.isConnected) KBrowserKernel.strip(null);
    };
    s.append(el("span", "ks-share-says", words), closeButton(() => {
      document.removeEventListener("kscope:subject", again);
      KBrowserKernel.strip(null);
    }));
    KBrowserKernel.strip(s);
    document.addEventListener("kscope:subject", again);
    fallback = (OWN && OWN(underLink)) || null;
    if (!fallback) SHOWN = null;         // no kernel came instead: the welcome or the empty page has the screen
    return false;
  }
  // The address of the link on screen, put back by a navigation that leaves it on screen (a function pick) and that
  // cancelled a second link still opening, whose address the page would otherwise keep over the first.
  function keepAddress() {
    if (!SHOWN) return;
    const q = new URLSearchParams(location.hash.replace(/^#/, ""));
    if (q.get("share") === SHOWN.id) return;
    q.set("share", SHOWN.id);
    history.replaceState(null, "", "#" + q.toString());
  }
  // Another kernel on screen leaves the share.
  document.addEventListener("kscope:subject", (e) => {
    const d = (e && e.detail) || {};
    if (d.phase === "ready" && d.file !== KBrowserKernel.FILE) SHOWN = null;
    paintShareBtn();
  });
  function wireShareBtn() {
    const btn = document.getElementById("srcShareBtn");
    if (btn && !btn.dataset.wired) {
      btn.dataset.wired = "1";
      btn.addEventListener("click", () => make());
    }
    paintShareBtn();
    if (window.Panes && Panes.onStatus) Panes.onStatus(paintShareBtn);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wireShareBtn, { once: true });
  else wireShareBtn();

  window.KShare = { make, open, list, whyNot, on, canShare, guests, keepAddress, paintShareBtn, markRebuilt,
                    shown: () => SHOWN };
})();
