// The recordings strip (docs/TUTORIAL_BUNDLES.md, Seeding rules 4 and 5) sits at the end of the pane bar
// or in #ksNotices on a phone. When a pane draws rows from a tutorial bundle, it calls note(seeded).
// One pill per kernel says these are recordings and who can run kernels here. A recording of another arch
// gets a stronger warning. The pure model uses seededchip.js for the words. Dismissals persist per kernel.
(function () {
  "use strict";
  const KEY = "ks:seeded-banner@1";
  const SC = () => (typeof window !== "undefined" && window.SeededChip) || null;

  // the kernel a subject file names: "softmax_rows_x.json" -> "softmax_rows_x"
  const stem = (f) => String(f || "").replace(/\.json$/, "");
  // A live copy (<kernel>_x) is the kernel; the __ref twin never is.
  function covers(kernel, shown) {
    if (!kernel) return false;
    if (shown == null || shown === "") return true;        // subject not announced yet
    const f = stem(shown);
    return f === kernel || (f.startsWith(kernel + "_") && !/__ref(_|$)/.test(f));
  }

  // What the pill adds after where the results come from depends on who reads it (audience()):
  //   "guest"   a visitor on the door's preview page, who only compiles: registered users can run kernels here.
  //   "person"  someone signed in to a studio with people: as a registered user, they can run kernels on this GPU too.
  //   "line"    a registered person waiting in the line for a seat, on the door's preview page: the same words.
  //   ""        a serve of one's own, where nobody registers: Build runs them on your GPU.
  // exec === false (no GPU boundary) drops the second part for a person and on one's own serve: there Build runs
  // nothing. The preview page's status is the recording's, which names no GPU boundary, so exec says nothing about a
  // person in the line. cpu: a cpu-only server, which never runs anything, so the pill says only "Recorded results"
  // (the hover keeps where from). A recording of another arch than this host's names "this server's GPU", since the
  // GPU that made the recording is not the one here.
  // A guest gets no pill for a recording of this host's own arch: that is the baseline guest demo, since the preview
  // page holds the guest starter's kernel alone (preview_build.py installs the starting list's guest row and refuses a
  // catalog that holds anything else), and every pane that draws one of its recorded rows labels it "recorded on
  // <gpu>" (seededchip.js).
  function model(seeded, shown, exec, cpu, audience) {
    const chip = SC();
    if (!chip || !seeded || typeof seeded !== "object" || chip.label(seeded) == null) return null;
    const kernel = typeof seeded.kernel === "string" ? seeded.kernel : "";
    if (!covers(kernel, shown)) return null;
    const gpu = chip.gpu(seeded);
    const other = chip.archs(seeded);
    if (audience === "guest" && !other) return null;
    const here = other || !gpu ? "this server's GPU" : "this GPU";
    const where = other
      ? `These results are recordings${gpu ? " from " + gpu : ""}, recorded on ${other.arch}; ` +
        `this host builds ${other.host}`
      : `These results are recordings${gpu ? " from " + gpu : ""}`;
    const text = cpu === true ? where + "."
      : audience === "guest" ? `${where}, registered users can run kernels on ${here}.`
      : audience === "line" || (audience === "person" && exec !== false)
        ? `${where}. As a registered user, you can run kernels on ${here} too!`
      : exec === false ? where + "."
      : where + ". Build to run them on your GPU.";
    // The narrow face puts the meaning first, so an ellipsis cuts the numbers, never the caveat.
    const short = other
      ? `Other arch: recordings from ${gpu || "a GPU"} (${other.arch}, host ${other.host})`
      : `Recordings from ${gpu || "a GPU"}`;
    if (cpu === true)
      return { kernel, strong: !!other, text: "Recorded results", short: "Recorded results",
               title: [text, chip.title(seeded)].filter(Boolean).join("\n") };
    return { kernel, strong: !!other, text, short, title: chip.title(seeded) };
  }

  let SHOWN = null;          // the subject file on screen (kscope:subject), null until announced
  let NOW = null;            // the kernel the recordings note speaks for
  // Panes drawing a seeded row now: the note goes when the user's own results replaced them all.
  const SRC = new Map();
  const MEM = {};            // dismissals of this page, for when storage is blocked
  // null until /api/status answers.
  let EXEC = null, CPU = false, PROBING = false;
  const PN = () => (typeof window !== "undefined" && window.Panes) || null;
  // Who reads the line (model): a visitor on the door's preview page is a "guest", and a registered person waiting in
  // its line for a seat (preview.js, line.js) is "line"; someone signed in to a studio with people (the serve stamps
  // data-kg-person with their name, and "owner" on a serve of one's own) is a "person"; anyone else reads it on a
  // serve of their own.
  function audience() {
    const root = document.documentElement;
    if (root.getAttribute("data-kg-preview") === "1")
      return root.getAttribute("data-kg-line") === "1" ? "line" : "guest";
    const whose = root.getAttribute("data-kg-person") || "";
    return whose && whose !== "owner" ? "person" : "";
  }

  function dismissed() {
    let d = {};
    try { d = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { d = {}; }
    return Object.assign({}, MEM, d);
  }
  function dismiss(kernel) {
    MEM[kernel] = true;
    try {
      const d = dismissed();
      d[kernel] = true;
      localStorage.setItem(KEY, JSON.stringify(d));
    } catch (e) { /* storage blocked: kept for this page only */ }
  }

  // Use the first recording for the kernel on screen unless its reader dismissed the note.
  function recordingsNote() {
    let m = null;
    for (const seeded of SRC.values()) { m = model(seeded, SHOWN, EXEC, CPU, audience()); if (m) break; }
    return m && !dismissed()[m.kernel] ? m : null;
  }
  // the pane bar when the page has one (desktop), else the notice strip
  function host() {
    const bar = document.body && !document.body.classList.contains("ks-mobile")
      ? document.querySelector(".pane-bar") : null;
    if (bar) {
      let slot = document.getElementById("ksSeededSlot");
      if (!slot || slot.parentElement !== bar) {
        if (!slot) {
          slot = document.createElement("div");
          slot.id = "ksSeededSlot";
          slot.className = "ks-seededslot";
        }
        bar.appendChild(slot);
      }
      return slot;
    }
    return document.getElementById("ksNotices") || null;
  }
  function removeNote() {
    NOW = null;
    const el = document.getElementById("ksSeededNote");
    if (el) el.remove();
  }
  function paintNote(m) {
    const strip = host();
    if (!strip) return;
    let el = document.getElementById("ksSeededNote");
    if (!el) {
      el = document.createElement("div");
      el.id = "ksSeededNote";
      el.setAttribute("role", "status");
    }
    if (el.parentElement !== strip) strip.insertBefore(el, strip.firstChild);
    el.className = "ks-seedednote" + (m.strong ? " strong" : "");
    // The pill may be cut: the title keeps the whole sentence. It rides the faces, not the pill, so
    // hovering the close button shows only its own tip (a pill title came up natively beside it).
    const whole = m.text + (m.title ? "\n" + m.title : "");
    el.removeAttribute("title");
    el.textContent = "";
    const ico = document.createElement("span");
    ico.className = "ksn-ico";
    ico.setAttribute("aria-hidden", "true");
    ico.textContent = m.strong ? "\u26A0" : "i";   // a plain "i": the circled-i glyph is missing from the UI fonts
    const txt = document.createElement("span");
    txt.className = "ksn-txt";
    txt.textContent = m.text;
    const sh = document.createElement("span");
    sh.className = "ksn-short";
    // no aria-hidden: CSS shows one face and hides the other with display:none, so the face on screen is the
    // accessible text (a phone shows only the short one), and the title keeps the whole sentence
    sh.textContent = m.short;
    const x = document.createElement("button");
    x.type = "button";
    x.className = "ksn-x";
    x.textContent = "\u2715";
    x.title = "hide this for this kernel";
    x.setAttribute("aria-label", "hide this notice for this kernel");
    x.onclick = () => {
      // The button goes with the pill, so the keyboard rests where the pill was.
      const held = document.activeElement === x, strip = el.parentElement;
      dismiss(m.kernel); SRC.clear(); removeNote();
      if (held) KFocus.rest(strip);
    };
    for (const face of [ico, txt, sh]) face.title = whole;
    el.append(ico, txt, sh, x);
    el.dataset.text = m.text;
  }
  // Show, update or remove the recordings note as the panes change.
  function sync() {
    // Ask once whether this serve can run, before a recordings note speaks.
    const P = PN();
    if (EXEC === null && SRC.size && P && P.probeStatus && P.execAvailable) {
      if (!PROBING) {
        PROBING = true;
        Promise.resolve().then(() => P.probeStatus()).catch(() => null).then((st) => {
          PROBING = false;
          if (EXEC === null) EXEC = !!P.execAvailable(st);
          CPU = !!(P.cpuOnly && P.cpuOnly(st));
          sync();
        });
      }
      return;
    }
    const m = recordingsNote();
    if (!m) { removeNote(); return; }
    const el = document.getElementById("ksSeededNote");
    // A breakpoint change moves the pill's home.
    if (NOW === m.kernel && el && el.dataset.text === m.text &&
        el.parentElement === host()) return;
    NOW = m.kernel;
    paintNote(m);
  }
  /** The pane `src` draws a seeded row: say so, unless this kernel's strip was dismissed. */
  function note(seeded, src) {
    const key = src || "";
    if (!model(seeded, SHOWN)) return;
    SRC.set(key, seeded);
    sync();
  }
  /** The pane `src` no longer draws a seeded row (the user's own result replaced it). */
  function retract(src) {
    if (SRC.delete(src || "")) sync();
  }

  const API = { model, covers, note, retract, clear: () => { SRC.clear(); removeNote(); } };
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    window.SeededBanner = API;
    document.addEventListener("kscope:status", (e) => {
      const P = PN();
      if (!P || !P.execAvailable) return;
      const now = !!P.execAvailable(e && e.detail);
      const cpu = !!(P.cpuOnly && P.cpuOnly(e && e.detail));
      if (now !== EXEC || cpu !== CPU) { EXEC = now; CPU = cpu; if (SRC.size) sync(); }
    });
    document.addEventListener("kscope:subject", (e) => {
      const d = (e && e.detail) || {};
      if (d.phase === "prepare") return;
      SHOWN = d.file || null;
      // A note may still wait on the status probe, with NOW unset.
      for (const [k, s] of SRC) if (!model(s, SHOWN)) SRC.delete(k);
      if (NOW && !covers(NOW, SHOWN)) removeNote();
      sync();
    });
    // Follow panes.js's body.ks-mobile class, which changes after the resize.
    let mobile = null;
    const follow = () => {
      const now = document.body.classList.contains("ks-mobile");
      if (now !== mobile) { mobile = now; if (SRC.size) sync(); }
    };
    const watch = () => {
      if (typeof MutationObserver !== "function" || !document.body) return;
      mobile = document.body.classList.contains("ks-mobile");
      new MutationObserver(follow).observe(document.body,
        { attributes: true, attributeFilter: ["class"] });
    };
    if (document.body) watch(); else document.addEventListener("DOMContentLoaded", watch);
  }
  if (typeof module === "object" && module.exports) {
    // node tests: `window.SeededChip` is set by the test before require()
    module.exports = API;
  }
})();
