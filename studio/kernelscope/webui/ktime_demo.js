// ktime_demo.html's own script (a file, so the page's CSP runs no inline script).
(function () {
  const host = document.getElementById("kdHost");
  const out = document.getElementById("kdOut");
  const IDLE = out.textContent;           // the pin line's resting text, as the page spells it
  const kt = Ktimeline.create({
    hostEl: host,
    metaEl: document.getElementById("kdMeta"),
    controlsEl: document.getElementById("kdCtl"),
    // the dev page has no panes: it just prints what the pin WOULD send
    onPick: (info) => {
      out.textContent = info
        ? ("pinned point " + info.pid + " (" + info.point.kind + ") · warp "
           + info.warp + " · sass row " + info.i
           + (info.wait == null ? "" : " · wait " + info.wait + " cy"))
        : IDLE;
    },
  });
  function say(text) { out.textContent = text; out.hidden = false; }
  function load(doc) {
    // shown in the same task as the draw, so no frame paints the empty box
    host.hidden = false;
    say(IDLE);
    kt.setData(doc);
  }
  // The latest pick wins: over the demo, however late its reply, and over an older, slower read.
  let picks = 0;
  // the one copy of the demo capture, served beside this page; a widget error in load() is the page's
  // own error, not a failed read, so only the read is caught
  fetch("ktime_demo.json")
    .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .then((doc) => { if (!picks) load(doc); },
          (err) => {
            if (picks) return;
            say("Could not read ktime_demo.json: " + err.message);
          });
  document.getElementById("kdFile").onchange = (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const mine = ++picks;
    const r = new FileReader();
    r.onload = () => {
      if (mine !== picks) return;
      let doc;
      try { doc = JSON.parse(r.result); }
      catch (err) { say(f.name + " is not JSON: " + err.message); return; }
      load(doc);
    };
    r.onerror = () => { if (mine === picks) say("Could not read " + f.name + "."); };
    r.readAsText(f);
  };
  window.addEventListener("resize", () => kt.render());
})();
