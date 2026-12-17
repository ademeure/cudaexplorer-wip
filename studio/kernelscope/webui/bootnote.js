"use strict";
// The page load owns this wait. The note and clock paint together before the rest of the UI boots.
(function () {
  const d = document.documentElement;
  // Per-navigation User Timing entries. No kernel names, network calls or storage.
  const seen = new Set();
  window.KBootMark = name => {
    if (seen.has(name)) return;
    seen.add(name);
    performance.mark?.("cudaexplorer." + name);
  };
  window.KBootMark("head");
  let painted = false;
  const observer = new MutationObserver(() => {
    const note = document.getElementById("ksBootNote");
    if (!note) return;
    if (document.body.classList.contains("ks-booted")) {
      KElapsed.show(note, "", false); observer.disconnect(); return;
    }
    if (!painted) {
      painted = true; KElapsed.show(note, "Loading CUDA Explorer…", true, performance.now());
      d.classList.add("ks-boot-note");
    }
  });
  observer.observe(d, {childList:true, subtree:true, attributes:true, attributeFilter:["class"]});
  [["ks-boot-late", 6000], ["ks-boot-stuck", 10000]].forEach(([name, ms]) => {
    setTimeout(() => d.classList.add(name), ms);
  });
  // The boot's reads have no deadline of their own, so one that never comes back (a dropped connection, a proxy that
  // held it) left the note up for good. A boot still unfinished 25 s after this script ran loads the page once more.
  // The clock starts here, in the head, so a pack that never arrives, which holds up the parser and with it
  // DOMContentLoaded, is covered too. A load that is itself a reload never does, so this cannot loop
  // (docs/LOADING.md).
  setTimeout(() => {
    const how = (window.navigation && navigation.activation && navigation.activation.navigationType)
      || (performance.getEntriesByType("navigation")[0] || {}).type;
    if (!(document.body && document.body.classList.contains("ks-booted")) && how && how !== "reload") location.reload();
  }, 25000);
})();
