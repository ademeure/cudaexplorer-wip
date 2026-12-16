"use strict";
// bootreads.js — window.KBootReads: the boot's two catalog reads (app.js main: the kernel list, data/index.json, and
// the subjects, /api/subjects), asked for as soon as the page's nets are in place, so that the serve answers them while
// the rest of the page's scripts load and run. On a cold open that is about 400 ms in which the boot had asked for
// nothing (docs/LOADING.md "The boot sequence").
// index.html loads it after kssession.js (the person stamp on an API read, and the reload at a refused page),
// kboxlink.js (a link's secret wiped before the page sends anything), readshare.js, knet.js, and the visitor preview's
// and the waiting line's nets (preview.js, line.js), so each read goes out through them as the boot's own reads did.
// The nets that come later (buildprofile.js, signout.js) do not see these two reads; the boot's next read meets them.
// The boot takes each reply once (take). A failed or refused kernel list is asked again (app.js readKernelCatalog); a
// failed subjects read is final, as the boot's one read of it always was.
(function () {
  const reads = {
    index: fetch("data/index.json", { cache: "no-store" }),
    subjects: fetch("api/subjects?loading_ok=1"),
  };
  for (const p of Object.values(reads)) p.catch(() => {});      // a read nobody takes never reports a rejection
  window.KBootReads = {
    take(name) {
      const p = reads[name] || null;
      delete reads[name];
      return p;
    },
  };
})();
