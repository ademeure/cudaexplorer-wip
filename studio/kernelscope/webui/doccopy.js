// The copy buttons of the pages of documentation (pair.html, dsl.html; a file, so their CSP runs no inline script).
// button.copy[data-copy=ID] copies that element's text: through the clipboard where the browser allows it, else the text
// is selected for Ctrl/⌘C.
document.addEventListener("click", (ev) => {
  const b = ev.target.closest && ev.target.closest("button.copy");
  if (!b) return;
  const el = document.getElementById(b.dataset.copy);
  const done = (word) => { b.textContent = word; setTimeout(() => { b.textContent = "copy"; }, 1600); };
  const select = () => { const r = document.createRange(); r.selectNodeContents(el);
    const s = getSelection(); s.removeAllRanges(); s.addRange(r); done("press Ctrl/⌘C"); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(el.textContent).then(() => done("copied"), select);
  else select();
});
