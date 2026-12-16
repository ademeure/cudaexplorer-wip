// pair.html's own script (a file, so the page's CSP runs no inline script).
// The prompt to start an agent with is the agent's guide's own (pairguide.md, "6. Start a session"), read from it so
// the two never differ; the page's own text names where to find it if the read fails.
function promptOf(md) {
  const at = String(md || "").indexOf("\n## 6. Start a session");
  const m = at < 0 ? null : /```text\n([\s\S]*?)\n```/.exec(md.slice(at));
  return m ? m[1] : null;
}
if (typeof module === "object" && module.exports) module.exports = { promptOf };
if (typeof document !== "undefined") {
  const brief = document.getElementById("brief");
  if (brief) fetch("pairguide.md", { cache: "no-store" }).then(r => (r.ok ? r.text() : null))
    // (each paragraph on one line: the guide wraps it for an editor, and the box wraps it again for its width)
    .then((md) => { const t = md && promptOf(md); if (t) brief.textContent = t.replace(/(\S)\n(?=\S)/g, "$1 "); },
          () => {});
}
