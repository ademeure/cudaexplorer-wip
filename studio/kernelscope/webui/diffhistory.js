"use strict";
// History entries name existing source snapshots. The live Source text is a final endpoint when it has changed.
(function () {
  const time = v => Date.parse(v.created_at || "") || 0;
  function forFile(a, path, entries) {
    const main = a.data?.files?.[0]?.path || (a.data?.kernel || "source") + ".cu";
    return entries.filter(e => !e.after || Object.hasOwn(e.after, path) ||
      (!path && Object.hasOwn(e.after, main)) || (path === main && Object.hasOwn(e.after, "")));
  }
  function versions(a, all, working, writes = [], builtAt = Date.now()) {
    const ids = new Set([working, a.look].filter(Boolean));
    const rows = [];
    for (const v of all.filter(v => v?.id && ((v.resources || {}).original_artifact === a.file || ids.has(v.id)))
      .sort((x, y) => time(x) - time(y))) {
      // An inline SASS build saves its compiled source and then the patched cubin as two versions of one text, so
      // the build is one step here, named by whichever of the two the page works on (the patched one by default).
      // a snapshot whose lineage names no parent, or the first one, starts a step of its own
      const parent = v.lineage?.parent_id, prev = rows.at(-1);
      const half = v.lineage?.kind === "inline-sass" && parent != null && prev != null && parent === prev.id;
      if (!half) rows.push(v);
      else if (!ids.has(rows.at(-1).id) || ids.has(v.id)) rows[rows.length - 1] = v;
    }
    // Builds of one kernel share one label, so the version id tells the two sides of a step apart.
    const out = rows.map((v, i) => ({ id: v.id, version: v.id, at: time(v),
      label: v.id.slice(0, 6) + " · " + (v.label || "Version " + (i + 1)) }));
    const built = a.look || working;
    if (!out.some(v => v.id === built)) out.push({ id: "build", build: true, at: builtAt, label: "Last build" });
    for (const w of writes) {
      if (w.before) out.push(
        { id: w.id + "-before", after: w.before, watched: true, at: w.at, label: "Before folder write" });
      if (w.after) out.push(
        { id: w.id, after: w.after, watched: true, at: w.at, label: "Folder write" });
    }
    return out.sort((x, y) => x.at - y.at);
  }
  function runs(a, rows) {
    const name = a.file.replace(/\.json$/, "");
    const out = [];
    const ordered = rows.filter(r => r && (r.artifact === name || r.artifact === a.file) &&
      (r.measured_version_id || r.version_id || r.stack_version))
      .sort((x, y) => time(x) - time(y));
    for (const r of ordered) {
      const entry = { id: r.id, version: r.measured_version_id || r.version_id || r.stack_version };
      if (out.at(-1)?.version === entry.version) out[out.length - 1] = entry;
      else out.push(entry);
    }
    return out.map((r, i) => ({ ...r, label: "Run " + (i + 1) }));
  }
  // Deletions in a past right side have no current line. Current comparisons retain insertion-point navigation.
  function deleted(line, changes) {
    return (changes || []).some(c => c.originalEndLineNumber && !c.modifiedEndLineNumber &&
      line >= c.originalStartLineNumber && line <= c.originalEndLineNumber);
  }
  const api = { forFile, versions, runs, deleted };
  if (typeof module === "object" && module.exports) module.exports = api;
  if (typeof window !== "undefined") window.DiffHistory = api;
})();
