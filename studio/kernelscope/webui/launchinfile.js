"use strict";
// The Plan tab's in-file plan (docs/PLAN_DEFINES.md §3), drawn from the plan read's `infile`: the plan the
// kernel's #plan blocks give it together (`state`), one row per key, each marked with the layer it comes from.
// That is the kernel's own block, a block above it that it sits on (`inherited`, named by its file and line),
// or the plan file, whose value wins the key (`overridden`). A launch or judging key of a block above that does
// not pass down (`left_out`, when the read names them) gets a muted row of its own below, so a key that was
// dropped is never a surprise, and an inherited SASS define that is also the kernel's own dim (`name_clash`) is
// said in one line under the table. A Python plan file (`python_plan`) runs on top of all of them, and the read never
// runs it to see which keys it sets, so the panel says so in one sentence.
// Free of the DOM and of pane state: launchpaint.js draws it, and node requires it.
const LaunchInfile = (function () {
  const { esc } = typeof LaunchRules === "object" ? LaunchRules : require("./launchrules.js");
  const isTable = (v) => !!v && typeof v === "object" && !Array.isArray(v);

  // A key as the plan's TOML writes it, bare when it can be and else a quoted string, spelled exactly as the
  // serve's plan_render._toml_key spells it. A key's name is its path in that spelling joined by dots (the serve's
  // plan_infile_layer.key_name), so `o` under [args] is args.o and a top-level "args.o" keeps its quotes, and the
  // two never meet in `inherited`, `overridden` or `value_text`.
  const TOML_ESCAPES = { '"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t" };
  const keyText = (k) => /^[A-Za-z0-9_-]+$/.test(k) ? k : '"' + k.replace(/["\\\u0000-\u001f\u007f]/g, (c) =>
    TOML_ESCAPES[c] || "\\u" + c.charCodeAt(0).toString(16).toUpperCase().padStart(4, "0")) + '"';
  const keyName = (...path) => path.map(keyText).join(".");
  // A value is printed as the serve spells it (`value_text`, made from the parsed TOML), so the page never formats a
  // number itself: numbers are decimal, a TOML hex value shows as its decimal value, and an integer above 2^53, a
  // float such as 1.0 or a nan shows exactly as the run reads it.

  // A build's own defines (the Compile settings, a request's `defines`) go on top of the plan's, name by name
  // (docs/PLAN_DEFINES.md §3, the merge rule), and the plan read does not know them.
  const DEFINES_NOTE = "The build's own defines (Compile settings, or a request's defines) override the [defines] " +
    "keys above, name by name.";
  const PYTHON_NOTE = "A Python plan file runs on top of these keys and may change any of them.";
  const LEFT_OUT_NOTE = "A block above passes down only defines and plain settings. A kernel's launch and judging " +
    "keys come only from its own block or its plan file, so the keys marked not taken do not reach it.";
  const PLAN_FILE_TIP = "The plan file sets this key, and its value wins over the block's.";
  // An inherited [sass_defines] name that is also the kernel's own dim (`name_clash`, the serve's
  // plan_eval.clash_rows) is said in one line, in the serve's words when it gives them.
  function clashLine(infile) {
    const clashes = Array.isArray(infile.name_clash) ? infile.name_clash : [];
    return clashes.map((c) => c.words || `${c.key} is this kernel's own dim (${c.own}), so it stays a dim; the ` +
      `[sass_defines] ${c.key} of the #plan block at ${c.file} line ${c.line} only gives #${c.key} rows their value`)
      .join("; ");
  }

  // The rows of `infile.state` in TOML's order (top-level keys, then each table's keys under its heading), and then
  // the keys `left_out` names: [{section}] for a table's heading, and {key, path, text, layer, file, line} for a
  // key, where `path` is its name (keyName: "block", "args.o"), `text` its value as the serve spells it, `layer` is
  // "own", "inherited", "plan file" or "not taken", and `file` and `line` are the block an inherited or a left-out
  // key comes from. A left-out key's `key` is its whole name, because it sits under no heading of this plan.
  function rows(infile) {
    const state = infile && isTable(infile.state) ? infile.state : {};
    const inherited = new Map((infile && infile.inherited || []).map((i) => [i.key, i]));
    const overridden = new Set(infile && infile.overridden || []);
    const texts = infile && infile.value_text || {};
    const row = (key, path) => {
      const from = inherited.get(path);
      const layer = overridden.has(path) ? "plan file" : from ? "inherited" : "own";
      return Object.assign({ key, path, text: texts[path] ?? "", layer },
                           layer === "inherited" ? { file: from.file, line: from.line } : {});
    };
    const keys = Object.keys(state);
    const out = keys.filter((k) => !isTable(state[k])).map((k) => row(k, keyName(k)));
    for (const t of keys.filter((k) => isTable(state[k]))) {
      out.push({ section: t });
      for (const k of Object.keys(state[t])) out.push(row(k, keyName(t, k)));
    }
    for (const i of Array.isArray(infile && infile.left_out) ? infile.left_out : []) {
      const path = Array.isArray(i.key) ? keyName(...i.key) : String(i.key);
      out.push({ key: path, path, text: "", layer: "not taken", file: i.file, line: i.line });
    }
    return out;
  }

  function layerWords(r) {
    if (r.layer === "inherited" || r.layer === "not taken") return r.layer + " · " + r.file + " line " + r.line;
    return r.layer === "plan file" ? "plan file" : "own block";
  }

  function summaryText(infile) {
    return "In-file plan (#plan block at " + infile.file + " line " + infile.open_line + ")";
  }
  function rowHtml(r) {
    if (r.section != null) return `<tr class="lx-isect"><td colspan="3">[${esc(keyText(r.section))}]</td></tr>`;
    const key = r.layer === "not taken" ? r.key : keyText(r.key);
    return `<tr data-key="${esc(r.path)}" data-layer="${esc(r.layer)}">` +
      `<td class="lx-ik">${esc(key)}</td><td class="lx-iv">${esc(r.text)}</td>` +
      `<td class="lx-il"${r.layer === "plan file" ? ` title="${esc(PLAN_FILE_TIP)}" data-tip="help"` : ""}>` +
      `${esc(layerWords(r))}</td></tr>`;
  }
  function bodyHtml(infile) {
    // A stack that does not parse has no state: its text, and its runs refuse in their own words.
    if (!isTable(infile.state)) return `<pre class="lx-infile-text">${esc(infile.text)}</pre>`;
    const all = rows(infile);
    // the notes go under the table, so they wrap at the panel's width and never widen a column
    const notes = [isTable(infile.state.defines) && DEFINES_NOTE, infile.python_plan && PYTHON_NOTE,
                   all.some((r) => r.layer === "not taken") && LEFT_OUT_NOTE, clashLine(infile)].filter(Boolean);
    return `<div class="lx-infile-keys"><table><tbody>${all.map(rowHtml).join("")}</tbody></table></div>` +
      notes.map((n) => `<div class="lx-infile-note">${esc(n)}</div>`).join("");
  }
  // The panel's summary and body, or "" when the kernel has no block.
  function html(infile) {
    if (!infile || !infile.file) return "";
    return `<summary>${esc(summaryText(infile))}</summary>` + bodyHtml(infile);
  }

  const api = { html, rows };
  if (typeof module === "object" && module.exports) module.exports = api;
  return api;
})();
