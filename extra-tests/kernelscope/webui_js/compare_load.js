"use strict";
// Loads a KernelScope web UI file into this node process with just enough of a page for its pure helpers, and hands
// back its exported object plus the private helpers a test names (added beside the file's own export line).
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const WEBUI = path.resolve(__dirname, "../../../studio/kernelscope/webui");
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

globalThis.window = globalThis.window || { addEventListener() {} };
globalThis.document = globalThis.document || { getElementById: () => null, addEventListener() {}, querySelectorAll: () => [] };
globalThis.KElapsed = { wait: (s) => s };
globalThis.Panes = { esc, lsGet: () => null, lsSet: () => {} };
globalThis.PanesBase = { noteHtml: () => "" };

function load(file, exportName, privates) {
  let code = fs.readFileSync(path.join(WEBUI, file), "utf8");
  const line = `window.${exportName} = {`;
  if (privates && privates.length) {
    assert.ok(code.includes(line), `${file} has no "${line}"`);
    code = code.replace(line, `window.__private_${exportName} = { ${privates.join(", ")} };\n  ${line}`);
  }
  vm.runInThisContext(code, { filename: file });
  return Object.assign({}, window[exportName], window[`__private_${exportName}`] || {});
}

// HTML as a person reads it
const text = (html) => String(html).replace(/<[^>]+>/g, " ").replace(/&middot;/g, "·").replace(/&Delta;/g, "Δ")
  .replace(/\s+/g, " ").trim();

module.exports = { load, esc, text };
