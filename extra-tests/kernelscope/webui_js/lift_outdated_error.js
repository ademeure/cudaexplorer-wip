"use strict";
// An undo that puts back the text a kernel's last build compiled lifts that build's compile error (liveedit.js
// liftOutdatedError). It once cleared the nvcc markers of every cached model, another kernel's
// current error included, and it cleared any failed status line, a newer one ("GPU unavailable") included.
// The real functions are taken from the page's files and run against stand-ins for Monaco and the status line.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");

function fn(file, name) {
  const text = fs.readFileSync(path.join(WEBUI, file), "utf8");
  const at = text.indexOf("function " + name + "(");
  assert.ok(at >= 0, name + " is in " + file);
  let depth = 0;
  for (let i = text.indexOf("{", at); i < text.length; i++) {
    if (text[i] === "{") depth++;
    else if (text[i] === "}" && --depth === 0) return text.slice(at, i + 1);
  }
  throw new Error("unbalanced " + name);
}

function page() {
  const marks = { "a.json::a.cu": ["A's old error"], "b.json::b.cu": ["B's current error"] };
  const models = new Map(Object.keys(marks).map((k) => [k, { key: k, getLineCount: () => 9, getLineMaxColumn: () => 9 }]));
  const ctx = {
    ready: true, MODELS: models, marks, resets: 0, tasks: [],
    MO: { editor: { setModelMarkers: (m, owner, ms) => { marks[m.key] = ms; } }, MarkerSeverity: {} },
    S: { DOC: { file: "a.json", compileError: { kind: "compile" }, compileErrorSource: {}, statusKind: "bad" } },
    T: { outcomeStaleWhy: () => "the text moved" },
    queueMicrotask: (f) => ctx.tasks.push(f),
    _statusChildren: () => ({ el: { className: "" }, head: {} }),
    document: { activeElement: null, dispatchEvent: () => {} },
    CustomEvent: function () {},
  };
  ctx.resetStatusToCurrent = () => { ctx.resets++; };
  vm.createContext(ctx);
  for (const [file, name] of [["srcview.js", "setMarkers"], ["livestatus.js", "setCompileErr"],
                              ["livestatus.js", "setStatusHead"], ["liveedit.js", "liftOutdatedError"]])
    vm.runInContext(fn(file, name), ctx);
  // the page's SrcView: clearMarkersOf where srcview.js has it
  const has = fs.readFileSync(path.join(WEBUI, "srcview.js"), "utf8").includes("function clearMarkersOf(");
  if (has) vm.runInContext(fn("srcview.js", "clearMarkersOf"), ctx);
  vm.runInContext("var SrcView = { setMarkers" + (has ? ", clearMarkersOf" : "") + " };", ctx);
  return ctx;
}

// C1: lifting A's error leaves B's markers alone
{
  const ctx = page();
  vm.runInContext("setStatusHead('A failed', 'bad'); setCompileErr({ kind: 'compile' }, {});", ctx);
  ctx.tasks.splice(0).forEach((f) => f());
  vm.runInContext("liftOutdatedError()", ctx);
  assert.strictEqual(JSON.stringify(ctx.marks["a.json::a.cu"]), "[]");
  assert.strictEqual(JSON.stringify(ctx.marks["b.json::b.cu"]), JSON.stringify(["B's current error"]));
  assert.strictEqual(ctx.resets, 1);                     // the error's own status line goes with it
}
// C2: a newer failure's status line, set in a later task, stays
{
  const ctx = page();
  vm.runInContext("setCompileErr({ kind: 'compile' }, {}); setStatusHead('A failed', 'bad');", ctx);  // either order
  ctx.tasks.splice(0).forEach((f) => f());
  vm.runInContext("setStatusHead('GPU unavailable', 'bad'); S.DOC.statusKind = 'bad'; liftOutdatedError()", ctx);
  assert.strictEqual(ctx.S.DOC.compileError, null);
  assert.strictEqual(ctx.resets, 0);
}
console.log("ok");
