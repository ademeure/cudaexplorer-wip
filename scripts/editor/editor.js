import { language, conf } from "./vendor/monaco/esm/vs/basic-languages/cpp/cpp.js";

const el = (id) => document.getElementById(id);
const say = (message, error = false) => {
  el("status").textContent = message;
  el("status").classList.toggle("error", error);
};
const report = (error) => say(error.message || String(error), true);
const request = (req) => new Promise((resolve, reject) => {
  req.onsuccess = () => resolve(req.result);
  req.onerror = () => reject(req.error);
});
async function openStore() {
  const req = indexedDB.open("cuda-explorer-local", 1);
  req.onupgradeneeded = () => {
    const store = req.result.createObjectStore("files", { keyPath: "name" });
    store.createIndex("updated", "updated");
  };
  return request(req);
}
async function load(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not open " + url);
  return response.text();
}
async function readFile(input) {
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  if (file.size > 4194304) throw new Error("Choose a text file of 4 MiB or less.");
  const bytes = await file.arrayBuffer();
  let text;
  try {
    text = new TextDecoder("utf-8", {fatal: true}).decode(bytes);
  } catch {
    throw new Error(`${file.name} is not UTF-8 text. Save it as UTF-8 and open it again.`);
  }
  if (text.includes("\u0000")) throw new Error("Choose a text source file.");
  return {name: file.name, text};
}

const config = {
  automaticLayout: true, minimap: {enabled: false}, fontSize: 14, lineHeight: 21,
  lineNumbersMinChars: 3, scrollBeyondLastLine: false, padding: {top: 14},
  tabSize: 4, theme: "explorer", wordWrap: "on", wrappingIndent: "none", guides: {indentation: false},
};
let db, monaco, model, editor, diff, base;
let dirty = false, original = "", filename = "", history = [];
let comparing = false, disk = null, documentId = 0;

function syntax(name) {
  if (/\.(cu|cuh|c|cc|cxx|cpp|h|hh|hpp|inl)$/i.test(name)) return "cuda";
  if (/\.sass$/i.test(name)) return "sass";
  if (/\.toml$/i.test(name)) return "toml";
  return "plaintext";
}
function registerLanguages() {
  const cuda = structuredClone(language);
  cuda.tokenizer.root.unshift(
    [/\b__(?:global|device|host|shared|constant|managed|forceinline|noinline|restrict|grid_constant|cluster_dims|launch_bounds)__\b/, "keyword.cuda"],
    [/\b(?:threadIdx|blockIdx|blockDim|gridDim|warpSize)\b/, "variable.cuda"],
    [/\b(?:dim3|(?:u?int|float|double)[1-4]|__half2?|__nv_bfloat162?)\b/, "type.cuda"]
  );
  const plan = {tokenizer: {root: [
    [/#.*$/, "comment"], [/^\s*\[\[?[^\]]+\]\]?/, "type"], [/[\w-]+(?=\s*=)/, "variable"],
    [/"(?:[^"\\]|\\.)*"|'[^']*'/, "string"], [/\b(true|false)\b/, "keyword"],
    [/-?\b(?:0x[\da-fA-F]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/, "number"],
  ]}};
  const grammars = {cuda: SassLang.extendCuda(cuda), sass: SassLang.sassLanguage(), toml: plan};
  for (const [id, grammar] of Object.entries(grammars)) {
    monaco.languages.register({id});
    monaco.languages.setMonarchTokensProvider(id, grammar);
  }
  monaco.languages.setLanguageConfiguration("cuda", conf);
  monaco.languages.setLanguageConfiguration("toml", {comments: {lineComment: "#"}});
  monaco.languages.setLanguageConfiguration("sass", {comments: {lineComment: "//"}});
  const colors = {
    comment: "91a3ba", keyword: "9cc7ff", "keyword.opcode": "8adfc7",
    variable: "a6cfff", "variable.bind": "e1bcff", register: "e1bcff", type: "69d4c8",
    "meta.ctrl": "f0c782", string: "c6dd95", number: "efaf91",
  };
  monaco.editor.defineTheme(config.theme, {
    base: "vs-dark", inherit: true,
    rules: Object.entries(colors).map(([token, foreground]) => ({token, foreground})),
    colors: {
      "editor.background": "#0d1117", "editor.foreground": "#d5dee8",
      "editorLineNumber.foreground": "#677d96", "editor.lineHighlightBorder": "#1e2b3b",
      "diffEditor.insertedLineBackground": "#123e3280", "diffEditor.insertedTextBackground": "#19745399",
      "diffEditor.removedLineBackground": "#561f2880", "diffEditor.removedTextBackground": "#a5344099",
    },
  });
}

function title() {
  const name = el("name").value.trim();
  if (!name || /[\\/]/.test(name) || name === "." || name === "..") throw new Error("Enter a file name without a path.");
  return name;
}
function sync() {
  const name = el("name").value.trim();
  const changed = model.getValue() !== original || name !== filename;
  if (dirty !== changed) {
    dirty = changed;
    if (!comparing && history.length) selectRevision();
    say(dirty ? "Unsaved changes" : "No unsaved changes");
  }
  if (model.getLanguageId() !== syntax(name)) monaco.editor.setModelLanguage(model, syntax(name));
  el("current").textContent = name;
  document.title = (dirty ? "• " : "") + name + " · CUDA Explorer";
}
function countChanges() {
  const count = diff.getLineChanges()?.length;
  el("previous").disabled = el("next").disabled = !count;
  el("changes").textContent = count == null ? "Comparing…" :
    count === 0 ? "No changes" : count === 1 ? "1 change" : count + " changes";
}
function draw() {
  if (!history.length && !disk) comparing = false;
  el("editor").hidden = comparing;
  el("compare").hidden = el("details").hidden = !comparing;
  if (comparing) {
    const index = Number(el("versions").value);
    const source = disk || {name: filename, text: history[index].text};
    el("baseline").textContent = disk ? disk.name : filename + " · v" + (index + 1);
    if (!diff) {
      base = monaco.editor.createModel(source.text, syntax(source.name));
      diff = monaco.editor.createDiffEditor(el("compare"), {
        ...config, originalEditable: false, renderSideBySide: true, renderSideBySideInlineBreakpoint: 800,
        diffWordWrap: "on", ignoreTrimWhitespace: false, enableSplitViewResizing: true,
        originalAriaLabel: "Read only", modifiedAriaLabel: "Working copy", renderMarginRevertIcon: false,
      });
      diff.onDidUpdateDiff(countChanges);
      diff.setModel({original: base, modified: model});
    } else {
      monaco.editor.setModelLanguage(base, syntax(source.name));
      base.setValue(source.text);
    }
    countChanges();
  }
  (comparing ? diff : editor).layout();
  el("diff").setAttribute("aria-pressed", String(comparing));
  el("diff").textContent = comparing ? "Close diff" : "Compare";
  el("diff").disabled = !comparing && !history.length;
  el("versions").disabled = el("restore").disabled = Boolean(disk) || !history.length;
}
function selectRevision() {
  // Compare edits with the saved text, and a newly saved revision with its predecessor.
  el("versions").value = String(Math.max(0, history.length - (dirty ? 1 : 2)));
}
function revisions() {
  const list = el("versions");
  list.replaceChildren();
  const format = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
  history.forEach((rev, i) => list.prepend(new Option("v" + (i+1) + " · " + format.format(rev.time), i)));
  if (history.length) selectRevision();
  else list.add(new Option("No revisions yet"));
  draw();
}
function confirmChange() {
  return !dirty || confirm("Discard your unsaved edits?");
}
function show(name, text, versions = []) {
  if (!confirmChange()) return;
  documentId += 1;
  comparing = false;
  disk = null;
  history = versions;
  el("name").value = filename = name;
  model.setValue(text);
  original = model.getValue();
  sync();
  revisions();
  editor.setPosition({lineNumber: 1, column: 1});
  editor.setScrollTop(0);
  say(history.length ? "Opened revision " + history.length : "Save a revision to compare your edits later.");
}
async function savedFiles() {
  const tx = db.transaction("files");
  const names = (await request(tx.objectStore("files").index("updated").getAllKeys())).reverse();
  el("files").replaceChildren(new Option("Saved files", ""));
  for (const name of names) el("files").add(new Option(name, name));
  return names;
}
async function readSaved(name) {
  const file = await request(db.transaction("files").objectStore("files").get(name));
  if (!file) throw new Error("The saved file is unavailable.");
  show(name, file.history.at(-1).text, file.history);
}
async function save() {
  if (!db) throw new Error("Browser storage is unavailable. Use Download to keep a copy.");
  if (el("save").disabled) return;
  const name = title(), text = model.getValue(), id = documentId;
  el("save").disabled = true;
  try {
    const tx = db.transaction("files", "readwrite"), files = tx.objectStore("files");
    const previous = await request(files.get(name));
    const versions = previous?.history || [];
    const duplicate = versions.at(-1)?.text === text;
    if (!duplicate) {
      const time = Date.now();
      versions.push({time, text});
      await new Promise((resolve, reject) => {
        tx.oncomplete = resolve;
        tx.onabort = () => reject(tx.error || new Error("Revision could not be saved. Download a copy."));
        files.put({name, updated: time, history: versions});
      });
    }
    if (documentId === id && el("name").value.trim() === name) {
      filename = name;
      original = text;
      history = versions;
      sync();
      revisions();
      if (!dirty) say(duplicate ? "This revision is already saved." : "Saved revision " + versions.length + " of " + name);
    }
    await savedFiles();
  } finally {
    el("save").disabled = false;
  }
}
function action(id, fn, event = "click") {
  el(id).addEventListener(event, () => Promise.resolve().then(fn).catch(report));
}
async function init(api) {
  monaco = api;
  registerLanguages();
  model = monaco.editor.createModel("", "cuda");
  editor = monaco.editor.create(el("editor"), {...config, model});
  model.onDidChangeContent(sync);
  el("name").addEventListener("input", sync);
  const demos = JSON.parse(await load("/examples"));
  for (const [title, names] of demos) {
    const group = document.createElement("optgroup");
    group.label = title;
    for (const name of names) group.append(new Option(name, name));
    el("examples").append(group);
  }
  const example = async (name) => show(name, await load("/examples/" + encodeURIComponent(name)));
  let newest;
  try { db = await openStore(); [newest] = await savedFiles(); }
  catch { db = null; }
  if (newest) await readSaved(newest);
  else await example("saxpy_fma.cu");
  if (!db) {
    el("save").disabled = el("files").disabled = true;
    say("Browser storage is unavailable. Use Download to keep a copy.", true);
  }
  action("save", save);
  action("examples", () => {
    const name = el("examples").value;
    el("examples").value = "";
    if (name) return example(name);
  }, "change");
  action("files", () => {
    const name = el("files").value;
    el("files").value = "";
    if (name) return readSaved(name);
  }, "change");
  action("open", () => el("file").click());
  action("file", async () => {
    const file = await readFile(el("file"));
    if (file) show(file.name, file.text);
  }, "change");
  action("new", () => show("kernel.cu", ""));
  action("browse", () => el("other").click());
  action("other", async () => {
    const file = await readFile(el("other"));
    if (!file) return;
    disk = file;
    comparing = true;
    draw();
  }, "change");
  action("previous", () => diff.goToDiff("previous"));
  action("next", () => diff.goToDiff("next"));
  action("diff", () => { disk = null; comparing = !comparing; draw(); });
  action("versions", () => { comparing = true; draw(); }, "change");
  action("restore", () => {
    if (!confirmChange()) return;
    model.setValue(history[Number(el("versions").value)].text);
    comparing = false;
    draw();
    say("Restored to the editor. Save a new revision to keep it.");
  });
  action("download", () => {
    const link = document.createElement("a");
    link.download = title();
    link.href = URL.createObjectURL(new Blob([model.getValue()], {type: "text/plain;charset=utf-8"}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    say("Downloaded " + link.download);
  });
  document.body.dataset.ready = "true";
  window.addEventListener("beforeunload", (event) => {
    if (dirty) { event.preventDefault(); event.returnValue = true; }
  });
  window.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      save().catch(report);
    }
  }, true);
}
window.require.config({ paths: {vs: "vendor/monaco/vs"} });
window.require(["vs/editor/editor.main"], () => init(window.monaco).catch(report), report);
