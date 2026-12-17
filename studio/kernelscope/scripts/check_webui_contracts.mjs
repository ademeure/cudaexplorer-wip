#!/usr/bin/env node
// Single-process zero-dep WebUI & viewer JS contract checker. Run it as `node --experimental-vm-modules`, which
// parses the ES module files with V8's own module parser (vm.SourceTextModule).
// Runs: (1) V8 syntax check across all webui/*.js and sass-isa/viewer/{,app/,atlas/}*.js, symlinks included,
// (2) classic-script top-level const/let/class collision check in index.html script order,
// (3) window.<NS> export & cross-file <NS>.<method> check + WEBUI_PARTS parity with index.html,
// (4) JSDoc @param arity & name check against annotated function signatures.

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const KS_ROOT = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(KS_ROOT, "..", "..");
const WEBUI_DIR = path.join(KS_ROOT, "webui");
const VIEWER_DIR = path.join(REPO_ROOT, "sass-isa", "viewer");
const KSHELPERS_PATH = path.join(KS_ROOT, "tests", "kshelpers.py");

// A symlinked script (webui/monaco_loader.js points into vendor/) is served like any other, so it is listed too.
function listJsFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true })
    .filter((d) => (d.isFile() || d.isSymbolicLink()) && d.name.endsWith(".js"))
    .map((d) => path.join(dir, d.name))
    .sort();
}

function collectTargetScripts() {
  return [
    ...listJsFiles(WEBUI_DIR),
    ...listJsFiles(VIEWER_DIR),
    ...listJsFiles(path.join(VIEWER_DIR, "app")),
    ...listJsFiles(path.join(VIEWER_DIR, "atlas")),
  ];
}

function isEsmSyntaxError(err, code) {
  if (!(err instanceof SyntaxError)) return false;
  const msg = String(err.message || "");
  if (msg.includes("import statement outside a module") ||
      msg.includes("Unexpected token 'export'") ||
      msg.includes("Cannot use 'import.meta' outside a module")) {
    return true;
  }
  return /^\s*(?:import|export)\b/m.test(code);
}

// Parses each file as V8 would load it: as a classic script, or, when that fails on a file with import or export
// lines, as an ES module (vm.SourceTextModule compiles it without linking). The text parsed is always the file's own.
function checkSyntax(files) {
  const failures = [];
  let esmCount = 0;
  for (const file of files) {
    const code = fs.readFileSync(file, "utf8");
    try {
      new vm.Script(code, { filename: file });
    } catch (err) {
      if (isEsmSyntaxError(err, code)) {
        esmCount++;
        try {
          new vm.SourceTextModule(code, { identifier: file });
        } catch (esmErr) {
          failures.push(`Syntax error in ESM ${path.relative(REPO_ROOT, file)}: ${esmErr.message}`);
        }
      } else {
        failures.push(`Syntax error in ${path.relative(REPO_ROOT, file)}: ${err.message}`);
      }
    }
  }
  return { failures, esmCount };
}

function parseClassicScripts(htmlPath) {
  const html = fs.readFileSync(htmlPath, "utf8");
  const scripts = [];
  const re = /<script\b([^>]*)>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    const attrs = m[1];
    if (/\btype\s*=\s*["']module["']/i.test(attrs)) continue;
    const srcM = /\bsrc\s*=\s*["']([^"']+)["']/i.exec(attrs);
    if (!srcM) continue;
    const raw = srcM[1].split("?")[0].split("#")[0];
    if (/^https?:\/\//i.test(raw)) continue;
    scripts.push(raw);
  }
  return scripts;
}

// A slash starts a regex literal where an operand is expected: at the start, after an operator or an opening
// bracket, or after a keyword such as return or typeof. After a name, a number, a literal, `)` or `]` it divides.
const REGEX_AFTER_PUNCT = new Set([..."(,=:[!&|?{};+-*%<>~^"]);
const REGEX_AFTER_WORD = new Set(["return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "throw",
  "case", "do", "else", "yield", "await"]);
const WORD = /[\w$]+/y;

// Masks comments, strings, template literals, regex literals and nested delimiters with spaces, keeping newlines
// and the code at depth zero.
function extractDepthZero(code) {
  const n = code.length;
  let out = "";
  let i = 0;
  let depth = 0;           // open (, [ and { together
  let prev = "";           // the last token: a punctuation character, a word, or "v" for a literal
  const holes = [];        // the depth outside each open `${` of a template literal
  const mask = (text) => { out += text.replace(/[^\n]/g, " "); };
  // Template text from i to its closing backtick, or to its next `${`, whose code runs one level deeper.
  const templateText = () => {
    while (i < n) {
      const c = code[i];
      if (c === "\\") { mask(code.slice(i, i + 2)); i += 2; continue; }
      if (c === "`") { mask(c); i++; prev = "v"; return; }
      if (c === "$" && code[i + 1] === "{") { mask("${"); i += 2; holes.push(depth); depth++; prev = "{"; return; }
      mask(c); i++;
    }
  };
  while (i < n) {
    const ch = code[i];
    const next = code[i + 1];
    if (ch === "/" && next === "/") {
      const end = code.indexOf("\n", i);
      const stop = end < 0 ? n : end;
      mask(code.slice(i, stop)); i = stop;
      continue;
    }
    if (ch === "/" && next === "*") {
      const end = code.indexOf("*/", i + 2);
      const stop = end < 0 ? n : end + 2;
      mask(code.slice(i, stop)); i = stop;
      continue;
    }
    if (ch === "'" || ch === '"') {
      let j = i + 1;
      while (j < n && code[j] !== ch && code[j] !== "\n") j += code[j] === "\\" ? 2 : 1;
      j = Math.min(n, j + 1);
      mask(code.slice(i, j)); i = j; prev = "v";
      continue;
    }
    if (ch === "`") { mask(ch); i++; templateText(); continue; }
    if (ch === "/" && (prev === "" || REGEX_AFTER_PUNCT.has(prev) || REGEX_AFTER_WORD.has(prev))) {
      // a regex ends at the first unescaped slash outside a character class, on its own line
      let j = i + 1, inClass = false;
      while (j < n && code[j] !== "\n") {
        const c = code[j];
        if (c === "\\") { j += 2; continue; }
        if (c === "/" && !inClass) break;
        if (c === "[") inClass = true;
        else if (c === "]") inClass = false;
        j++;
      }
      if (j < n && code[j] === "/") {
        j++;
        while (j < n && /[A-Za-z]/.test(code[j])) j++;
        mask(code.slice(i, j)); i = j; prev = "v";
        continue;
      }
      // no closing slash on this line, so it divides
    }
    if (ch === "{" || ch === "(" || ch === "[") { depth++; out += " "; i++; prev = ch; continue; }
    if (ch === "}" && holes.length && holes[holes.length - 1] === depth - 1) {
      holes.pop(); depth--; out += " "; i++; templateText();
      continue;
    }
    if (ch === "}" || ch === ")" || ch === "]") { depth = Math.max(0, depth - 1); out += " "; i++; prev = ch; continue; }
    WORD.lastIndex = i;
    const word = WORD.exec(code);
    if (word) {
      const w = word[0];
      out += depth === 0 ? w : " ".repeat(w.length);
      i += w.length;
      prev = /^\d/.test(w) ? "v" : w;
      continue;
    }
    out += depth === 0 || ch === "\n" ? ch : " ";
    i++;
    if (!/\s/.test(ch)) prev = ch;
  }
  return out;
}

function findTopLevelLexicalDecls(code) {
  const flat = extractDepthZero(code);
  const decls = [];
  const stmtRe = /(?:^|[;\n])\s*(const|let|class)\s+([A-Za-z_$][\w$]*)(?:\s*=\s*[^;\n]*(?:,\s*([A-Za-z_$][\w$]*)\s*=[^;\n]*)*)?/g;
  const lines = flat.split("\n");
  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const line = lines[lineIdx];
    const m = /^\s*(const|let|class)\s+(.+?)\s*(?:;|$)/.exec(line);
    if (!m) continue;
    const kind = m[1];
    if (kind === "class") {
      const cm = /^([A-Za-z_$][\w$]*)/.exec(m[2]);
      if (cm) decls.push({ name: cm[1], kind, line: lineIdx + 1 });
      continue;
    }
    for (const part of m[2].split(",")) {
      const vm2 = /^\s*([A-Za-z_$][\w$]*)\b/.exec(part);
      if (vm2) decls.push({ name: vm2[1], kind, line: lineIdx + 1 });
    }
  }
  void stmtRe;
  return decls;
}

function checkClassicTopLevelCollisions(htmlPath, baseDir) {
  const scripts = parseClassicScripts(htmlPath);
  const seen = new Map();
  const failures = [];
  for (const rel of scripts) {
    const full = path.join(baseDir, rel);
    if (!fs.existsSync(full)) continue;
    const code = fs.readFileSync(full, "utf8");
    for (const d of findTopLevelLexicalDecls(code)) {
      if (seen.has(d.name)) {
        const prev = seen.get(d.name);
        failures.push(
          `Top-level ${d.kind} '${d.name}' in ${rel}:${d.line} collides with ${prev.kind} in ${prev.rel}:${prev.line} (${path.relative(REPO_ROOT, htmlPath)})`
        );
      } else {
        seen.set(d.name, { rel, kind: d.kind, line: d.line });
      }
    }
  }
  return { failures, scriptCount: scripts.length };
}

// The test suite's WEBUI_PARTS; a checkout without the suite has none to check.
function parseWebuiParts(kshelpersPath) {
  if (!fs.existsSync(kshelpersPath)) return {};
  const src = fs.readFileSync(kshelpersPath, "utf8");
  const m = /WEBUI_PARTS\s*=\s*\{([\s\S]*?)\n\}/.exec(src);
  if (!m) return {};
  const parts = {};
  const entryRe = /"([^"]+)"\s*:\s*\(([\s\S]*?)\)/g;
  let em;
  while ((em = entryRe.exec(m[1])) !== null) {
    const items = [];
    const strRe = /"([^"]+)"/g;
    let sm;
    while ((sm = strRe.exec(em[2])) !== null) items.push(sm[1]);
    parts[em[1]] = items;
  }
  return parts;
}

function checkWebuiPartsParity(webuiHtmlPath, kshelpersPath) {
  const scripts = parseClassicScripts(webuiHtmlPath);
  const partsMap = parseWebuiParts(kshelpersPath);
  const failures = [];
  for (const [entry, parts] of Object.entries(partsMap)) {
    const indices = parts.map((p) => scripts.indexOf(p));
    const missing = parts.filter((_, i) => indices[i] < 0);
    if (missing.length) {
      failures.push(`WEBUI_PARTS['${entry}'] part(s) ${JSON.stringify(missing)} missing from webui/index.html`);
      continue;
    }
    for (let i = 1; i < indices.length; i++) {
      if (indices[i] <= indices[i - 1]) {
        failures.push(
          `WEBUI_PARTS['${entry}'] order ${JSON.stringify(parts)} disagrees with webui/index.html (${parts[i - 1]}@${indices[i - 1]} vs ${parts[i]}@${indices[i]})`
        );
      }
    }
  }
  return { failures, entryCount: Object.keys(partsMap).length };
}

function extractBalancedObjectKeys(src, braceIdx) {
  const keys = new Set();
  let i = braceIdx + 1;
  let depth = 1;
  const n = src.length;
  let expectKey = true;
  while (i < n && depth > 0) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") { while (i < n && src[i] !== "\n") i++; continue; }
    if (ch === "/" && src[i + 1] === "*") {
      i += 2;
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch; i++;
      while (i < n) {
        if (src[i] === "\\") { i += 2; continue; }
        if (src[i] === q) { i++; break; }
        i++;
      }
      expectKey = false;
      continue;
    }
    if (ch === "{" || ch === "(" || ch === "[") { depth++; i++; expectKey = false; continue; }
    if (ch === "}" || ch === ")" || ch === "]") {
      depth--; i++;
      if (depth === 1) expectKey = false;
      continue;
    }
    if (depth === 1) {
      if (ch === ",") { expectKey = true; i++; continue; }
      if (expectKey && /[A-Za-z_$]/.test(ch)) {
        const rest = src.slice(i);
        const km = /^([A-Za-z_$][\w$]*)\s*(?::|,|\}|\/)/.exec(rest);
        if (km) {
          keys.add(km[1]);
          i += km[1].length;
          expectKey = false;
          continue;
        }
      }
      if (!/\s/.test(ch)) expectKey = false;
    }
    i++;
  }
  return keys;
}

const WAVE2_NAMESPACES = [
  "H5View", "H5ViewList", "H5ViewH5Web", "H5ViewDiff",
  "SassPipe", "SassPipeApi", "SassPipePlay", "SassPipePanel",
  "ProjectPane", "ProjectEntries", "ProjectFlow", "ProjectBuild",
  "SassEdit", "SassEditKtime", "SassEditSassTrace", "SassEditPress",
];

function checkWindowNamespaces(webuiDir) {
  const files = listJsFiles(webuiDir);
  const exportsByNs = new Map();
  const sources = new Map();

  for (const file of files) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.basename(file);
    sources.set(rel, src);

    // Match window.<NS> = { ... }
    const objRe = /\b(?:window|globalThis)\.([A-Z][A-Za-z0-9_]*)\s*=\s*\{/g;
    let m;
    while ((m = objRe.exec(src)) !== null) {
      const ns = m[1];
      const braceIdx = m.index + m[0].length - 1;
      const keys = extractBalancedObjectKeys(src, braceIdx);
      if (!exportsByNs.has(ns)) exportsByNs.set(ns, { file: rel, members: new Set() });
      const rec = exportsByNs.get(ns);
      for (const k of keys) rec.members.add(k);
    }

    // Match Object.assign(window.<NS>, { ... })
    const assignRe = /\bObject\.assign\(\s*(?:window|globalThis)\.([A-Z][A-Za-z0-9_]*)\s*,\s*\{/g;
    while ((m = assignRe.exec(src)) !== null) {
      const ns = m[1];
      const braceIdx = m.index + m[0].length - 1;
      if (!exportsByNs.has(ns)) continue;
      for (const k of extractBalancedObjectKeys(src, braceIdx)) {
        exportsByNs.get(ns).members.add(k);
      }
    }

    // Match window.<NS>.<prop> = ...
    const propRe = /\b(?:window|globalThis)\.([A-Z][A-Za-z0-9_]*)\.([A-Za-z_$][\w$]*)\s*=/g;
    while ((m = propRe.exec(src)) !== null) {
      const [, ns, prop] = m;
      if (exportsByNs.has(ns)) exportsByNs.get(ns).members.add(prop);
    }
  }

  const failures = [];
  for (const ns of WAVE2_NAMESPACES) {
    if (!exportsByNs.has(ns)) {
      failures.push(`Expected Wave 2 namespace window.${ns} export is missing in webui/*.js`);
    }
  }

  // Verify cross-file <NS>.<member> calls/accesses against exported members of Wave 2 namespaces.
  const wave2Set = new Set(WAVE2_NAMESPACES);
  const protoBuiltins = new Set(["bind", "call", "apply", "toString", "valueOf", "hasOwnProperty"]);
  for (const [rel, src] of sources) {
    // Strip comments and string literals before scanning <NS>.<member> references.
    const clean = src
      .replace(/\/\*[\s\S]*?\*\//g, (s) => s.replace(/[^\n]/g, " "))
      .replace(/\/\/[^\n]*/g, "")
      .replace(/(["'])(?:\\.|(?!\1)[^\\\n])*\1/g, '""');
    for (const ns of wave2Set) {
      const rec = exportsByNs.get(ns);
      if (!rec) continue;
      const callRe = new RegExp(`\\b${ns}\\s*\\.\\s*([A-Za-z_$][\\w$]*)\\s*\\(`, "g");
      let cm;
      while ((cm = callRe.exec(clean)) !== null) {
        const member = cm[1];
        if (protoBuiltins.has(member)) continue;
        if (!rec.members.has(member)) {
          failures.push(
            `${rel} calls ${ns}.${member}() which is not exported by ${rec.file}`
          );
        }
      }
    }
  }

  return { failures, namespaceCount: exportsByNs.size };
}

function parseParamNames(paramList) {
  const params = [];
  let cur = "";
  let depth = 0;
  let inStr = null;
  for (let i = 0; i < paramList.length; i++) {
    const ch = paramList[i];
    if (inStr) {
      if (ch === "\\") { i++; continue; }
      if (ch === inStr) inStr = null;
      cur += ch;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") { inStr = ch; cur += ch; continue; }
    if (ch === "(" || ch === "[" || ch === "{") { depth++; cur += ch; continue; }
    if (ch === ")" || ch === "]" || ch === "}") { depth--; cur += ch; continue; }
    if (ch === "," && depth === 0) {
      params.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) params.push(cur.trim());
  return params.map((p) => {
    const stripped = p.replace(/^\.\.\./, "").split("=")[0].trim();
    if (stripped.startsWith("{") || stripped.startsWith("[")) return "<destructured>";
    const nm = /^([A-Za-z_$][\w$]*)/.exec(stripped);
    return nm ? nm[1] : stripped;
  });
}

function extractClosingParen(src, openIdx) {
  let depth = 1;
  let i = openIdx + 1;
  let inStr = null;
  while (i < src.length && depth > 0) {
    const ch = src[i];
    if (inStr) {
      if (ch === "\\") { i += 2; continue; }
      if (ch === inStr) inStr = null;
      i++;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") { inStr = ch; i++; continue; }
    if (ch === "(") depth++;
    else if (ch === ")") depth--;
    i++;
  }
  return depth === 0 ? src.slice(openIdx + 1, i - 1) : null;
}

function parseJsdocParamNames(doc) {
  const docParams = [];
  const lines = doc.split("\n");
  for (const rawLine of lines) {
    const line = rawLine.replace(/^\s*\*\s?/, "").trim();
    if (!line.startsWith("@param")) continue;
    let rest = line.slice("@param".length).trim();
    if (rest.startsWith("{")) {
      let depth = 0, i = 0;
      for (; i < rest.length; i++) {
        if (rest[i] === "{") depth++;
        else if (rest[i] === "}" && --depth === 0) { i++; break; }
      }
      rest = rest.slice(i).trim();
    }
    const nm = /^(\[?[A-Za-z_$][\w$.]*(?:=[^\]]*)?\]?)/.exec(rest);
    if (!nm) continue;
    const name = nm[1].replace(/^\[|\]$/g, "").split("=")[0].trim();
    if (name.includes(".")) continue;
    docParams.push(name);
  }
  return docParams;
}

function checkJsdocParams(files) {
  const failures = [];
  let checked = 0;
  const docRe = /\/\*\*([\s\S]*?)\*\/[ \t]*\n[ \t]*((?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?\(|([A-Za-z_$][\w$]*)\s*:\s*(?:async\s+)?function\s*\()/g;
  for (const file of files) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(REPO_ROOT, file);
    let m;
    while ((m = docRe.exec(src)) !== null) {
      const doc = m[1];
      if (!/@param\b/.test(doc)) continue;
      const fnName = m[3] || m[4] || m[5] || "<anonymous>";
      const openIdx = src.indexOf("(", m.index + m[0].length - 1);
      const paramList = extractClosingParen(src, openIdx);
      if (paramList === null) continue;
      const fnParams = parseParamNames(paramList);
      const docParams = parseJsdocParamNames(doc);
      checked++;
      if (docParams.length !== fnParams.length) {
        failures.push(
          `JSDoc @param arity mismatch on ${fnName} in ${rel}: ${docParams.length} @param (${docParams.join(", ")}) vs ${fnParams.length} JS params (${fnParams.join(", ")})`
        );
        continue;
      }
      for (let i = 0; i < docParams.length; i++) {
        if (fnParams[i] !== "<destructured>" && docParams[i] !== fnParams[i]) {
          failures.push(
            `JSDoc @param name mismatch on ${fnName} param #${i + 1} in ${rel}: @param '${docParams[i]}' vs JS '${fnParams[i]}'`
          );
        }
      }
    }
  }
  return { failures, checked };
}

function main() {
  if (typeof vm.SourceTextModule !== "function") {
    console.error("WebUI contract check needs node --experimental-vm-modules, which parses the ES module files.");
    process.exit(2);
  }
  const t0 = performance.now();
  const scripts = collectTargetScripts();
  const syntax = checkSyntax(scripts);
  const webuiCollisions = checkClassicTopLevelCollisions(path.join(WEBUI_DIR, "index.html"), WEBUI_DIR);
  const viewerCollisions = checkClassicTopLevelCollisions(path.join(VIEWER_DIR, "index.html"), VIEWER_DIR);
  const parity = checkWebuiPartsParity(path.join(WEBUI_DIR, "index.html"), KSHELPERS_PATH);
  const namespaces = checkWindowNamespaces(WEBUI_DIR);
  const jsdoc = checkJsdocParams(scripts);

  const failures = [
    ...syntax.failures,
    ...webuiCollisions.failures,
    ...viewerCollisions.failures,
    ...parity.failures,
    ...namespaces.failures,
    ...jsdoc.failures,
  ];
  const dt = (performance.now() - t0).toFixed(1);
  if (failures.length) {
    console.error(`WebUI contract check FAILED (${failures.length} error(s)) in ${dt} ms:`);
    for (const f of failures) console.error(" - " + f);
    process.exit(1);
  }
  console.log(
    `WebUI contracts ok in ${dt} ms: ` +
    `${scripts.length} JS files syntax-checked (${syntax.esmCount} ESM), ` +
    `${webuiCollisions.scriptCount}+${viewerCollisions.scriptCount} classic script decls verified, ` +
    `${parity.entryCount} WEBUI_PARTS entries matched index.html, ` +
    `${namespaces.namespaceCount} window namespaces checked, ` +
    `${jsdoc.checked} JSDoc @param signatures matched.`
  );
}

main();
