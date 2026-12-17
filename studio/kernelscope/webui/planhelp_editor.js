"use strict";
// window.KPlanHelpEditor: hover and completion for the launch plan editor (Monaco, the languages
// kplan-toml and kplan-python that launchedit.js registers). It finds the table path and key under
// the cursor and shows that key's KPlanHelp entry (planhelp.js). The text scanners are pure and
// load in node (tests/js_planhelp_editor.mjs); register(monaco) wires them into Monaco once.
(function () {
  const H = () => (typeof window !== "undefined" && window.KPlanHelp) ||
    (typeof require === "function" ? require("./planhelp.js") : null);
  const KEY_CH = /[A-Za-z0-9_\-]/;

  // ---------------------------------------------------------------- TOML
  // One pass over the text up to `stop`. It tracks the [table] header and the inline tables and
  // arrays open at each point, and lists every `key = value` it passes with the container it is in.
  function scanToml(text, stop) {
    const end = stop == null ? text.length : Math.min(stop, text.length);
    let header = [], hcid = 0, cid = 0;
    const stack = [];               // {kind: "table"|"array", key: [segs]|null, cid}
    let expectKey = true, keySegs = [], pending = null, pendingAt = -1, keyStart = -1;
    const assigns = [];             // {cid, path, key, ks, ke, vs, ve, val}
    let lineStart = true, i = 0;
    const pathOf = () => {
      const p = header.slice();
      for (const f of stack) if (f.key) p.push(...f.key);
      return p;
    };
    const curCid = () => (stack.length && stack[stack.length - 1].kind === "table" ? stack[stack.length - 1].cid : (stack.length ? -1 : hcid));
    while (i < end) {
      const c = text[i];
      if (c === "\n") {
        // an inline table ends with its line (TOML 1.0), so one left open while typing closes here
        while (stack.length && stack[stack.length - 1].kind === "table") stack.pop();
        if (!stack.length) { expectKey = true; keySegs = []; pending = null; }
        lineStart = true; i++; continue;
      }
      if (c === " " || c === "\t" || c === "\r") { i++; continue; }
      if (c === "#") { while (i < end && text[i] !== "\n") i++; continue; }
      if (lineStart && !stack.length && c === "[") {
        // a [table] or [[array of tables]] header
        const close = text.indexOf("\n", i);
        const line = text.slice(i, close < 0 ? text.length : close);
        const m = /^\[\[?\s*([^\]]*?)\s*\]\]?/.exec(line);
        header = m ? splitDotted(m[1]) : [];
        hcid = ++cid; expectKey = true; keySegs = []; pending = null;
        i += m ? m[0].length : 1;
        if (i >= end) break;
        while (i < end && text[i] !== "\n" && text[i] !== "#") i++;
        continue;
      }
      lineStart = false;
      if (c === '"' || c === "'") {
        const s = readString(text, i);
        const content = text.slice(s.cs, s.ce);
        if (expectKey) { if (keyStart < 0) keyStart = i; keySegs.push(content); }
        else if (pending && pendingAt >= 0) recordValue(content, i, s.end);
        i = s.end; continue;
      }
      if (expectKey && KEY_CH.test(c)) {
        let j = i;
        while (j < text.length && KEY_CH.test(text[j])) j++;
        if (keyStart < 0) keyStart = i;
        keySegs.push(text.slice(i, j));
        i = j; continue;
      }
      if (expectKey && c === ".") { i++; continue; }
      if (c === "=" && expectKey) {
        pending = keySegs; keySegs = []; expectKey = false;
        assigns.push({ cid: curCid(), path: pathOf(), key: pending, ks: keyStart, ke: i, vs: -1, ve: -1, val: null });
        pendingAt = assigns.length - 1; keyStart = -1;
        i++; continue;
      }
      if (c === "{") {
        const key = stack.length && stack[stack.length - 1].kind === "array" && pending === null ? null : pending;
        stack.push({ kind: "table", key, cid: ++cid });
        expectKey = true; keySegs = []; pending = null; pendingAt = -1; keyStart = -1; i++; continue;
      }
      if (c === "[") {
        stack.push({ kind: "array", key: pending, cid: -1 });
        pending = null; pendingAt = -1; expectKey = false; i++; continue;
      }
      if (c === "}" || c === "]") {
        stack.pop(); pending = null; pendingAt = -1; expectKey = false; keySegs = []; i++; continue;
      }
      if (c === ",") {
        const top = stack[stack.length - 1];
        if (top && top.kind === "table") { expectKey = true; keySegs = []; keyStart = -1; }
        pending = top && top.kind === "table" ? null : pending;
        i++; continue;
      }
      // a bare value (number, true, false, ...)
      let j = i;
      while (j < text.length && !/[\s,\]}#]/.test(text[j])) j++;
      if (pending && pendingAt >= 0) recordValue(text.slice(i, j), i, j);
      i = Math.max(j, i + 1);
    }
    function recordValue(val, vs, ve) {
      const a = assigns[pendingAt];
      if (a && a.vs < 0) { a.vs = vs; a.ve = ve; a.val = val; }
    }
    return { path: pathOf(), cid: curCid(), expectKey, pending, keySegs, assigns,
      inArray: !!(stack.length && stack[stack.length - 1].kind === "array") };
  }
  function splitDotted(s) {
    const out = [];
    const re = /\s*(?:"([^"]*)"|'([^']*)'|([A-Za-z0-9_\-]+))\s*(?:\.|$)/y;
    let m;
    while (re.lastIndex < s.length && (m = re.exec(s))) out.push(m[1] ?? m[2] ?? m[3]);
    return out;
  }
  // A string from its quote at `i`: a TOML literal ('...') takes no escapes, a Python string takes them in
  // both quotes (`py`).
  function readString(text, i, py) {
    const q = text[i];
    if (text.startsWith(q.repeat(3), i)) {
      const close = text.indexOf(q.repeat(3), i + 3);
      const e = close < 0 ? text.length : close;
      return { cs: i + 3, ce: e, end: close < 0 ? text.length : close + 3 };
    }
    let j = i + 1;
    while (j < text.length && text[j] !== q && text[j] !== "\n") {
      if ((q === '"' || py) && text[j] === "\\") j++;
      j++;
    }
    return { cs: i + 1, ce: Math.min(j, text.length), end: j < text.length && text[j] === q ? j + 1 : j };
  }
  // The token (a bare word or a quoted string) that holds `off`: {start, end, text, quoted}.
  function tokenAt(text, off) {
    const lineStart = text.lastIndexOf("\n", off - 1) + 1;
    const lineEnd = text.indexOf("\n", off) < 0 ? text.length : text.indexOf("\n", off);
    const line = text.slice(lineStart, lineEnd);
    const col = off - lineStart;
    const re = /"(?:[^"\\\n]|\\.)*"?|'[^'\n]*'?|[A-Za-z0-9_\-]+/g;
    let m;
    while ((m = re.exec(line))) {
      const a = m.index, b = a + m[0].length;
      if (a <= col && col <= b && (col < b || /[A-Za-z0-9_\-]/.test(m[0][m[0].length - 1]))) {
        const quoted = m[0][0] === '"' || m[0][0] === "'";
        const inner = quoted ? m[0].replace(/^["']/, "").replace(/["']$/, "") : m[0];
        return { start: lineStart + a, end: lineStart + b, text: inner, quoted };
      }
      if (a > col) break;
    }
    return null;
  }
  function siblingsOf(assigns, cid) {
    const out = {};
    for (const a of assigns) if (a.cid === cid && a.key.length === 1) out[a.key[0]] = a.val;
    return out;
  }
  // The help context under `off` in a TOML plan: {segs, siblings, start, end, valueOf} or null.
  function tomlContext(text, off) {
    const tok = tokenAt(text, off);
    if (!tok) return null;
    const all = scanToml(text);
    // a key: the assignment whose key span holds the token
    for (const a of all.assigns) {
      if (a.ks <= tok.start && tok.end <= a.ke) {
        // a dotted key `bench.warmup`: the segments up to the one under the cursor
        const before = text.slice(a.ks, tok.end);
        const n = splitDotted(before.replace(/\s*=?\s*$/, "")).length || 1;
        return { segs: a.path.concat(a.key.slice(0, n)), siblings: siblingsOf(all.assigns, a.cid),
          start: tok.start, end: tok.end, value: false };
      }
    }
    // a value: `fill = "randn"`
    for (const a of all.assigns) {
      if (a.vs >= 0 && a.vs <= tok.start && tok.end <= a.ve)
        return { segs: a.path.concat(a.key), siblings: siblingsOf(all.assigns, a.cid), start: tok.start,
          end: tok.end, value: true, valueText: a.val };
    }
    // a [table] header: the segment under the cursor
    const ls = text.lastIndexOf("\n", off - 1) + 1;
    const line = text.slice(ls, text.indexOf("\n", off) < 0 ? text.length : text.indexOf("\n", off));
    const m = /^\s*\[\[?\s*([^\]]*?)\s*\]\]?/.exec(line);
    if (m && !scanToml(text, ls).inArray) {
      const body = m[1], bodyAt = ls + line.indexOf(body);
      const n = splitDotted(text.slice(bodyAt, tok.end)).length;
      return { segs: splitDotted(body).slice(0, n), siblings: {}, start: tok.start, end: tok.end, value: false };
    }
    return null;
  }
  // The string that `off` sits inside, after its opening quote: {start, end, q}, where start is the opening
  // quote's offset and end is past the closing quote, or past the value's characters when it has none yet.
  // Strings on a line: a Python string takes backslash escapes in both quotes, a TOML literal ('...') none.
  const STRINGS = { toml: /"(?:[^"\\\n]|\\.)*"?|'[^'\n]*'?|#/g, python: /"(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?|#/g };
  // A cursor right after a closing quote is not in the string, and neither is one in a # comment.
  function stringAt(text, off, syntax) {
    const lineStart = text.lastIndexOf("\n", off - 1) + 1;
    const nl = text.indexOf("\n", off);
    const line = text.slice(lineStart, nl < 0 ? text.length : nl);
    const col = off - lineStart;
    const re = new RegExp(STRINGS[syntax === "python" ? "python" : "toml"]);
    let m;
    while ((m = re.exec(line)) && m.index < col) {
      if (m[0] === "#") return null;
      const a = m.index, b = a + m[0].length, q = m[0][0];
      const closed = m[0].length > 1 && m[0][m[0].length - 1] === q;
      if (col < b || (col === b && !closed)) {
        let end = off;
        if (closed) end = lineStart + b;
        else while (end < text.length && /[A-Za-z0-9_\-.+]/.test(text[end])) end++;
        return { start: lineStart + a, end, q };
      }
    }
    return null;
  }
  // Whether `off` is inside a # comment on its line.
  function inComment(text, off, syntax) {
    const lineStart = text.lastIndexOf("\n", off - 1) + 1;
    const re = new RegExp(STRINGS[syntax === "python" ? "python" : "toml"]);
    const line = text.slice(lineStart, off);
    let m;
    while ((m = re.exec(line))) if (m[0] === "#") return true;
    return false;
  }
  // Whether the value that starts at `start` is a key's first one: only spaces between it and the = or :
  // (in Python line breaks too, as a dict's value may sit on the line after its colon). A value already
  // written (capture = "both" and a space after it) takes no second one.
  function valueFirst(text, start, syntax) {
    const space = syntax === "python" ? /[ \t\r\n]/ : /[ \t]/;
    let j = start;
    while (j > 0 && space.test(text[j - 1])) j--;
    return text[j - 1] === "=" || text[j - 1] === ":";
  }
  // What completion offers at `off` in a TOML plan.
  function tomlCompletion(text, off) {
    const st = scanToml(text, off);
    // the word being typed is not part of the state
    const wordStart = (() => { let j = off; while (j > 0 && KEY_CH.test(text[j - 1])) j--; return j; })();
    if (inComment(text, off, "toml")) return null;
    const str = stringAt(text, off, "toml"), quoted = !!str;
    const st0 = wordStart < off || quoted ? scanToml(text, str ? str.start : wordStart) : st;
    const first = valueFirst(text, str ? str.start : wordStart, "toml");
    if (st0.expectKey && !quoted) {
      const all = scanToml(text);
      const prefix = st0.keySegs || [];
      return { mode: "keys", path: st0.path.concat(prefix), siblings: siblingsOf(all.assigns, st0.cid), syntax: "toml" };
    }
    if (!st0.expectKey && st0.pending && first && st0.pending[st0.pending.length - 1] === "fill")
      return { mode: "fills", quoted, syntax: "toml" };
    if (!st0.expectKey && st0.pending && first && !st0.inArray)
      return valuesAt(st0.path.concat(st0.pending), siblingsOf(scanToml(text).assigns, st0.cid), quoted, "toml");
    return null;
  }
  // The fixed choices of the key at `segs`, when it has any: completion offers them as values.
  function valuesAt(segs, siblings, quoted, syntax) {
    const K = H();
    const e = K && K.resolve(segs, siblings);
    return e && e.choices ? { mode: "values", entry: e, segs, quoted, syntax } : null;
  }

  // ---------------------------------------------------------------- Python
  // The same for a Python plan: string keys of dict literals, keyword keys of dict(...), and
  // subscripts like state["bench"]["warmup"] = 0.5.
  function scanPython(text, stop) {
    const end = stop == null ? text.length : Math.min(stop, text.length);
    const stack = [];               // {kind: "dict"|"call"|"list"|"paren"|"sub", key: [segs]|null, cid}
    let cid = 0, pending = null, pendingAt = -1, lastStr = null, lastWord = null, lastTok = "";
    let subChain = [], stmtKey = null, stmtSub = null, expectKey = false;
    const assigns = [];
    const pathOf = () => {
      const p = [];
      for (const f of stack) if (f.key) p.push(...f.key);
      return p;
    };
    const top = () => stack[stack.length - 1];
    const curCid = () => (top() && (top().kind === "dict" || top().kind === "call") ? top().cid : 0);
    let i = 0;
    while (i < end) {
      const c = text[i];
      if (c === "\n") { if (!stack.length) { subChain = []; stmtKey = null; pending = null; lastTok = ""; } i++; continue; }
      if (c === " " || c === "\t" || c === "\r" || c === "\\") { i++; continue; }
      if (c === "#") { while (i < end && text[i] !== "\n") i++; continue; }
      if (c === '"' || c === "'") {
        const s = readString(text, i, true);
        const content = text.slice(s.cs, s.ce);
        const t = top();
        if (t && t.kind === "sub") { t.subKey = content; t.subAt = [i, s.end]; }
        else if (t && t.kind === "dict" && expectKey) { lastStr = { content, at: i, end: s.end }; }
        else if (pending && pendingAt >= 0) recordValue(content, i, s.end);
        i = s.end; lastTok = "str"; continue;
      }
      if (/[A-Za-z_]/.test(c)) {
        let j = i;
        while (j < text.length && /\w/.test(text[j])) j++;
        lastWord = { word: text.slice(i, j), at: i, end: j };
        if (pending && pendingAt >= 0 && !(top() && top().kind === "call" && expectKey)) recordValue(lastWord.word, i, j);
        i = j; lastTok = "word"; continue;
      }
      if (c === ":" && top() && top().kind === "dict" && expectKey && lastStr) {
        pending = [lastStr.content];
        assigns.push({ cid: curCid(), path: pathOf(), key: pending, ks: lastStr.at, ke: lastStr.end, vs: -1, ve: -1, val: null });
        pendingAt = assigns.length - 1; expectKey = false; lastStr = null; i++; lastTok = ":"; continue;
      }
      if (c === "=" && text[i + 1] !== "=" && !/[=!<>]/.test(text[i - 1] || "")) {
        const t = top();
        if (t && t.kind === "call" && expectKey && lastWord) {
          pending = [lastWord.word];
          assigns.push({ cid: curCid(), path: pathOf(), key: pending, ks: lastWord.at, ke: lastWord.end, vs: -1, ve: -1, val: null });
          pendingAt = assigns.length - 1; expectKey = false;
        } else if (!stack.length) {
          stmtKey = subChain.slice(); subChain = [];
          pending = stmtKey.length ? stmtKey : null; pendingAt = -1;
          if (stmtKey.length && stmtSub) {
            assigns.push({ cid: 0, path: stmtKey.slice(0, -1), key: stmtKey.slice(-1), ks: stmtSub[0], ke: stmtSub[1], vs: -1, ve: -1, val: null });
            pendingAt = assigns.length - 1;
          }
        }
        i++; lastTok = "="; continue;
      }
      if (c === "{") {
        stack.push({ kind: "dict", key: keyForOpen(), cid: ++cid });
        expectKey = true; pending = null; pendingAt = -1; lastStr = null; i++; lastTok = "{"; continue;
      }
      if (c === "(") {
        const isDict = lastTok === "word" && lastWord && lastWord.word === "dict" && lastWord.end === i;
        stack.push({ kind: isDict ? "call" : "paren", key: isDict ? keyForOpen() : null, cid: isDict ? ++cid : -1 });
        expectKey = isDict; pending = isDict ? null : pending; if (isDict) pendingAt = -1;
        i++; lastTok = "("; continue;
      }
      if (c === "[") {
        const sub = lastTok === "word" || lastTok === "]" || lastTok === ")";
        stack.push(sub ? { kind: "sub", key: null, cid: -1 } : { kind: "list", key: keyForOpen(), cid: -1 });
        if (!sub) { pending = null; pendingAt = -1; }
        i++; lastTok = "["; continue;
      }
      if (c === "}" || c === ")" || c === "]") {
        const f = stack.pop();
        if (f && f.kind === "sub" && f.subKey != null && !stack.length) { subChain.push(f.subKey); stmtSub = f.subAt; }
        expectKey = false; pending = null; pendingAt = -1;
        i++; lastTok = c === "]" ? "]" : c === ")" ? ")" : "}"; continue;
      }
      if (c === ",") {
        const t = top();
        if (t && (t.kind === "dict" || t.kind === "call")) { expectKey = true; pending = null; pendingAt = -1; lastStr = null; }
        i++; lastTok = ","; continue;
      }
      i++; lastTok = c;
    }
    function keyForOpen() {
      // a dict or list opened as a value: its key is the pending one, or the statement's subscripts
      if (pending) return pending;
      return null;
    }
    function recordValue(val, vs, ve) {
      const a = assigns[pendingAt];
      if (a && a.vs < 0) { a.vs = vs; a.ve = ve; a.val = val; }
    }
    const t = top();
    return { path: pathOf(), cid: curCid(), expectKey: !!(t && (t.kind === "dict" || t.kind === "call") && expectKey),
      call: !!(t && t.kind === "call"), sub: !!(t && t.kind === "sub"), pending, assigns, subChain };
  }
  function pythonContext(text, off) {
    const tok = tokenAt(text, off);
    if (!tok) return null;
    const all = scanPython(text);
    for (const a of all.assigns) {
      if (a.ks <= tok.start && tok.end <= a.ke)
        return { segs: a.path.concat(a.key), siblings: siblingsOf(all.assigns, a.cid), start: tok.start,
          end: tok.end, value: false };
    }
    for (const a of all.assigns) {
      if (a.vs >= 0 && a.vs <= tok.start && tok.end <= a.ve)
        return { segs: a.path.concat(a.key), siblings: siblingsOf(all.assigns, a.cid), start: tok.start,
          end: tok.end, value: true, valueText: a.val };
    }
    // a subscript key not yet assigned: state["bench"]["warmup"]
    if (tok.quoted) {
      const st = scanPython(text, tok.start);
      if (st.sub) return { segs: st.subChain.concat([tok.text]), siblings: {}, start: tok.start, end: tok.end, value: false };
    }
    return null;
  }
  function pythonCompletion(text, off) {
    let wordStart = off;
    while (wordStart > 0 && /\w/.test(text[wordStart - 1])) wordStart--;
    // a value such as "full-clean" holds characters a Python word does not, so its string decides
    if (inComment(text, off, "python")) return null;
    const str = stringAt(text, off, "python"), quoted = !!str;
    const st = scanPython(text, str ? str.start : wordStart);
    const first = valueFirst(text, str ? str.start : wordStart, "python");
    if (st.expectKey) {
      const all = scanPython(text);
      return { mode: "keys", path: st.path, siblings: siblingsOf(all.assigns, st.cid), quoted,
        syntax: st.call ? "kwargs" : "python" };
    }
    if (st.sub && quoted) return { mode: "keys", path: st.subChain, siblings: {}, quoted, syntax: "python" };
    if (st.pending && first && st.pending[st.pending.length - 1] === "fill")
      return { mode: "fills", quoted, syntax: "python" };
    if (st.pending && first) return valuesAt(st.path.concat(st.pending), siblingsOf(scanPython(text).assigns, st.cid), quoted,
      "python");
    return null;
  }

  // ---------------------------------------------------------------- shared
  function contextAt(lang, text, off) {
    return lang === "kplan-python" ? pythonContext(text, off) : tomlContext(text, off);
  }
  // The KPlanHelp entry under the cursor, with the title to show.
  function hoverEntry(lang, text, off) {
    const K = H();
    const ctx = contextAt(lang, text, off);
    if (!K || !ctx || !ctx.segs.length) return null;
    const key = ctx.segs[ctx.segs.length - 1];
    let e = null;
    if (ctx.value && key === "fill") e = K.entry("fill=" + ctx.valueText);
    else if (!ctx.value) e = K.resolve(ctx.segs, ctx.siblings);
    if (!e) return null;
    return { entry: e, title: K.title(e, e.id.startsWith("fill=") ? null : ctx.segs), start: ctx.start, end: ctx.end };
  }
  const md = (s) => String(s).replace(/[\\`*_[\]<>]/g, "\\$&");   // the characters Markdown would read as markup
  // The entry's place on the launch plan reference page (planref.html, an anchor per entry id). In a
  // page it is an absolute address, which the editor opens as an ordinary web link in a new tab.
  function refUrl(e) {
    const rel = "planref.html#" + e.id.replace(/\*/g, "%2A");
    try { return typeof document !== "undefined" && document.baseURI ? new URL(rel, document.baseURI).href : rel; }
    catch (_) { return rel; }
  }
  function hoverMarkdown(hit) {
    const e = hit.entry;
    return "**" + md(hit.title) + "**\n\n" + md(e.what) + "\n\n" +
      "**Values:** " + md(e.values) + "  \n**Default:** " + md(e.default) + "\n\n" +
      "```kplan-toml\n" + e.example + "\n```\n\n" +
      "[Launch plan reference](" + refUrl(e) + ")";
  }
  // The value part of `key = value` in a one-line TOML example, for a completion snippet.
  function exampleValue(example, key) {
    const re = new RegExp("(^|[\\s{,.\\[])" + key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s*=\\s*", "g");
    const m = re.exec(example);
    if (!m) return null;
    let i = m.index + m[0].length, depth = 0, q = null;
    const s = i;
    for (; i < example.length; i++) {
      const c = example[i];
      if (q) { if (c === q) q = null; continue; }
      if (c === '"' || c === "'") { q = c; continue; }
      if (c === "{" || c === "[") depth++;
      else if (c === "}" || c === "]") { if (depth === 0) break; depth--; }
      else if (c === "," && depth === 0) break;
    }
    return example.slice(s, i).trim() || null;
  }
  // A TOML value as a Python literal: `key = v` in an inline table becomes `"key": v`, a quoted key
  // keeps its quotes, and true and false outside strings become True and False.
  function tomlToPython(v) {
    let out = "", i = 0, afterOpen = false;
    while (i < v.length) {
      const c = v[i];
      if (afterOpen && !/\s/.test(c)) {
        const m = /^("(?:[^"\\]|\\.)*"|'[^']*'|[A-Za-z0-9_\-]+)\s*=\s*/.exec(v.slice(i));
        afterOpen = false;
        if (m) {
          const k = m[1][0] === '"' || m[1][0] === "'" ? m[1] : "\"" + m[1] + "\"";
          out += k + ": "; i += m[0].length; continue;
        }
      }
      if (c === '"' || c === "'") {
        const s = readString(v, i);
        out += v.slice(i, s.end); i = s.end; continue;
      }
      if (c === "{" || c === ",") afterOpen = true;
      const w = /^(true|false)\b/.exec(v.slice(i));
      if (w && !/[\w]/.test(v[i - 1] || "")) { out += w[1] === "true" ? "True" : "False"; i += w[1].length; continue; }
      out += c; i++;
    }
    return out;
  }
  const snip = (s) => s.replace(/[\\$}]/g, "\\$&");
  function insertFor(e, key, syntax, quoted, hasValue) {
    if (hasValue) return syntax === "python" && !quoted ? "\"" + key + "\"" : key;
    const v = exampleValue(e.example, key);
    const val = v == null ? "" : (syntax === "toml" ? v : tomlToPython(v));
    const hole = "${1:" + snip(val) + "}";
    if (syntax === "toml") return key + " = " + hole;
    if (syntax === "kwargs") return key + "=" + hole;
    return quoted ? key : "\"" + key + "\": " + hole;
  }
  const firstSentence = (s) => { const m = /^(.*?[.!?])(\s|$)/.exec(s); return m ? m[1] : s; };
  // The whole word (a key, or a fill name inside or outside its quotes) under `off`: a completion
  // replaces all of it, not only the part before the cursor.
  function wordSpan(lang, text, off) {
    const ch = lang === "kplan-python" ? /\w/ : KEY_CH;
    let s = off, e = off;
    while (s > 0 && ch.test(text[s - 1])) s--;
    while (e < text.length && ch.test(text[e])) e++;
    return { start: s, end: e };
  }
  // Completion items as plain objects ({label, detail, documentation, insertText, snippet, start,
  // end}); start and end are the offsets of the text the item replaces.
  function completionItems(lang, text, off) {
    const K = H();
    if (!K) return [];
    const at = lang === "kplan-python" ? pythonCompletion(text, off) : tomlCompletion(text, off);
    if (!at) return [];
    const span = wordSpan(lang, text, off);
    if (at.mode === "fills") {
      return K.fillKinds().map((e) => ({ label: e.key, detail: firstSentence(e.what), sortText: e.key,
        documentation: hoverMarkdown({ entry: e, title: K.title(e) }),
        insertText: at.quoted ? e.key : "\"" + e.key + "\"", snippet: false, start: span.start, end: span.end }));
    }
    if (at.mode === "values") {
      const e = at.entry;
      // inside a string the item replaces the whole string, its quotes too, so a value with a hyphen lands
      // whole and true typed between quotes lands as true, not "true"
      const inStr = stringAt(text, off, at.syntax), q = inStr ? inStr.q : "";
      const start = inStr ? inStr.start : span.start, end = inStr ? inStr.end : span.end;
      return e.choices.map(([lit, line], i) => {
        const str = /^"/.test(lit);
        const bare = str ? lit.slice(1, -1) : lit;
        // in Python, True and False
        const word = str ? bare : at.syntax === "python" ? (lit === "true" ? "True" : lit === "false" ? "False" : lit) : lit;
        return { label: word, detail: line, sortText: String(i).padStart(3, "0"),
          documentation: hoverMarkdown({ entry: e, title: K.title(e, at.segs) }),
          insertText: str ? (q || "\"") + bare + (q || "\"") : word, filterText: q + word,
          snippet: false, start, end };
      });
    }
    // a key that already has its `=` or `:` after it gets only the new name
    const hasValue = /^["']?[ \t]*[=:]/.test(text.slice(span.end, span.end + 64));
    const have = new Set(Object.keys(at.siblings || {}));
    const kind = at.siblings && typeof at.siblings.fill === "string" ? at.siblings.fill : null;
    const own = kind && K.entry("fill=" + kind) ? new Set(K.entry("fill=" + kind).keys) : null;
    return K.children(at.path, at.siblings)
      .filter((e) => e.complete !== false && !have.has(e.key))
      .map((e) => ({ label: e.key, detail: firstSentence(e.what),
        sortText: (own && own.has(e.key) ? "0" : "1") + e.key,
        documentation: hoverMarkdown({ entry: e, title: K.title(e, at.path.concat([e.key])) }),
        insertText: insertFor(e, e.key, at.syntax, at.quoted, hasValue), snippet: true,
        start: span.start, end: span.end }));
  }

  // ---------------------------------------------------------------- Monaco
  const LANGS = ["kplan-toml", "kplan-python"];
  // Monaco's namespace is frozen, so the "done" mark lives here rather than on it.
  const REGISTERED = new WeakSet();
  function register(MO) {
    if (!MO || !MO.languages || REGISTERED.has(MO)) return false;
    REGISTERED.add(MO);
    for (const lang of LANGS) {
      MO.languages.registerHoverProvider(lang, {
        provideHover(model, pos) {
          const text = model.getValue();
          const hit = hoverEntry(lang, text, model.getOffsetAt(pos));
          if (!hit) return null;
          const a = model.getPositionAt(hit.start), b = model.getPositionAt(hit.end);
          return { range: new MO.Range(a.lineNumber, a.column, b.lineNumber, b.column),
            contents: [{ value: hoverMarkdown(hit), isTrusted: false, supportHtml: false }] };
        },
      });
      MO.languages.registerCompletionItemProvider(lang, {
        triggerCharacters: ["{", ",", "\"", "'"],
        provideCompletionItems(model, pos) {
          const K = MO.languages.CompletionItemKind;
          const off = model.getOffsetAt(pos);
          // a word never spans lines, so its columns sit at the same distance from the cursor
          // the line of help rides every row (a label's description), not only the focused one's detail
          const items = completionItems(lang, model.getValue(), off).map((it) => ({
            label: it.detail ? { label: it.label, description: it.detail } : it.label,
            kind: it.snippet ? K.Property : K.EnumMember,
            documentation: { value: it.documentation, isTrusted: false, supportHtml: false },
            insertText: it.insertText, sortText: it.sortText, filterText: it.filterText,
            range: new MO.Range(pos.lineNumber, pos.column - (off - it.start), pos.lineNumber, pos.column + (it.end - off)),
            insertTextRules: it.snippet ? MO.languages.CompletionItemInsertTextRule.InsertAsSnippet : undefined,
          }));
          return { suggestions: items };
        },
      });
    }
    return true;
  }

  const API = { register, hoverEntry, hoverMarkdown, refUrl, completionItems, tomlContext, pythonContext,
    scanToml, scanPython, exampleValue, tomlToPython };
  if (typeof window !== "undefined") window.KPlanHelpEditor = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
