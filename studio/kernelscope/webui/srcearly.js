"use strict";
// srcearly.js — window.SrcEarly: the Source pane's text before Monaco has loaded.
//
// Monaco comes once the page has booted (on a visitor's first visit, once the SASS pane has painted its rows), unless
// the person needs it sooner or 3 s pass (srcview.js letMonacoRun), so the Source pane would stand empty until then. This module paints the same
// text first, the way Monaco will: its font, line height and gutter (line numbers, the glyph and fold margins), its
// line breaks when wrapping is on, its colours for CUDA tokens, bracket pairs and indentation guides, and line 1's
// mark in the gutter. srcview.js hands over once Monaco has drawn the same text beneath: Monaco takes the scroll
// position, the selection and the focus, and the early view goes. Nothing moves or changes colour then.
// The grammar runner, token colours, line breaks and indentation guides adapt Monaco Editor's own rules, and each
// comment names the rule it follows. Copyright (c) Microsoft Corporation, MIT licence (webui/vendor/monaco/LICENSE).
//
// The early view only reads. A key that would edit there is refused with a note in the pane, never lost silently.
// It paints only what it can paint exactly, so it stays away, and the pane asks for Monaco at once, for anything
// stayAway below refuses (among them anything but printable ASCII, more than
// MAX_CHARS characters, and a theme or setting it does not copy). An error in it removes it and never stops the page.

(function () {
  const MAX_CHARS = 100000;          // srcview.js minimapOn: Monaco's minimap comes on past this many
  const PADDING_TOP = 6;             // srcview.js boot: padding.top
  const INDENT = 4;                  // the indentation the view paints: Monaco's guess for text indented by fours
  const UA = navigator.userAgent;
  const LINUX = UA.includes("Linux"), MAC = UA.includes("Macintosh"), WINDOWS = UA.includes("Windows");

  // ================================================================ the grammar, run as Monaco's Monarch runs it

  const escapeRe = (s) => s.replace(/[-\\{}*+?|^$.[\]()#]/g, "\\$&");
  const stateParts = (state) => { const p = state.split("."); p.unshift(state); return p; };

  // A regex source with @name standing for an attribute of the grammar, nested up to five deep.
  function expand(def, src) {
    src = src.replace(/@@/g, "\x01");
    for (let round = 0, more = true; more && round < 5; round++) {
      more = false;
      src = src.replace(/@(\w+)/g, (_, name) => {
        more = true;
        const v = def[name];
        const s = typeof v === "string" ? v : v instanceof RegExp ? v.source : null;
        if (s === null) throw new Error("the grammar has no attribute " + name);
        return s ? "(?:" + s + ")" : "";
      });
    }
    return src.replace(/\x01/g, "@");
  }

  // $0..$99 the match's groups, $#, $$, $@name and $S0..$S99 the parts of the state's name, in a token or a state.
  function substitute(def, str, matched, matches, state) {
    let parts = null;
    return str.replace(/\$((\$)|(#)|(\d\d?)|[sS](\d\d?)|@(\w+))/g, (whole, _1, dollar, hash, n, sn, at) => {
      if (dollar) return "$";
      if (hash) return matched;
      if (n && n < matches.length) return matches[n];
      if (at && typeof def[at] === "string") return def[at];
      if (parts === null) parts = stateParts(state);
      if (sn && sn < parts.length) return parts[sn];
      return "";
    });
  }

  // A case's key, such as "@keywords", "$3==$S2" or "~[a-z]+", as a test of one match.
  function caseTest(def, key) {
    let n = -1, rest = key;
    const m = key.match(/^\$(([sS]?)(\d\d?)|#)(.*)$/);
    if (m) { if (m[3]) { n = parseInt(m[3], 10); if (m[2]) n += 100; } rest = m[4]; }
    let op = "~", pat = rest;
    if (!rest) { op = "!="; pat = ""; }
    else if (/^\w*$/.test(pat)) op = "==";
    else { const o = rest.match(/^(@|!@|~|!~|==|!=)(.*)$/); if (o) { op = o[1]; pat = o[2]; } }
    let test;
    if ((op === "~" || op === "!~") && /^(\w|\|)*$/.test(pat)) {
      const words = new Set(pat.split("|"));
      test = (s) => words.has(s);
    } else if (op === "@" || op === "!@") {
      if (pat === "default" || pat === "") return () => true;
      if (pat === "eos") return (matched, matches, state, eos) => eos;
      const list = def[pat];
      if (!Array.isArray(list)) throw new Error("the grammar has no list " + pat);
      const words = new Set(list);
      test = (s) => words.has(s);
    } else if (op === "~" || op === "!~") {
      const rx = pat.includes("$") ? null : new RegExp(expand(def, "^" + pat + "$"));
      test = (s, matched, matches, state) =>
        (rx || new RegExp(expand(def, "^" + substitute(def, pat, matched, matches, state) + "$"))).test(s);
    } else {
      test = (s, matched, matches, state) =>
        s === (pat.includes("$") ? substitute(def, pat, matched, matches, state) : pat);
    }
    const negate = op[0] === "!";
    return (matched, matches, state, eos) => {
      const s = n < 0 ? matched : n < 100 ? (matches[n] ?? "") : (stateParts(state)[n - 100] ?? "");
      return test(s, matched, matches, state) !== negate;
    };
  }

  // An action as Monaco compiles it: "" a token of no colour, an array one action per group, cases a list of tests.
  function action(def, a) {
    if (!a) return { token: "" };
    if (typeof a === "string") return a;
    if (Array.isArray(a)) return { group: a.map((x) => action(def, x)) };
    if (a.cases) {
      return { cases: Object.keys(a.cases).map((k) => ({ test: caseTest(def, k), then: action(def, a.cases[k]) })) };
    }
    const out = Object.assign({}, a);
    if (typeof out.next === "string" && !/^@(pop|push|popall)$/.test(out.next)) out.next = out.next.replace(/^@/, "");
    return out;
  }

  function rule(def, re, act) {
    let src = typeof re === "string" ? re : re.source;
    const lineStart = src[0] === "^";
    if (lineStart) src = src.slice(1);
    src = expand(def, "^(?:" + src + ")");
    const flags = (def.ignoreCase ? "i" : "") + (def.unicode ? "u" : "");
    let regex = null;
    if (/\$[sS](\d\d?)/.test(src)) {
      regex = (state) => new RegExp(src.replace(/\$[sS](\d\d?)/g, (_, n) => escapeRe(stateParts(state)[n] || "")), flags);
    } else {
      const rx = new RegExp(src, flags);
      regex = () => rx;
    }
    return { lineStart, regex, action: action(def, act) };
  }

  // The grammar's states with their includes in place, its brackets and its start state.
  function compile(def, languageId) {
    const postfix = def.tokenPostfix !== undefined ? def.tokenPostfix : "." + languageId;
    const rulesOf = (name) => {
      const out = [];
      for (const r of def.tokenizer[name]) {
        if (r && !Array.isArray(r) && r.include !== undefined) { out.push(...rulesOf(r.include.replace(/^@/, ""))); continue; }
        if (Array.isArray(r)) {
          let a = r[1];
          if (r.length > 2) a = typeof a === "string" ? { token: a, next: r[2] } : Object.assign({}, a, { next: r[2] });
          out.push(rule(def, r[0], a));
        } else {
          out.push(rule(def, r.regex, r.action));
        }
      }
      return out;
    };
    const states = {};
    for (const name of Object.keys(def.tokenizer)) states[name] = rulesOf(name);
    const brackets = (def.brackets || []).map((b) => ({ open: b.open, close: b.close, token: b.token + postfix }));
    return { def, states, brackets, postfix, start: def.start || Object.keys(def.tokenizer)[0],
             defaultToken: def.defaultToken !== undefined ? def.defaultToken : "source" };
  }

  function rulesFor(lx, name) {
    for (let s = name; s; s = s.lastIndexOf(".") < 0 ? null : s.slice(0, s.lastIndexOf(".")))
      if (lx.states[s]) return lx.states[s];
    return null;
  }

  // One line's tokens, [[start, type], ...], and the state stack the next line starts from. A line Monaco cannot
  // tokenize (a missing state, popping the last frame, no progress) is one token of the default colour, and its end
  // state is its start state, as Monaco does.
  function tokenizeLine(lx, line, stack) {
    try {
      return tokenizeOrThrow(lx, line, stack);
    } catch (e) {
      return { tokens: [[0, ""]], stack };
    }
  }

  function tokenizeOrThrow(lx, line, stack) {
    const tokens = [];
    let st = stack.slice(), pos = 0, groups = null, first = true;
    while (first || pos < line.length) {
      const start = pos, depth = st.length, state = st[st.length - 1];
      const groupsLeft = groups ? groups.list.length : 0;
      let matches = null, matched = null, act = null;
      if (groups) {
        const g = groups.list.shift();
        matches = groups.matches; matched = g.matched; act = g.action;
        if (!groups.list.length) groups = null;
      } else {
        if (!first && pos >= line.length) break;
        first = false;
        const rules = rulesFor(lx, state);
        if (!rules) throw new Error("no state " + state);
        const rest = line.slice(pos);
        for (const r of rules) {
          if (pos !== 0 && r.lineStart) continue;
          matches = rest.match(r.regex(state));
          if (matches) { matched = matches[0]; act = r.action; break; }
        }
      }
      if (!matches) { matches = [""]; matched = ""; }
      if (!act) {                                        // nothing matched: one character of the default token
        if (pos < line.length) { matches = [line.charAt(pos)]; matched = matches[0]; }
        act = lx.defaultToken;
      }
      pos += matched.length;
      while (act && act.cases) {
        const hit = act.cases.find((c) => c.test(matched, matches, state, pos === line.length));
        act = hit ? hit.then : lx.defaultToken;
      }
      let result = null;
      if (typeof act === "string") result = act;
      else if (act.group) result = act.group;
      else if (act.token !== undefined && act.token !== null) {
        result = act.token.includes("$") ? substitute(lx.def, act.token, matched, matches, state) : act.token;
        if (act.goBack) pos = Math.max(0, pos - act.goBack);
        if (typeof act.switchTo === "string") {
          let s = substitute(lx.def, act.switchTo, matched, matches, state);
          if (s[0] === "@") s = s.slice(1);
          if (!rulesFor(lx, s)) throw new Error("no state " + s);
          st = st.slice(0, -1).concat(s);
        } else if (act.next) {
          if (act.next === "@push") {
            if (st.length >= 100) throw new Error("stack overflow");
            st = st.concat(state);
          } else if (act.next === "@pop") {
            if (st.length <= 1) throw new Error("popped the last state");
            st = st.slice(0, -1);
          } else if (act.next === "@popall") {
            st = st.slice(0, 1);
          } else {
            let s = substitute(lx.def, act.next, matched, matches, state);
            if (s[0] === "@") s = s.slice(1);
            if (!rulesFor(lx, s)) throw new Error("no state " + s);
            st = st.concat(s);
          }
        }
      }
      if (result === null) throw new Error("an action with no token");
      if (Array.isArray(result)) {
        if (groups) throw new Error("nested groups");
        if (matches.length !== result.length + 1) throw new Error("groups and actions differ");
        let total = 0;
        for (let i = 1; i < matches.length; i++) total += matches[i].length;     // a group that took no part throws, as in Monaco
        if (total !== matched.length) throw new Error("groups leave a gap");
        groups = { matches, list: result.map((a, i) => ({ action: a, matched: matches[i + 1] })) };
        pos -= matched.length;
        continue;
      }
      if (result === "@rematch") { pos -= matched.length; matched = ""; result = ""; }
      if (matched.length === 0) {
        if (line.length === 0 || depth !== st.length || state !== st[st.length - 1] ||
            groupsLeft !== (groups ? groups.list.length : 0)) continue;
        throw new Error("no progress");
      }
      let type;
      if (result.indexOf("@brackets") === 0) {
        const b = lx.brackets.find((x) => x.open === matched || x.close === matched);
        if (!b) throw new Error("no bracket " + matched);
        type = b.token + result.slice(9);
      } else {
        type = result === "" ? "" : result + lx.postfix;
      }
      type = type.replace(/[&<>'"_]/g, "-");
      if (start < line.length && (!tokens.length || tokens[tokens.length - 1][1] !== type)) tokens.push([start, type]);
    }
    return { tokens, stack: st };
  }

  // ================================================================ colours, as Monaco's token theme picks them

  // The vs and vs-dark base themes' rules that can reach a CUDA or SASS token, and the colours of theirs the early
  // view paints (the vendored editor.api: the base themes, the colour registry's defaults).
  const BASES = {
    "vs": {
      rules: [["", "000000"], ["variable", "001188"], ["constant", "dd0000"], ["comment", "008000"],
              ["number", "098658"], ["number.hex", "3030c0"], ["annotation", "808080"], ["type", "008080"],
              ["delimiter", "000000"], ["string", "A31515"], ["keyword", "0000FF"], ["keyword.flow", "AF00DB"]],
      lineNumber: "#237893", lineNumberActive: "#0B216F", selection: "#ADD6FF", guide: "#D3D3D3",
      brackets: ["#0431FA", "#319331", "#7B3814"], rulerCursor: "rgba(0, 0, 0, 0.7)",
      slider: "rgba(100, 100, 100, 0.4)",
    },
    "vs-dark": {
      rules: [["", "D4D4D4"], ["variable", "74B0DF"], ["constant", "569CD6"], ["comment", "608B4E"],
              ["number", "B5CEA8"], ["number.hex", "5BB498"], ["annotation", "cc6666"], ["type", "3DC9B0"],
              ["delimiter", "DCDCDC"], ["meta.tag", "CE9178"], ["string", "CE9178"], ["keyword", "569CD6"],
              ["keyword.flow", "C586C0"]],
      lineNumber: "#858585", lineNumberActive: "#c6c6c6", selection: "#264F78", guide: "#404040",
      brackets: ["#FFD700", "#DA70D6", "#179FFF"], rulerCursor: "rgba(174, 175, 173, 0.7)",
      slider: "rgba(121, 121, 121, 0.4)",
    },
  };
  const UNEXPECTED_BRACKET = "rgba(255, 18, 18, 0.8)";
  // editorOverviewRuler.border, #7f7f7f4d as Monaco prints it (Color.Format.CSS.formatRGBA)
  const RULER_BORDER = "rgba(127, 127, 127, 0.3)";

  function hex6(c) {
    const m = /^#?([0-9A-Fa-f]{6})([0-9A-Fa-f]{2})?$/.exec(String(c));
    if (!m) throw new Error("not a token colour: " + c);
    return m[1].toUpperCase();
  }
  function styleBits(s) {
    if (s === undefined || s === null) return -1;
    let bits = 0;
    for (const w of String(s).split(" ")) bits |= { italic: 1, bold: 2, underline: 4, strikethrough: 8 }[w] || 0;
    return bits;
  }

  // Monaco's token theme for a page theme (KSettings.monaco.theme()): the base's rules, a "" rule of the theme's
  // editor colours, then the theme's own, sorted and put in a trie by dot segments, each new node a copy of its
  // parent; a token takes the deepest node its segments reach. Returns token -> {fg, style}.
  function tokenTheme(data, base) {
    const fg = data.colors["editor.foreground"], bg = data.colors["editor.background"];
    const raw = base.rules.map(([token, color]) => ({ token, foreground: color }))
      .concat(fg || bg ? [{ token: "", foreground: fg }] : [], data.rules);
    const rules = raw.map((r, i) => ({ token: r.token || "", i, style: styleBits(r.fontStyle),
                                       fg: r.foreground ? hex6(r.foreground) : null }));
    rules.sort((a, b) => (a.token < b.token ? -1 : a.token > b.token ? 1 : a.i - b.i));
    const root = { rule: { fg: "000000", style: 0 }, kids: new Map() };
    for (const r of rules) {
      let node = root;
      if (r.token) {
        for (const seg of r.token.split(".")) {
          let kid = node.kids.get(seg);
          if (!kid) { kid = { rule: Object.assign({}, node.rule), kids: new Map() }; node.kids.set(seg, kid); }
          node = kid;
        }
      }
      if (r.style !== -1) node.rule.style = r.style;
      if (r.fg) node.rule.fg = r.fg;
    }
    const cache = new Map();
    return (token) => {
      if (!cache.has(token)) {
        let node = root;
        for (const seg of token ? token.split(".") : []) {
          const kid = node.kids.get(seg);
          if (!kid) break;
          node = kid;
        }
        cache.set(token, node.rule);
      }
      return cache.get(token);
    };
  }

  // ================================================================ layout and line breaks, as Monaco computes them

  // Monaco's font family for a page font: a list or a quoted name as it is, a lone name with a space quoted, then
  // its platform default after it unless they are the same.
  function massagedFamily(f) {
    const fallback = MAC ? "Menlo, Monaco, 'Courier New', monospace"
      : WINDOWS ? "Consolas, 'Courier New', monospace" : "'Droid Sans Mono', 'monospace', monospace";
    const family = /[,"']/.test(f) ? f : /[+ ]/.test(f) ? '"' + f + '"' : f;
    return f !== fallback ? family + ", " + fallback : family;
  }

  function fontCss(font) {
    return "font-family:" + font.family + ";font-weight:normal;font-size:" + font.size + "px;" +
      "font-feature-settings:\"liga\" off, \"calt\" off;font-variation-settings:normal;" +
      "line-height:" + font.lineHeight + "px;letter-spacing:0px;";
  }

  // Each width as Monaco measures it: 256 copies of the character in a span, its offsetWidth over 256. Kept per font,
  // since each measure lays out the whole page.
  const widths = new Map();
  function measure(font) {
    const key = fontCss(font);
    if (!widths.has(key)) widths.set(key, measureNow(font));
    return widths.get(key);
  }
  function measureNow(font) {
    const box = document.createElement("div");
    box.style.cssText = "position:absolute;top:-50000px;width:50000px;white-space:pre;" + fontCss(font);
    const probe = (ch) => {
      const s = document.createElement("span");
      s.textContent = ch.repeat(256);
      box.appendChild(document.createElement("div")).appendChild(s);
      return s;
    };
    const spans = { n: probe("n"), wide: probe(String.fromCharCode(0xff4d)), space: probe(" "),
                    digits: "0123456789".split("").map(probe) };
    document.body.appendChild(box);
    const w = (s) => s.offsetWidth / 256;
    const out = { n: w(spans.n), wide: w(spans.wide), space: w(spans.space), digit: Math.max(...spans.digits.map(w)) };
    box.remove();
    return out;
  }

  const BREAK_BEFORE = 1, BREAK_AFTER = 2;
  const CLASS = new Uint8Array(128);
  for (const ch of "([{+") CLASS[ch.charCodeAt(0)] = BREAK_BEFORE;
  for (const ch of " \t})]?|/&.,;") CLASS[ch.charCodeAt(0)] = BREAK_AFTER;
  const canBreak = (prevClass, code, cls) => code !== 32 &&
    ((prevClass === BREAK_AFTER && cls !== BREAK_AFTER) || (prevClass !== BREAK_BEFORE && cls === BREAK_BEFORE));

  // Monaco's monospace line breaks for an ASCII line with no tab: where each row after the first starts, or null.
  function breaksOf(text, column, indent) {
    if (column < 0 || text.length <= 1) return null;
    const rowColumns = column - indent;
    const starts = [];
    let lastBreak = 0, lastBreakColumn = 0, limit = column;
    let prevClass = CLASS[text.charCodeAt(0)], visible = 1;
    for (let i = 1; i < text.length; i++) {
      const code = text.charCodeAt(i), cls = CLASS[code];
      if (canBreak(prevClass, code, cls)) { lastBreak = i; lastBreakColumn = visible; }
      visible += 1;
      if (visible > limit) {
        if (lastBreak === 0 || visible - lastBreakColumn > rowColumns) { lastBreak = i; lastBreakColumn = visible - 1; }
        starts.push(lastBreak);
        limit = lastBreakColumn + rowColumns;
        lastBreak = 0;
      }
      prevClass = cls;
    }
    return starts.length ? starts : null;
  }

  // ================================================================ bracket pairs and indentation guides

  // Each bracket's colour level, or -1 for one Monaco draws as unexpected: a closing one with no opening, and an
  // opening one never closed (its pair has no closing bracket). Levels count across all three kinds, and a bracket in
  // a comment or a string is no bracket (Monaco's bracket pair colorizer). Null when the closing brackets would look
  // down the stack of open ones too far in all (BRACKET_SEARCH, many unmatched ones deep inside), as the paint runs
  // before the panes do.
  const BRACKET_SEARCH = 1000000;
  function bracketLevels(lines, tokensOf, pairs) {
    const opens = new Map(pairs.map(([o, c]) => [o, c])), closes = new Set(pairs.map(([, c]) => c));
    const stack = [], out = lines.map(() => new Map());       // stack: [its closing bracket, line, index]
    const unclosed = (from) => { for (const [, l, j] of stack.splice(from)) out[l].set(j, -1); };
    let search = BRACKET_SEARCH;
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li], toks = tokensOf[li];
      for (let k = 0; k < toks.length; k++) {
        const [start, type] = toks[k];
        if (/\b(comment|string|regex|regexp)\b/.test(type)) continue;
        const end = k + 1 < toks.length ? toks[k + 1][0] : line.length;
        for (let i = start; i < end; i++) {
          const ch = line[i];
          if (opens.has(ch)) { out[li].set(i, stack.length); stack.push([opens.get(ch), li, i]); }
          else if (closes.has(ch)) {
            let at = stack.length - 1;
            while (at >= 0 && stack[at][0] !== ch) at--;
            search -= stack.length - at;
            if (search < 0) return null;
            if (at < 0) { out[li].set(i, -1); continue; }
            unclosed(at + 1);                        // opened inside, closed by none
            stack.length = at;
            out[li].set(i, at);
          }
        }
      }
    }
    unclosed(0);
    return out;
  }

  // The indentation guides each line shows, as a count of levels (Monaco's getLinesIndentGuides): a line's own
  // indentation, and for a blank line the lines above and below it. offSide: plain text's off-side rule.
  function guideLevels(lines, offSide) {
    const indentOf = (s) => { const m = /^ */.exec(s)[0].length; return m === s.length ? -1 : m; };
    const indents = lines.map(indentOf);
    // each blank line's nearest indented line above and below, in one pass each way
    const aboveOf = [], belowOf = [];
    for (let i = 0, last = -1; i < indents.length; i++) { aboveOf[i] = last; if (indents[i] >= 0) last = indents[i]; }
    for (let i = indents.length - 1, last = -1; i >= 0; i--) { belowOf[i] = last; if (indents[i] >= 0) last = indents[i]; }
    return indents.map((own, i) => {
      if (own >= 0) return Math.ceil(own / INDENT);
      const above = aboveOf[i], below = belowOf[i];
      if (above < 0 || below < 0) return 0;
      if (above < below) return 1 + Math.floor(above / INDENT);
      if (above === below || offSide) return Math.ceil(below / INDENT);
      return 1 + Math.floor(below / INDENT);
    });
  }

  // Indentation Monaco would read as four spaces (its guessIndentation): no tab, every step between indented lines a
  // multiple of four, and when anything is indented, steps of four at least as many as steps of eight (more eights
  // and it guesses eight).
  function indentedByFours(lines) {
    let prev = 0, fours = 0, eights = 0, any = false;
    for (const s of lines) {
      const m = /^ */.exec(s)[0].length;
      if (m === s.length) continue;
      const step = Math.abs(m - prev);
      if (step % INDENT) return false;
      if (step === INDENT) fours++;
      if (step === 2 * INDENT) eights++;
      if (m) any = true;
      prev = m;
    }
    return !any || (fours > 0 && fours >= eights);
  }

  // ================================================================ the view

  let view = null;            // {host, root, scroller, text, look, layout, rows}
  let cssEl = null;

  // Monaco writes a space as U+00A0 in its spans
  const NBSP = String.fromCharCode(0xa0);
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/ /g, NBSP);

  // Anything but printable ASCII and line ends: Monaco draws a control character as another, marks invisible ones
  // (U+00A0, U+200B and more) with a box, counts some as wide and breaks lines by classes of its own beyond ASCII,
  // and a tab's width hangs on its guess of the tab size.
  function unpaintable(text) {
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      if ((c < 32 && c !== 10 && c !== 13) || c >= 0x7f) return true;
    }
    return false;
  }
  // Monaco leaves a line this long untokenized (maxTokenizationLineLength), in one colour
  const LONG_LINE = 20000;

  // What Monaco's options will be once the page has set them (srcview.js boot, settings.js monacoApply, srcide.js
  // applyOptions), or null when the early view cannot paint them exactly.
  function looks(text, look) {
    const get = (id) => KSettings.get(id);
    const theme = KSettings.monaco.theme();
    const base = BASES[theme.base];
    const cursorLine = String(get("src.cursorLine") || "gutter"), whitespace = String(get("src.whitespace") || "selection");
    const minimap = get("ui.editorMinimap");
    // sticky scroll: Monaco pins the enclosing lines once a scope starts above the top, which the view does not draw
    if (!base || theme.colors["scrollbarSlider.background"] !== undefined || get("src.stickyScroll") ||
        minimap === "on" || (minimap === "auto" && text.length > MAX_CHARS) || text.length > MAX_CHARS ||
        !(cursorLine === "gutter" || cursorLine === "none") || !(whitespace === "selection" || whitespace === "none") ||
        !(look.language === "cuda" || look.language === "plaintext"))
      return null;
    // Monaco clamps a size to 6 .. 100 px; a family goes into the view's style sheet, so only names, commas and quotes
    const size = KSettings.monaco.fontSize(0, "orig"), family = String(KSettings.monaco.fontFamily());
    if (!(size >= 6 && size <= 100) || !/^[\w\s,'".-]*$/.test(family)) return null;
    return {
      theme, base, cursorLine,
      font: { family: massagedFamily(family), size,
              lineHeight: Math.max(8, Math.round((MAC ? 1.5 : 1.35) * size)) },
      wrap: !!get("ui.editorWrap"), folding: !!get("src.folding"), guides: !!get("src.indentGuides"),
      brackets: !!get("src.bracketColors"), language: look.language,
      grammar: look.grammar,
    };
  }

  // The host's size as Monaco takes it: its ResizeObserver's content box, cut to whole pixels (clientWidth rounds a
  // half pixel up instead, which puts the ruler and the wrap one pixel off).
  function outer(host) {
    const r = host.getBoundingClientRect();
    return { width: r.width | 0, height: r.height | 0 };
  }

  // Lines, their tokens and their rows for the host's width, or null when the text is one the view does not paint.
  function layout(host, text, o) {
    const lines = text.split(/\r\n|\r|\n/);
    const box = outer(host);
    if (!box.width || !box.height || unpaintable(text) || lines.some((s) => s.length >= LONG_LINE) ||
        !indentedByFours(lines))
      return null;
    const w = measure(o.font);
    // Monaco takes any width it measures under 5 px as 5 (a tiny font), which moves the gutter and the wrap
    if (Math.min(w.n, w.wide, w.space, w.digit) < 5) return null;
    const lh = o.font.lineHeight;
    // Monaco starts with its glyph margin (its default; srcview.js turns it off only once ready, for no heat lane)
    const glyph = lh;
    const numbers = Math.round(Math.max(String(lines.length).length, 5) * w.digit);
    const decorations = 10 + (o.folding ? 16 : 0);
    const contentLeft = glyph + numbers + decorations;
    const viewportColumn = Math.max(1, Math.floor((box.width - contentLeft - 14 - 2) / w.n));
    const column = o.wrap ? viewportColumn : -1;
    if (column < 0 && lines.some((s) => s.length > viewportColumn)) return null;      // it would scroll sideways
    // settings.js wrapIndent: a long line indented past half the width wraps from the left edge instead
    const leadOf = (s) => /^ */.exec(s)[0].length;
    const same = !lines.some((s) => s.length > viewportColumn && leadOf(s) < s.length && leadOf(s) > viewportColumn / 2);
    const wide = w.wide / w.n;                     // Monaco's columns for a wide character
    const rows = [];
    lines.forEach((s, li) => {
      const lead = leadOf(s);
      // Monaco's one cap: an indent that leaves no room for one wide character is none
      const indent = same && lead !== s.length && lead + wide <= column ? lead : 0;
      const cuts = [0].concat(breaksOf(s, column, indent) || [], [s.length]);
      for (let k = 0; k + 1 < cuts.length; k++) rows.push({ line: li, from: cuts[k], to: cuts[k + 1], indent: k ? indent : 0 });
    });
    const tokens = tokensOf(text, lines, o);
    const pairs = o.language === "cuda" && window.__cppConf ? window.__cppConf.brackets || [] : [];
    const levels = o.brackets ? bracketLevels(lines, tokens, pairs) : lines.map(() => new Map());
    if (!levels) return null;
    return { lines, tokens, rows, w, lh, glyph, numbers, decorations, contentLeft, column, same, levels,
             guides: o.guides ? guideLevels(lines, o.language === "plaintext") : lines.map(() => 0) };
  }

  // Each line's tokens, kept for the last text and grammar, since a load paints the same text more than once.
  let tokensFor = null;            // {text, grammar, tokens}
  function tokensOf(text, lines, o) {
    if (o.language !== "cuda") return lines.map(() => [[0, ""]]);
    if (tokensFor && tokensFor.text === text && tokensFor.grammar === o.grammar) return tokensFor.tokens;
    const lx = compile(o.grammar(), "cuda");
    let stack = [lx.start];
    const tokens = lines.map((s) => { const r = tokenizeLine(lx, s, stack); stack = r.stack; return r.tokens.length ? r.tokens : [[0, ""]]; });
    tokensFor = { text, grammar: o.grammar, tokens };
    return tokens;
  }

  function rgba(hex, alpha) {
    const v = parseInt(hex.replace("#", "").slice(0, 6), 16);
    return "rgba(" + (v >> 16) + ", " + ((v >> 8) & 255) + ", " + (v & 255) + ", " + alpha + ")";
  }

  // The view's colours, as one style element the page's CSP allows (style-src 'unsafe-inline').
  function paintCss(o, L) {
    const colours = o.theme.colors, b = o.base;
    // a theme's own line numbers and selection (settings.js EDITOR_COLOURS), else its base theme's
    const num = colours["editorLineNumber.foreground"] || b.lineNumber;
    const numActive = colours["editorLineNumber.activeForeground"] || b.lineNumberActive;
    const css = [
      ".src-early{background:" + colours["editor.background"] + ";" + fontCss(o.font) + "}",
      ".src-early .se-num{color:" + num + "}",
      ".src-early .se-num.se-active{color:" + numActive + "}",
      ".src-early .se-num.se-dim{color:" + rgba(num, 0.4) + "}",
      ".src-early .se-cur{background:" + (colours["editor.lineHighlightBackground"] || "transparent") + "}",
      ".src-early .se-guide{box-shadow:1px 0 0 0 " + b.guide + " inset;width:" + L.w.space + "px}",
      ".src-early ::selection{background:" + (colours["editor.selectionBackground"] || b.selection) + "}",
      ".src-early .se-b0{color:" + b.brackets[0] + "}", ".src-early .se-b1{color:" + b.brackets[1] + "}",
      ".src-early .se-b2{color:" + b.brackets[2] + "}", ".src-early .se-bx{color:" + UNEXPECTED_BRACKET + "}",
      ".src-early .se-slider{background:" + b.slider + "}",
    ].join("\n");
    if (!cssEl) { cssEl = document.createElement("style"); cssEl.id = "src-early-css"; document.head.appendChild(cssEl); }
    cssEl.textContent = css;
  }

  function rowHtml(o, L, row, r, colourOf) {
    const s = L.lines[row.line], lh = L.lh, top = PADDING_TOP + r * lh;
    let h = '<div class="se-row" data-line="' + (row.line + 1) + '" data-at="' + row.from + '" data-indent="' + row.indent +
      '" style="top:' + top + "px;height:" + lh + "px;line-height:" + lh + 'px">';
    if (row.line === 0 && o.cursorLine === "gutter") h += '<div class="se-cur" style="width:' + L.contentLeft + 'px"></div>';
    if (row.from === 0) {
      const last = row.line === L.lines.length - 1 && s === "" && L.lines.length > 1 && LINUX;
      // the page's own .active and .dim style other things, so these names are the view's own
      const cls = "se-num" + (LINUX && lh % 2 ? " se-odd" : "") + (row.line === 0 ? " se-active" : last ? " se-dim" : "");
      h += '<div class="' + cls + '" style="left:' + L.glyph + "px;width:" + L.numbers + 'px">' + (row.line + 1) + "</div>";
    }
    h += '<div class="se-content" style="left:' + L.contentLeft + 'px">';
    // Monaco draws no guide on a wrapped line's later rows when they start at the left edge (no wrapped indent)
    const guides = row.from > 0 && !row.indent ? 0 : L.guides[row.line];
    for (let g = 0; g < guides; g++)
      h += '<div class="se-guide" style="left:' + g * INDENT * L.w.space + 'px"></div>';
    h += '<span class="se-text">';
    if (row.indent) h += "<span>" + NBSP.repeat(row.indent) + "</span>";
    for (const [from, to, c, bracket] of spansOf(L, row, colourOf)) {
      const style = (bracket ? "" : "color:#" + c.fg + ";") + (c.style & 1 ? "font-style:italic;" : "") +
        (c.style & 2 ? "font-weight:bold;" : "") + (c.style & 4 ? "text-decoration:underline;text-underline-position:under" : "");
      h += "<span" + (bracket ? ' class="' + bracket + '"' : "") + ' style="' + style + '">' + esc(s.slice(from, to)) + "</span>";
    }
    return h + "</span></div></div>";
  }

  // A row's spans as Monaco's line renderer makes them, since a glyph can sit a fraction of a pixel apart across a
  // span's edge: neighbouring tokens of the same colour, style and kind are one (the tokenizer merges them), each
  // coloured bracket is one of its own, and none is longer than 50 characters. [[from, to, colour, bracket class]]
  const LONG_SPAN = 50;
  const kindOf = (type) => (/\b(comment|string|regex|regexp)\b/.exec(type) || ["", "other"])[1];
  function spansOf(L, row, colourOf) {
    const s = L.lines[row.line], toks = L.tokens[row.line], levels = L.levels[row.line];
    const runs = [];
    for (let k = 0; k < toks.length; k++) {
      const c = colourOf(toks[k][1]), kind = kindOf(toks[k][1]), last = runs[runs.length - 1];
      const end = k + 1 < toks.length ? toks[k + 1][0] : s.length;
      if (last && last.c.fg === c.fg && last.c.style === c.style && last.kind === kind) last.end = end;
      else runs.push({ start: toks[k][0], end, c, kind });
    }
    const out = [];
    const push = (from, to, c, bracket) => {
      for (let at = from; at < to; at += LONG_SPAN) out.push([at, Math.min(at + LONG_SPAN, to), c, bracket]);
    };
    for (const run of runs) {
      const from = Math.max(run.start, row.from), to = Math.min(run.end, row.to);
      let at = from;
      for (let i = from; i < to; i++) {
        if (!levels.has(i)) continue;
        if (i > at) push(at, i, run.c, "");
        const lv = levels.get(i);
        push(i, i + 1, run.c, lv < 0 ? "se-bx" : "se-b" + (lv % 3));
        at = i + 1;
      }
      if (to > at) push(at, to, run.c, "");
    }
    return out;
  }

  // Monaco's overview ruler at the right edge, with no decoration yet: the cursor's mark at line 1, then its border, a
  // one-pixel stroke down the left edge and along the top, drawn with the same canvas calls (DecorationsOverviewRuler).
  function paintRuler(v, o, L) {
    const ratio = window.devicePixelRatio || 1, width = 14, box = outer(v.host), height = box.height;
    const c = v.ruler;
    c.style.left = box.width - width + "px";
    c.style.width = width + "px";
    c.style.height = height + "px";
    c.width = width * ratio | 0;
    c.height = height * ratio | 0;
    const g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    const scale = c.height / Math.max(PADDING_TOP + L.rows.length * L.lh, height);
    const thick = 2 * ratio | 0, half = thick / 2 | 0;
    let y = PADDING_TOP * scale | 0;
    if (y < half) y = half; else if (y + half > c.height) y = c.height - half;
    g.fillStyle = o.base.rulerCursor;
    g.fillRect(1, y - half, c.width - 1, thick);
    g.beginPath();
    g.lineWidth = 1;
    g.strokeStyle = RULER_BORDER;
    g.moveTo(0, 0); g.lineTo(0, c.height);
    g.moveTo(1, 0); g.lineTo(c.width, 0);
    g.stroke();
  }

  // Monaco's vertical scrollbar thumb over the ruler, as its first layout reveals it (ScrollbarState: no arrows, at
  // least 20 px, placed by the scroll); Monaco fades its own out half a second after it has taken over.
  function placeSlider(v) {
    const s = v.slider, box = outer(v.host), size = PADDING_TOP + v.layout.rows.length * v.layout.lh;
    if (size <= box.height) { s.style.display = "none"; return; }
    const thumb = Math.max(20, Math.floor(box.height * box.height / size));
    const top = Math.round(v.scroller.scrollTop * (box.height - thumb) / (size - box.height));
    s.style.cssText = "display:block;left:" + (box.width - 14) + "px;top:" + top + "px;height:" + thumb + "px";
  }

  // The view never stops the page: a paint that throws removes it, and the pane waits for Monaco (the error is kept
  // for the tests, SrcEarly._error).
  let lastError = null;
  function paint() {
    try { paintNow(); } catch (e) { lastError = e; stepAside(); }
  }
  function paintNow() {
    const v = view;
    const o = looks(v.text, v.look);
    const L = o && layout(v.host, v.text, o);
    if (!L) { stepAside(); return; }
    const colourOf = tokenTheme(o.theme, o.base);
    const kept = v.layout && v.painted === v.text ? selection() : null;      // a repaint of the same text keeps it
    paintCss(o, L);
    v.o = o; v.layout = L; v.painted = v.text;
    v.lines.style.height = PADDING_TOP + L.rows.length * L.lh + "px";
    v.lines.innerHTML = L.rows.map((row, r) => rowHtml(o, L, row, r, colourOf)).join("");
    if (kept) select(kept);
    paintRuler(v, o, L);
    placeSlider(v);
    v.width = v.host.clientWidth;
    v.height = v.host.clientHeight;
  }

  // The 1-based line and column of a point in the view, or null when it is not on a row.
  function positionOf(node, offset) {
    const el = node.nodeType === 1 ? node : node.parentElement;
    const row = el && el.closest(".se-row");
    if (!row || !view || !view.lines.contains(row)) return null;
    const at = Number(row.dataset.at), line = Number(row.dataset.line);
    const text = row.querySelector(".se-text");
    if (!text || !text.contains(node)) return { line, column: at + 1 };
    const range = document.createRange();
    range.setStart(text, 0);
    range.setEnd(node, offset);
    return { line, column: at + Math.max(0, range.toString().length - Number(row.dataset.indent)) + 1 };
  }

  function selection() {
    const sel = document.getSelection();
    if (!sel || !sel.rangeCount || !view.scroller.contains(sel.anchorNode) || !view.scroller.contains(sel.focusNode)) return null;
    const a = positionOf(sel.anchorNode, sel.anchorOffset), f = positionOf(sel.focusNode, sel.focusOffset);
    return a && f ? { anchor: a, focus: f } : null;
  }

  // The DOM point of a 1-based line and column, the inverse of positionOf: on the last row of the line that starts at
  // or before the column.
  function pointAt(p) {
    let row = null;
    for (const r of view.lines.querySelectorAll('.se-row[data-line="' + p.line + '"]'))
      if (Number(r.dataset.at) <= p.column - 1) row = r;
    const text = row && row.querySelector(".se-text");
    if (!text) return null;
    let left = Number(row.dataset.indent) + p.column - 1 - Number(row.dataset.at);
    const walk = document.createTreeWalker(text, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (left <= n.length) return [n, left];
      left -= n.length;
    }
    return [text, text.childNodes.length];
  }

  function select(s) {
    const a = pointAt(s.anchor), f = pointAt(s.focus);
    if (a && f) document.getSelection().setBaseAndExtent(a[0], a[1], f[0], f[1]);
  }

  const offsetOf = (p) => view.layout.lines.slice(0, p.line - 1).reduce((n, s) => n + s.length + 1, 0) + p.column - 1;

  // The note stays two and a half seconds after the last refused key, even past the hand-over. A refused key also asks
  // for Monaco now, since the person wants the editor (srcview.js letMonacoRun), rather than after the SASS rows' paint.
  const NOTE_MS = 2500;
  const NOTES = { loading: "Not typed: the editor is still loading, and takes keys in a moment.",
                  readOnly: "Not typed: this file is read-only." };
  function note() {
    if (window.SrcView && SrcView.want) SrcView.want();
    const n = view.note;
    n.textContent = view.look.readOnly ? NOTES.readOnly : NOTES.loading;
    n.hidden = false;
    clearTimeout(n.timer);
    n.timer = setTimeout(() => { n.hidden = true; if (!view || view.note !== n) n.remove(); }, NOTE_MS);
  }

  // Keys that would edit in Monaco are refused, with the note, since the early view cannot keep them: a character
  // (an Option or AltGr one too), Enter, Tab, Backspace or Delete with any modifier, an IME's or a dead key, Alt with
  // an up or down arrow (Monaco moves or copies the line), and Monaco's editing shortcuts (paste, cut, undo, redo,
  // comment, indent, the Ctrl+K chords; Safari sends no paste or cut event to a box that cannot be edited). On a Mac
  // Monaco also keeps the Cocoa text keys, Ctrl with H, D, K, T, J or O (delete, transpose, join or break lines), and on
  // Linux Ctrl+Shift+A is its block comment. Keys that only move, select, copy or reach the browser go through, and
  // Tab in a read-only file moves on, as in Monaco.
  const EDIT_SHORTCUTS = new Set(["v", "x", "z", "y", "/", "[", "]", "k"]);
  const MAC_CTRL_EDITS = new Set(["h", "d", "k", "t", "j", "o"]);
  function refuses(e) {
    const k = e.key || "";
    if (e.isComposing || k === "Process" || k === "Dead" || e.keyCode === 229) return true;
    if (k === "Tab") return !view.look.readOnly;
    if (k === "Enter" || k === "Backspace" || k === "Delete") return true;
    if (e.altKey && (k === "ArrowUp" || k === "ArrowDown")) return true;
    if (k.length !== 1) return false;
    if (!e.ctrlKey && !e.metaKey) return true;
    if (e.ctrlKey && e.altKey && !e.metaKey) return true;
    const key = k.toLowerCase();
    if (MAC && e.ctrlKey && !e.metaKey && MAC_CTRL_EDITS.has(key)) return true;
    if (LINUX && e.ctrlKey && e.shiftKey && !e.metaKey && key === "a") return true;
    return EDIT_SHORTCUTS.has(key);
  }

  // Ctrl+A (Cmd+A on a Mac) selects the text, as in Monaco, not the whole page.
  function selectsAll(e) {
    return (e.key === "a" || e.key === "A") && (MAC ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey) &&
      !e.altKey && !e.shiftKey;
  }

  function onKey(e) {
    if (!view || !view.layout) return;
    if (selectsAll(e)) {
      e.preventDefault();
      e.stopPropagation();
      const rows = view.lines.querySelectorAll(".se-text");
      if (rows.length) document.getSelection().setBaseAndExtent(rows[0], 0, rows[rows.length - 1], rows[rows.length - 1].childNodes.length);
      return;
    }
    if (refuses(e)) { e.preventDefault(); e.stopPropagation(); note(); }
  }

  let pending = null;          // a show() that waits for the CUDA grammar: only the latest one paints
  let refreshing = 0;          // a frame's repaint after a setting changed
  let away = false;            // stayAway: the text changes as Monaco comes, so nothing shows before it
  let focusOwed = false;       // a view went away while it had the focus (a resize, a look it does not paint): the
                               // editor takes the focus when it comes, unless the person has put it elsewhere

  // Another part of the page puts other text in the editor as soon as it is ready (browserkernel.js: a visitor's
  // kept edit), so the early view steps aside until then rather than show text that changes under the person.
  function stayAway() {
    away = true;
    pending = null;
    stepAside();
  }

  // The view leaves the pane to Monaco before Monaco has drawn: Monaco is asked for now rather than after the SASS
  // rows' paint (srcview.js letMonacoRun), so the pane is not left empty meanwhile.
  function stepAside() {
    remove();
    if (window.SrcView && SrcView.want) SrcView.want();
  }

  // The fonts loaded after a measure: Monaco measures again, and so does the view.
  function fontsLoaded() {
    widths.clear();
    if (view) paint();
  }

  // A setting changed before Monaco came (theme, font, wrap, folding, guides, brackets, the light or dark of the
  // system): paint again if the look changed, or step aside when it is one the view does not paint.
  function refreshSoon() {
    if (!refreshing) refreshing = requestAnimationFrame(refresh);
  }
  const lookKey = (o) => JSON.stringify([o.theme, o.font, o.wrap, o.folding, o.guides, o.brackets, o.cursorLine]);
  function refresh() {
    refreshing = 0;
    if (!view || !view.o) return;
    const o = looks(view.text, view.look);
    if (!o) stepAside();
    else if (lookKey(o) !== lookKey(view.o)) paint();
  }

  function remove() {
    if (!view) return;
    const v = view;
    view = null;
    if (document.activeElement === v.scroller) focusOwed = true;
    v.watch.disconnect();
    v.unwatch();
    if (v.note.hidden) v.note.remove();          // a note still up stays its time over the editor
    v.root.remove();
    if (cssEl) { cssEl.remove(); cssEl = null; }
  }

  // Shows text in host as Monaco will draw it. look: {language, readOnly, grammar: () => the CUDA Monarch grammar}.
  function show(host, text, look) {
    if (!host || !window.KSettings || away) return;
    if (look.language === "cuda" && !window.__cppLang) {
      if (!pending) window.addEventListener("cpp-ready", () => {
        const p = pending;
        pending = null;
        if (p) show(p.host, p.text, p.look);
      }, { once: true });
      pending = { host, text, look };
      remove();                // another file's text (a plain one) must not stay under this file's tab meanwhile
      return;
    }
    pending = null;
    if (view && view.host === host) {
      // the same file again (a reply that opens it once more) keeps its place, selection and paint
      if (view.text === text && view.look.language === look.language && view.look.readOnly === look.readOnly) return;
      if (view.text !== text) { view.scroller.scrollTop = 0; view.scroller.scrollLeft = 0; }
      view.text = text; view.look = look;
      paint();
      return;
    }
    remove();
    const root = document.createElement("div");
    root.className = "src-early";
    root.innerHTML = '<div class="se-scroll" tabindex="0" role="textbox" aria-readonly="true" aria-multiline="true"' +
      ' aria-label="Source, read-only until the editor has loaded"><div class="se-lines"></div></div>' +
      '<canvas class="se-ruler" aria-hidden="true"></canvas><div class="se-slider" aria-hidden="true"></div>';
    // the note is the page's, beside the view: it takes the page's UI scale, and outlives the view by its time
    const tip = document.createElement("div");
    tip.className = "se-note";
    tip.setAttribute("role", "status");
    tip.hidden = true;
    host.append(root, tip);
    const scroller = root.firstChild;
    view = { host, root, scroller, lines: scroller.firstChild, ruler: root.children[1], slider: root.children[2],
             note: tip, text, look };
    scroller.addEventListener("scroll", () => { if (view && view.layout) placeSlider(view); }, { passive: true });
    scroller.addEventListener("keydown", onKey);
    for (const kind of ["paste", "cut"])
      scroller.addEventListener(kind, (e) => { e.preventDefault(); e.stopPropagation(); if (view) note(); });
    // a copy gives the text as Monaco would, not the rows' no-break spaces; a selection that ends off the rows (a drag
    // past the last one) gives what the browser selected, with plain spaces
    scroller.addEventListener("copy", (e) => {
      if (!view || !view.layout || !e.clipboardData) return;
      const s = selection(), sel = document.getSelection();
      let text;
      if (s) {
        const a = offsetOf(s.anchor), f = offsetOf(s.focus);
        text = view.layout.lines.join("\n").slice(Math.min(a, f), Math.max(a, f));
      } else if (sel && view.scroller.contains(sel.anchorNode)) {
        text = String(sel).split(NBSP).join(" ");
      } else return;
      e.clipboardData.setData("text/plain", text);
      e.preventDefault();
    });
    view.watch = new ResizeObserver(() => {
      if (view && (view.host.clientWidth !== view.width || view.host.clientHeight !== view.height)) paint();
    });
    view.watch.observe(host);
    const unsubscribe = KSettings.onAny(refreshSoon);
    const system = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;
    if (system) system.addEventListener("change", refreshSoon);
    if (document.fonts) document.fonts.addEventListener("loadingdone", fontsLoaded);
    view.unwatch = () => {
      unsubscribe();
      if (system) system.removeEventListener("change", refreshSoon);
      if (document.fonts) document.fonts.removeEventListener("loadingdone", fontsLoaded);
    };
    paint();
  }

  // Monaco is ready and its ready callbacks have opened the file: carry the scroll position and the selection to it
  // when it shows the same text (another file may have come first), and the focus in any case. From then on every
  // click, wheel and key is the editor's; the view stays only until the editor has drawn (two frames). A view that went
  // away earlier while it had the focus leaves it owed to the editor, unless the person has put it elsewhere since.
  function handOver(editor, MO) {
    pending = null;
    away = false;
    const owed = focusOwed && (!document.activeElement || document.activeElement === document.body);
    focusOwed = false;
    const v = view, focused = owed || (!!v && document.activeElement === v.scroller);
    if (v) {
      v.root.style.pointerEvents = "none";
      v.scroller.removeAttribute("tabindex");    // nor can Tab land in it while it waits
      requestAnimationFrame(() => requestAnimationFrame(() => { if (view === v) remove(); }));
    }
    try {
      const m = editor.getModel();
      if (v && v.layout && m && m.getValue() === v.layout.lines.join(m.getEOL())) {
        editor.setScrollPosition({ scrollTop: v.scroller.scrollTop, scrollLeft: v.scroller.scrollLeft });
        const s = selection();
        if (s && (focused || s.anchor.line !== s.focus.line || s.anchor.column !== s.focus.column))
          editor.setSelection(new MO.Selection(s.anchor.line, s.anchor.column, s.focus.line, s.focus.column));
      }
      if (focused) editor.focus();
    } catch (e) { lastError = e; }
  }

  window.SrcEarly = {
    show, handOver, remove, stayAway,
    shown: () => !!(view && view.layout),
    // test hooks: the text shown, its font size, the layout the view painted, and the grammar's tokens of a text
    _text: () => view && view.text,
    _fontSize: () => view && view.o && view.o.font.size,
    _error: () => lastError && String(lastError.stack || lastError),
    _layout: () => view && view.layout && {
      lineHeight: view.layout.lh, contentLeft: view.layout.contentLeft, lineNumbersWidth: view.layout.numbers,
      glyphMarginWidth: view.layout.glyph, decorationsWidth: view.layout.decorations, wrappingColumn: view.layout.column,
      wrappingIndent: view.layout.same ? "same" : "none", rows: view.layout.rows.length,
    },
    _tokens: (text, grammar) => {
      const lx = compile(grammar, "cuda");
      let stack = [lx.start];
      return text.split(/\r\n|\r|\n/).map((s) => { const r = tokenizeLine(lx, s, stack); stack = r.stack; return r.tokens; });
    },
  };
})();
