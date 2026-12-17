"use strict";
// The Welcome of a self-hosted studio and the public introduction (www.cudaexplorer.com's Welcome) that its footer's
// button shows in its place, as the real welcome.js reads both from the shipped first_words.md and draws them over a
// stub page. The self-hosted text opens with the repository, the ISA viewer and the wiki, in that order. The public
// text keeps its numbered list, picture, folded sections, small words and star tooltip, and holds no block that shows
// only on the public server. A line led by the ISA viewer's link goes when there is no viewer.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");
const FILE = fs.readFileSync(path.join(WEBUI, "first_words.md"), "utf8");

// a stub element that keeps what welcome.js draws: its tag, class, html and children
function el(tag) {
  const e = { tag, children: [], className: "", innerHTML: "", dataset: {}, parentNode: null,
           classList: { contains: () => false, add(c) { e.className += " " + c; }, remove() {}, toggle() {} },
           appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
           removeChild(c) { this.children = this.children.filter((x) => x !== c); return c; },
           addEventListener() {}, setAttribute() {}, querySelector: () => null, querySelectorAll: () => [] };
  return e;
}
function welcome(viewer) {
  const c = { console, URL, setTimeout, clearTimeout, performance: { now: () => 0 },
    location: { href: "http://127.0.0.1:8764/index.html", origin: "http://127.0.0.1:8764", hash: "", search: "" },
    addEventListener() {}, navigator: { userAgent: "node", platform: "Linux" },
    localStorage: { getItem: () => null, setItem() {} }, sessionStorage: { getItem: () => null, setItem() {} },
    Panes: { preview: () => false, sassIsaBase: () => (viewer ? "http://127.0.0.1:8765/" : "") },
    document: { readyState: "loading", addEventListener() {}, createElement: el, getElementById: () => null,
                querySelector: () => null, querySelectorAll: () => [], body: el("body"),
                documentElement: { getAttribute: () => null } } };
  c.window = c;
  vm.createContext(c);
  vm.runInContext(fs.readFileSync(path.join(WEBUI, "welcome.js"), "utf8"), c, { filename: "welcome.js" });
  return c.KWelcome;
}
// every drawn element as "tag.class: html", depth first, so a test can find what it drew and in which order
function flat(root) {
  const out = [];
  const walk = (e) => { out.push(e.tag + "." + e.className + ": " + e.innerHTML); e.children.forEach(walk); };
  root.children.forEach(walk);
  return out;
}

const W = welcome(true);
const own = W.parse(W.sectionOf(FILE, "Welcome")), intro = W.parse(W.sectionOf(FILE, "Public introduction"));

// the self-hosted Welcome: its own title and notice, and the three lines in order at the top of its text
assert.strictEqual(own.title, "Welcome to CUDA Explorer");
assert.strictEqual(own.notice, "This is a self-hosted workspace.");
const ownText = flat(W.render(own));
const top = ownText.slice(0, 3);
assert.ok(top[0].startsWith('p.: <a href="https://github.com/ademeure/cudaexplorer-wip" '), top[0]);
assert.ok(top[1].startsWith('p.: <a href="http://127.0.0.1:8765/" '), top[1]);
assert.ok(top[2].includes("Read the GPU microarchitecture wiki</a> for instruction timing"), top[2]);
// Vera Rubin's line stands alone, above the line on Modal's charges
const rubin = ownText.indexOf("p.: Vera Rubin supports CUDA compilation and disassembly only.");
assert.ok(rubin > 0 && ownText[rubin + 1] === "p.: Modal charges the owner for CPU and GPU work.", ownText);
// without an ISA viewer the line it leads goes, and the wiki's line follows the repository's
const bare = welcome(false), bareText = flat(bare.render(own));
assert.ok(bareText[0].includes("cudaexplorer-wip") && bareText[1].includes("microarchitecture wiki"), bareText);
assert.ok(!bareText.join("\n").includes("ISA Viewer"), bareText);

// the public introduction: its own title, and a notice that says whose text it is in place of the public server's
assert.strictEqual(intro.title, "Welcome to CUDA Explorer [BETA]");
assert.strictEqual(intro.notice, "This is the introduction of www.cudaexplorer.com.");
const introText = flat(W.render(intro)).join("\n");
for (const part of ["ol.: ", "figure.ks-wc-shot: ", "details.ks-wc-fold: ", "h3.: Discover More",
                    '<small class="ks-wc-small">', 'class="ks-wc-ast-btn"', "Discover the secrets of NVIDIA",
                    "Hover over individual sub-expressions"])
  assert.ok(introText.includes(part), part);
assert.ok(introText.includes('href="https://github.com/ademeure/cudaexplorer-wip/tree/main/uarch-wiki"'));
assert.ok(introText.includes("you can compile your kernels. Your kernels will not be looked at"), introText);
// nothing that shows only there, needs its values, or points at the repository that is still empty
for (const word of ["Please do not share", "Register", "{gpu", "{idle}", "{size}", "{login}", "Data &amp; Privacy",
                    "github.com/ademeure/cudaexplorer/", "github.com/ademeure/cudaexplorer\""])
  assert.ok(!introText.includes(word), word);
const raw = W.sectionOf(FILE, "Public introduction");
for (const block of ["register", "preview", "compile-only", "workspace"])
  assert.ok(!raw.includes(":::" + block), block);

// each section ends at the next message's heading
assert.ok(!W.sectionOf(FILE, "Welcome").includes("CUDA Explorer is the world's"));
assert.ok(!W.sectionOf(FILE, "Public introduction").includes("About CUDA Explorer"));
assert.strictEqual(W.sectionOf("# Welcome\nhi\n", "Public introduction"), "");
console.log("ok");
