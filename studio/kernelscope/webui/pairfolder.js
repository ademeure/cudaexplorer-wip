"use strict";
// window.PairFolder: the agent folder's own files, the half of pairing that is not the file watch (docs/FILE_WATCH.md
// "Pair in a folder" and "The agent folder", docs/PAIR_LOOP.md). It reads and checks the folder's manifests
// (kscope-project.json, which Pair in a folder writes, and kscope-workspace.json, which New › Agent workspace writes),
// writes a kernel's project, guide and manifest into a folder, opens or makes the folder's kernel, makes an agent
// workspace, keeps the manifest following the kernel, and asks before Stop when typing would stay behind. filewatch.js
// attaches the folder as a watch source (its go, the rows of its manifest's files and the order they are read in).
// index.html loads this file before filewatch.js, which makes one with PairFolder.create(ctx). ctx is the whole
// interface from here to the watch:
//   doc()                  the document on screen: {name, gen}, gen moving on at each switch
//   pair()                 the attached agent folder ({name, handle, perm, project}), or null
//   attach(dir, opts)      attach `dir` as the agent folder (opts.seeds: files a pass just wrote, in sync)
//   detach()               let the agent folder go (Stop)
//   loadDoc()              read the document on screen again after a switch
//   docFiles()             the document's source files: {files: [{tab, rel, text}], lost}
//   newPass(), passLive(op) start a folder pass (it replaces a save's question) and check it is still the newest
//   writeProject(dir, gen, op)  write the kernel's project into `dir` (the save pass, as a pair's)
//   passWarn(text)         the warning line of a folder pass (the next pass takes it down)
//   warn(text)             the watch's warning line
//   paint()                repaint the watch's button and popover
//   unsaved()              the folder's rows whose typing the folder does not hold yet (names)
//   writeBack()            write that typing back now
// The folder file helpers (`io`) and the pure parts (`logic`, which node runs) need no ctx.
(function () {
  // the menu item the notes send a person to
  const PAIR_ITEM = "Pair in a folder" + /* not a wait: a menu item's name. */ "…";
  const basename = (p) => {
    const s = String(p == null ? "" : p);
    const i = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
    return i < 0 ? s : s.slice(i + 1);
  };
  // LF space: Monaco keeps one end-of-line per model, so a CRLF file and its LF twin are the same text.
  const norm = (t) => String(t == null ? "" : t).replace(/\r\n?/g, "\n");

  const WORKSPACE_FILE = "kscope-workspace.json";
  const PROJECT_FILE = "kscope-project.json", PROJECT_SCHEMA = "kscope-project@1";
  // the names the pair itself writes in the folder: no source may take one
  const PAIR_NAMES = new Set(["go", PROJECT_FILE, WORKSPACE_FILE, "kscope-state.json", "kscope-extra.json", "kscope-history",
                              "kscope-results", "kscope-guide.md", "kscope-sass-reference.txt",
                              "kscope-sass-atlas.md", "kgo.py"]);
  const relOk = (p) => typeof p === "string" && !!p && !p.startsWith("/") && !p.includes("\\") &&
    p.split("/").every(x => x && x !== "." && x !== "..");
  // A workspace binding as the folder holds it (`text`), or why it is refused (thrown). `here()`: this KernelScope's
  // address, since a binding made by another deployment is refused.
  function checkWorkspace(text, here) {
    let m;
    try { m = JSON.parse(text); } catch (e) { throw new Error("Invalid " + WORKSPACE_FILE); }
    if (m.schema !== "kscope-workspace@1" || typeof m.project !== "string" || typeof m.name !== "string" ||
        !Array.isArray(m.files) || !m.files.every(relOk))
      throw new Error("Invalid workspace binding");
    if (m.server && m.server !== here())
      throw new Error("This folder belongs to another CUDA Explorer deployment");
    return m;
  }
  // A project manifest as the folder holds it (`text`), or why it is refused (thrown).
  function checkProject(text) {
    let m;
    try { m = JSON.parse(text); } catch (e) { throw new Error(`The folder's ${PROJECT_FILE} is not valid JSON`); }
    if (!m || m.schema !== PROJECT_SCHEMA || typeof m.file !== "string" || !/\.json$/.test(m.file) ||
        !Array.isArray(m.files) || !m.files.length || !m.files.every(relOk) ||
        (m.plans != null && (typeof m.plans !== "object" || !Object.values(m.plans).every(p => p && relOk(p.file)))))
      throw new Error(`The folder's ${PROJECT_FILE} does not name a kernel and its files`);
    return m;
  }
  // A kernel of a project of its own (not a scratch kernel): its folder holds the whole project, every file a tab.
  const ofProject = (m) => !!(m && m.project && m.project !== "scratch" && m.target);
  const kernelWord = (m) => String(m.kernel || m.file.replace(/\.json$/, ""));
  // the GPU a made kernel builds for: the manifest's arch, else its GPU
  const gpuOf = (m) => (m.arch ? { arch: m.arch } : m.gpu_type ? { gpu_type: m.gpu_type } : {});
  const spoke = (b) => !!b && Object.keys(b).some(k => b[k] != null);
  // The record stores its defines as NAME=value tokens; an edit names them {NAME: value} (NAME alone: null).
  function recordEdit(build) {
    const edit = Object.assign({}, build);
    if (Array.isArray(edit.defines)) {
      const d = {};
      edit.defines.forEach((t) => { const i = String(t).indexOf("="); d[i < 0 ? t : t.slice(0, i)] = i < 0 ? null : t.slice(i + 1); });
      edit.defines = d;
    }
    return edit;
  }

  // The agent's guide (docs/PAIR_LOOP.md "The agent's guide"): webui/pairguide.md with the kernel's facts in its
  // {{name}} slots. `f` is the folder's manifest or the workspace's: kernel, function, files, plans ({function: {file}}),
  // gpu_type and arch; `at` is this KernelScope's address.
  function guideText(template, f, at) {
    f = f || {};
    const code = (v) => "`" + String(v).replace(/`/g, "'") + "`";
    const plans = Object.keys(f.plans || {}).map(fn => code(f.plans[fn].file) + " (" + code(fn) + ")");
    const facts = {
      kernel: f.kernel ? code(f.kernel) : "not named yet",
      function: f.function ? code(f.function) : "not chosen yet",
      files: (f.files || []).map(code).join(", ") || "none yet",
      plans: plans.join(", ") || "none saved yet: write `launch.toml` and send it with `\"plan\": \"launch.toml\"`",
      gpu: globalThis.Panes?.cpuOnlyNow?.() ? "CPU builds only" + (f.arch ? " for " + code(f.arch) : "")
        : f.gpu_type ? code(f.gpu_type) + (f.arch ? " (arch " + code(f.arch) + ")" : "") : "the page's default GPU",
      kscope: at || "the page's address",
    };
    return String(template).replace(/\{\{(\w+)\}\}/g, (m, k) => (Object.prototype.hasOwnProperty.call(facts, k) ? facts[k] : m));
  }

  // A person's file as text, only when it is UTF-8: the page's one reader of a file it shows, builds, sends or
  // writes back (the watch, the agent folder, bulk import). File.text() puts U+FFFD in place of a byte UTF-8 cannot
  // read, so the page would take a text the person never wrote. A file that is not UTF-8 throws an Error named
  // SourceNotUtf8 whose words name it (`name`, else the file's own), and the line, byte offset and value of its first
  // such byte, as the serve's refusal does (source_text.py), and say to save it as UTF-8. A real File always has
  // arrayBuffer(); a test's fake file with only text() is read through that.
  async function utf8FileText(file, name) {
    if (typeof file.arrayBuffer !== "function") return file.text();
    const bytes = new Uint8Array(await file.arrayBuffer());
    try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
    catch (err) { throw notUtf8(name || file.name || "the file", bytes); }
  }
  function notUtf8(name, bytes) {
    const at = firstNonUtf8(bytes);
    let line = 1;                        // CR, LF and CRLF each end one line, as source_text.py counts them
    for (let i = 0; i < at; i++) if (bytes[i] === 10 || (bytes[i] === 13 && bytes[i + 1] !== 10)) line++;
    const where = at < 0 ? "" : `: its first byte that UTF-8 cannot read is 0x${bytes[at].toString(16).padStart(2, "0")}, ` +
      `on line ${line} at byte offset ${at} of the file`;
    const err = new Error(`${name} is not UTF-8 text${where}. The page took none of its text, so it changed nothing. ` +
      "Save the file as UTF-8 to load it.");
    err.name = "SourceNotUtf8";
    err.bytes = bytes;                   // (unreadableOf tells two such files apart by them)
    return err;
  }
  // The offset of the first byte of the first sequence UTF-8 cannot read (Python's UnicodeDecodeError.start), or -1.
  function firstNonUtf8(b) {
    for (let i = 0; i < b.length;) {
      const c = b[i];
      if (c < 0x80) { i++; continue; }
      const more = c >= 0xc2 && c <= 0xdf ? 1 : c >= 0xe0 && c <= 0xef ? 2 : c >= 0xf0 && c <= 0xf4 ? 3 : 0;
      if (!more) return i;
      // the second byte's range excludes overlong forms and surrogates
      const lo = c === 0xe0 ? 0xa0 : c === 0xf0 ? 0x90 : 0x80, hi = c === 0xed ? 0x9f : c === 0xf4 ? 0x8f : 0xbf;
      if (!(b[i + 1] >= lo && b[i + 1] <= hi)) return i;
      for (let k = 2; k <= more; k++) if (!(b[i + k] >= 0x80 && b[i + k] <= 0xbf)) return i;
      i += more + 1;
    }
    return -1;
  }

  // (basename, norm and PAIR_NAMES are filewatch.js's too, and relOk, PAIR_NAMES and ofProject pairloop.js's go add;
  // utf8FileText is every page file read's, srctransfer.js's too)
  const logic = { basename, norm, PAIR_NAMES, relOk, ofProject, checkWorkspace, checkProject, guideText, recordEdit, spoke,
                  utf8FileText };
  const API = { logic };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window === "undefined") return;

  // The folder's files, for this module and the watch's Save to a folder alike.
  async function folderOf(root, rel, create) {
    let d = root;
    for (const part of rel.split("/").slice(0, -1)) d = await d.getDirectoryHandle(part, { create });
    return d;
  }
  // The folder's file at `rel` as text, or null when it is not there. A read that fails throws, and so does a file
  // that is not UTF-8, with utf8FileText's words.
  async function folderSource(dir, rel) {
    try {
      const fh = await (await folderOf(dir, rel, false)).getFileHandle(basename(rel));
      return norm(await utf8FileText(await fh.getFile(), rel));
    } catch (e) { if (e && e.name === "NotFoundError") return null; throw e; }
  }
  // A file the folder holds but the page cannot read counts as other text, so it is never written over unasked. One that
  // is not UTF-8 reads as UNREADABLE and its bytes, one character each, so two versions of it never compare equal and a
  // save's look before it writes still sees the file change; a read that failed otherwise is UNREADABLE alone.
  // isUnreadable tells either from a text.
  const UNREADABLE = "\u0000unreadable";
  const isUnreadable = (t) => typeof t === "string" && t.startsWith(UNREADABLE);
  function unreadableOf(err) {
    const b = err && err.name === "SourceNotUtf8" ? err.bytes : null;
    if (!b) return UNREADABLE;
    let s = UNREADABLE + "\u0000";
    for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode.apply(null, b.subarray(i, i + 32768));
    return s;
  }
  async function folderText(dir, rel) {
    try { return await folderSource(dir, rel); } catch (e) { return unreadableOf(e); }
  }
  async function writeFile(dir, path, text) {
    const parent = await folderOf(dir, path, true), fh = await parent.getFileHandle(basename(path), { create: true });
    const w = await fh.createWritable(); await w.write(text); await w.close();
  }
  async function writeMissing(dir, path, text) {
    if (await folderText(dir, path) !== null) return;
    await writeFile(dir, path, text);
  }
  const io = { folderOf, folderText, isUnreadable, unreadableOf };

  const DIR_OK = typeof window.showDirectoryPicker === "function";
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));

  function create(ctx) {
    const readWorkspace = async (dir) => {
      const text = await folderText(dir, WORKSPACE_FILE);
      return text === null ? null : checkWorkspace(text, () => new URL(".", location.href).href);
    };
    async function readProject(dir) {
      const text = await folderText(dir, PROJECT_FILE);
      if (text === null) return null;
      if (isUnreadable(text)) throw new Error(`The folder's ${PROJECT_FILE} cannot be read`);
      return checkProject(text);
    }
    // The folder's manifests, as an attach reads them: {binding, project}, the workspace binding, else the project
    // manifest (thrown: why a manifest the folder holds is refused). With neither, `gone` says the folder itself cannot
    // be read now (moved, renamed, or on a drive that is not there), so it is not known to lack them.
    async function manifests(dir) {
      const binding = await readWorkspace(dir);
      const project = binding ? null : await readProject(dir);
      return { binding, project, gone: !binding && !project && !(await readable(dir)) };
    }
    async function readable(dir) {
      try { await dir.values().next(); return true; } catch (e) { return false; }
    }
    // Why the folder (its manifests `m`) may not attach to the document on screen ({why, lasting}), or null. A lasting
    // refusal never ends by itself: a folder with neither manifest (one paired before Pair in a folder wrote
    // kscope-project.json) names no files to watch, and pairing it again writes the manifest. A folder that cannot be
    // read now is tried again on the next load.
    function refusal(m, dir) {
      const { binding, project } = m, subject = window.KSubject?.current?.();
      const name = dir.name ? dir.name + "/" : "the folder";
      if (binding && (binding.name !== window.LiveEdit?.artifactName?.() ||
          binding.project !== subject?.project || binding.target !== subject?.target))
        return { why: "This folder belongs to " + binding.project + "; open it through Agent workspace" };
      if (project && !projectHere(project))
        return { why: "This folder holds the project of " + kernelWord(project) + ": pick it under Agent to open it" };
      if (!binding && !project)
        return m.gone ? { why: name + " cannot be read; pick it again with " + PAIR_ITEM + " if it moved" }
                      : { why: "Pair " + name + " again with " + PAIR_ITEM, lasting: true };
      return null;
    }
    // The folder's kernel is the one on screen: the same project target, file or working name.
    const projectHere = (m) => {
      const c = window.KSubject?.current?.() || {};
      if (!m) return false;
      if (ofProject(m)) return c.project === m.project && c.target === m.target;
      return m.file === c.file || (!!m.kernel && m.kernel === ctx.doc().name);
    };

    async function workspacePost(body) {
      const r = await Panes.httpPost("api/agent_workspace", body);
      if (!r.json?.ok) throw new Error(r.json?.error || "Could not prepare the workspace");
      return r.json;
    }
    async function completeWorkspace(dir, result) {
      for (const f of result.view.files) await writeMissing(dir, f.path, f.orig_source);
      await writeMissing(dir, "go", "");
      await writeMissing(dir, "launch.toml", "# The launch plan: the real problem size, grid, block, inputs and expected outputs.\n# Save it with go: {\"id\": \"<new id>\", \"plan\": \"launch.toml\"}. GPU requests refuse until it is saved.\n");
      await dir.getDirectoryHandle("kscope-history", { create: true });
      const w = result.manifest;
      return writeGuide(dir, { kernel: w.name, function: w.function, files: w.files, gpu_type: w.gpu_type,
                               plans: w.function ? { [w.function]: { file: "launch.toml" } } : {} });
    }
    async function openWorkspace(dir, result) {
      const local = await readWorkspace(dir);
      const r = result || await workspacePost({ id: local.project });
      if (!local || local.name !== r.manifest.name || local.target !== r.manifest.target ||
          local.main !== r.manifest.main || local.function !== r.manifest.function ||
          JSON.stringify(local.files) !== JSON.stringify(r.manifest.files))
        throw new Error("The folder binding differs from the saved project; no files were changed");
      const missed = await completeWorkspace(dir, r);
      await AppLive.refreshIndex();
      await AppLive.refreshSubjects();
      if (KSubject.current().file !== local.name + ".json") {
        await new Promise((resolve, reject) => {
          const done = (error) => { clearTimeout(timer); document.removeEventListener("kscope:subject", ready);
            error ? reject(error) : resolve(); };
          const ready = e => { if (e.detail?.phase !== "prepare" && e.detail?.file === local.name + ".json") done(); };
          const timer = setTimeout(() => done(new Error("The workspace could not be opened")), 30000);
          document.addEventListener("kscope:subject", ready);
          if (!KSubject.navigate({ project: r.manifest.project, target: r.manifest.target }))
            done(new Error("The workspace is missing from the project catalog"));
        });
      }
      await ctx.loadDoc();
      await attach(dir);
      if (missed && ctx.pair()?.handle === dir) sayToo(missed);
    }
    // One user gesture grants a directory. The browser owns that grant; MCP never receives a local path or handle.
    function createWorkspace() {
      if (!DIR_OK) { ctx.warn("Agent workspaces need a browser with folder access (Chrome or Edge)"); return; }
      let dlg = document.getElementById("fwWorkspace");
      if (!dlg) {
        dlg = document.createElement("dialog"); dlg.id = "fwWorkspace"; dlg.className = "kc-dlg";
        dlg.innerHTML = `<form method="dialog" class="kc-frame">
          <div class="kc-head"><h2>Agent workspace</h2><button aria-label="Close">✕</button></div>
          <div class="kc-body" data-not-setting="the inputs of the workspace setup">
            <p>Choose an empty local directory, or use New Folder in the picker. An existing workspace opens as it is.</p>
            <label class="kc-lbl">Name <input class="kc-input" id="fwWorkspaceName" value="my_kernel" required></label>
            <label class="kc-lbl">Start from <select id="fwWorkspaceSeed"><option value="minimal">Minimal CUDA kernel</option>
              <option value="current">Current source files</option></select></label>
            <label class="kc-lbl">CUDA entry <input class="kc-input" id="fwWorkspaceFunction" placeholder="defaults to name"></label>
            <label class="kc-lbl">GPU <input class="kc-input" id="fwWorkspaceGpu" required></label>
            <p>Setup builds nothing. The folder gets the source, a launch-plan guide, a go file and the workspace binding.
              Then your agent edits the files, writes its requests to go, and reads the results in kscope-state.json and
              kscope-history/.</p>
            <p id="fwWorkspaceStatus" role="status"></p>
          </div><div class="kc-foot"><button type="button" class="kc-btn" id="fwWorkspaceChoose">Choose folder and start</button></div>
        </form>`;
        document.body.appendChild(dlg);
        dlg.querySelector("#fwWorkspaceSeed").onchange = e => {
          dlg.querySelector("#fwWorkspaceFunction").value = e.target.value === "current"
            ? window.AppLive?.func?.() || "" : "";
        };
        dlg.querySelector("#fwWorkspaceChoose").onclick = async () => {
          const status = dlg.querySelector("#fwWorkspaceStatus"), button = dlg.querySelector("#fwWorkspaceChoose");
          let dir;
          try {
            dir = await window.showDirectoryPicker({ id: "kscope-workspace", mode: "readwrite" });
            button.disabled = true;
            const existing = await readWorkspace(dir);
            if (existing) { await openWorkspace(dir); dlg.close(); return; }
            // No overwrite prompts after project creation: an empty directory is a clear, recoverable starting point.
            for await (const entry of dir.values()) if (entry.name !== ".DS_Store")
              throw new Error("Choose an empty directory or an existing agent workspace");
            const name = dlg.querySelector("#fwWorkspaceName").value.trim();
            const body = { name, gpu_type: dlg.querySelector("#fwWorkspaceGpu").value.trim(),
              function: dlg.querySelector("#fwWorkspaceFunction").value.trim() || name.replace(/-/g, "_") };
            if (dlg.querySelector("#fwWorkspaceSeed").value === "current") {
              const fs = ctx.docFiles();
              if (!fs.files.length || fs.lost.length) throw new Error("The current source files cannot be exported");
              body.files = Object.fromEntries(fs.files.map(f => [f.rel, f.text])); body.main = fs.files[0].rel;
            }
            KElapsed.show(status, "Preparing project…", true, performance.now());
            const r = await workspacePost(body);
            const manifest = Object.assign({}, r.manifest, { server: new URL(".", location.href).href });
            // The binding identifies the retained project even if setup is interrupted. Reopening fills only missing files.
            await writeMissing(dir, WORKSPACE_FILE, JSON.stringify(manifest, null, 2) + "\n");
            await openWorkspace(dir, r);
            dlg.close();
          } catch (e) { if (e.name !== "AbortError") status.textContent = e.message || String(e); }
          finally { button.disabled = false; }
        };
      }
      dlg.querySelector("#fwWorkspaceGpu").value = window.Boundary?.defaultGpuType?.() || "";
      dlg.querySelector("#fwWorkspaceStatus").textContent = "";
      dlg.showModal();
    }

    // Pair in a folder (docs/FILE_WATCH.md "Pair in a folder"): the one pick under Agent. A folder whose manifest
    // (kscope-project.json) names a kernel opens that kernel, made from the folder when this store lacks it, and pairs
    // there. Any other folder gets this kernel's project first: every source tab, the saved launch plans and the
    // manifest. The folder keeps all of it, so Stop leaves it whole and the same pick resumes later, from any kernel.
    // A pick under way says what it does in the Agent row, where the folder's name goes next; a switch of documents keeps it.
    let folderBusy = null;               // {op, name, what, at}
    function busy(op, dir, what) {
      folderBusy = what ? { op, name: (dir && dir.name) || "folder", what, at: performance.now() } : null;
      ctx.paint();
      // A pick ends here by either route, its own (pairFolder) or the person's answer to its question (filewatch.js
      // answerPass), after the pass has written its own words over the line: what the pass could not write into the
      // folder it paired is said beside them, for that folder and document still.
      const m = passMissed;
      if (what || !m || m.op !== op) return;
      passMissed = null;
      if (ctx.passLive(op) && m.gen === ctx.doc().gen && ctx.pair()?.handle === m.dir) sayToo(m.text);
    }
    // The launch plans this kernel saved, as files for its folder: the plan of the function on screen is launch.toml (the
    // file a go's "plan" names), each other function's is launch.<function>.toml (.py for a Python plan).
    // Every function of the artifact on screen: a slice holds one, and names the rest (AppLive.funcs).
    const kernelFuncs = () => window.AppLive?.funcs?.() || [];
    async function planFiles(name) {
      const fn = window.AppLive?.func?.() || null;
      const fns = kernelFuncs().slice().sort((a, b) => (a === fn ? -1 : b === fn ? 1 : 0));
      const files = [], index = {};
      for (const f of fns) {
        let j = null;
        try { j = (await Panes.httpPost("api/plan", { name, function: f })).json; } catch (e) { j = null; }
        // (a project target's build reads its target's plan: that plan is saved there again)
        if (!j || !j.ok || !(j.exists || j.inherited) || j.generated || typeof j.source !== "string") continue;
        const ext = j.format === "python" ? ".py" : ".toml";
        const rel = (f === fn ? "launch" : "launch." + f) + ext;
        files.push({ rel, text: norm(j.source), plan: true });
        index[f] = Object.assign({ file: rel, format: j.format || "toml" }, j.inherited ? { target_plan: true } : {});
      }
      return { files, index };
    }
    // What the manifest says of the kernel now: who it is, how it builds, and its state.
    async function manifestFacts(name, version) {
      const subj = window.KSubject?.current?.() || {}, art = window.AppLive?.artifact?.();
      let spec = null;
      try { spec = (await Panes.httpPost("api/launch_spec", { name })).json; } catch (e) { spec = null; }
      const ok = !!(spec && spec.ok);
      const facts = {
        kernel: name, file: subj.file || art?.file || name + ".json",
        project: subj.project || null, target: subj.target || null,
        function: window.AppLive?.func?.() || null,
        // the GPU this kernel's builds go to (its plan's pin, its project's GPU, the page's pick), and its arch
        gpu_type: window.Boundary?.buildGpu?.(art?.data?.arch || null, name) || window.Boundary?.defaultGpuType?.() || null,
        arch: art?.data?.arch || null,
        build: ok ? (spec.build || {}) : null, nvcc_flags: ok ? (spec.nvcc_flags || null) : null,
        state: { version: version || null, written: new Date().toISOString() },
      };
      // a project's own document, less its files (the folder holds them): its targets, GPU and extra data
      if (ofProject(facts)) {
        let pj = null;
        try { pj = (await Panes.httpPost("api/project_load", { id: facts.project })).json; } catch (e) { pj = null; }
        const doc = pj && pj.ok && pj.project;
        if (doc) {
          facts.project_doc = {};
          for (const k of Object.keys(doc))
            if (["files", "id", "created_ns", "updated_ns"].indexOf(k) < 0) facts.project_doc[k] = doc[k];
          facts.project_files = Object.keys(doc.files || {});
        }
      }
      return facts;
    }
    async function writeJsonFile(dir, rel, value) {
      const fh = await dir.getFileHandle(rel, { create: true }), w = await fh.createWritable();
      try { await w.write(JSON.stringify(value, null, 2) + "\n"); await w.close(); }
      catch (err) { try { await w.abort(); } catch (e) { /* nothing was swapped in */ } throw err; }
    }
    // The manifest follows the kernel while the folder is paired: once at the start, after each build, and at Stop.
    let manifestWrites = Promise.resolve();
    function refreshManifest(p) {
      p = p || ctx.pair();
      if (!p || !p.project || p.perm !== "granted") return manifestWrites;
      const { name, gen } = ctx.doc(), version = window.PairLoop?.version?.() || null;
      manifestWrites = manifestWrites.then(async () => {
        if (gen !== ctx.doc().gen || !p.project) return;
        const facts = await manifestFacts(name, version);
        // (the function the folder was made for stays its function: its plan is launch.toml)
        const m = Object.assign({}, p.project, facts, { function: p.project.function || facts.function });
        if (gen !== ctx.doc().gen) return;
        await writeJsonFile(p.handle, PROJECT_FILE, m);
        p.project = m;
      }).catch(() => { /* the next build or Stop writes it again */ });
      return manifestWrites;
    }
    // Files a go's add made project files (pairloop.js addFiles): the folder's manifest, or its workspace binding, names
    // them too, and the folder is attached again, as picking it again does, so the watch reads each one like the rest.
    async function filesAdded(rels) {
      const p = ctx.pair();
      if (!p || p.perm !== "granted") return;
      if (p.project) {
        const m = p.project;
        p.project = Object.assign({}, m, { files: m.files.concat(rels) }, m.tabs ? { tabs: m.tabs.concat(rels) } : {});
        await refreshManifest(p);
      } else {
        const w = await readWorkspace(p.handle);
        if (w) await writeJsonFile(p.handle, WORKSPACE_FILE, Object.assign(w, { files: w.files.concat(rels) }));
      }
      if (ctx.pair() === p) await ctx.attach(p.handle);
    }

    async function pairFolder() {
      if (!DIR_OK) return;
      const gen = ctx.doc().gen, op = ctx.newPass(), pair = ctx.pair();
      let dir;
      try {
        dir = await window.showDirectoryPicker(Object.assign({ id: "kscope-pair", mode: "readwrite" },
                                                             pair && pair.handle ? { startIn: pair.handle } : {}));
      } catch (e) { return; }                               // cancelled
      if (!ctx.passLive(op)) return;
      ctx.passWarn(null);
      try {
        // a folder made by New › Agent workspace opens as it is
        if (await readWorkspace(dir)) { await openWorkspace(dir); return; }
        const m = await readProject(dir);
        if (!ctx.passLive(op)) return;
        if (m) { await openProjectFolder(dir, m, op); return; }
        if (gen !== ctx.doc().gen) { ctx.passWarn("the document changed while the picker was open: pick the folder again"); return; }
        if (!ctx.docFiles().files.length) { ctx.passWarn("this kernel has no source to pair on"); return; }
        busy(op, dir, "writing the project");
        await ctx.writeProject(dir, gen, op);
      } catch (e) {
        if (ctx.passLive(op)) ctx.passWarn(e.message || String(e));
      } finally {
        if (folderBusy && folderBusy.op === op) busy(op, null, null);
      }
    }
    // The folder's kernel: open it (made from the folder first when this store lacks it), then pair the folder there. The
    // folder's files land as their first read finds them, so where they differ from the store, the folder's text arrives
    // as an edit and Ctrl/⌘Z brings the store's back.
    async function openProjectFolder(dir, m, op) {
      const mine = () => ctx.passLive(op);
      let late = [];
      if (!projectHere(m)) {
        busy(op, dir, "opening " + kernelWord(m));
        await refreshCatalog();
        if (!mine()) return;
        const has = ofProject(m) ? !!window.AppLive?.tips?.projectOf?.(m.project) : !!window.AppLive?.hasKernel?.(m.file);
        if (!has) {
          busy(op, dir, "making " + kernelWord(m) + " from the folder");
          late = await makeFromFolder(dir, m);
          if (!mine()) return;
          await refreshCatalog();
          if (!mine()) return;
        }
        await openKernel(m, async () => {
          // a project this store has, whose target was never built here: built from the store's files first
          busy(op, dir, "building " + kernelWord(m));
          await buildTarget(m);
          await refreshCatalog();
        });
        if (!mine()) return;
        await ctx.loadDoc();
        if (!mine()) return;
      }
      const onFn = await openFunction(m.function);
      if (!mine()) return;
      let missed = null;
      try { missed = await writeGuide(dir, m); } catch (e) { /* the folder keeps the guide it has */ }
      if (!mine()) return;
      await attach(dir);
      // (said once the switch is done: a document switch clears the warning line; and only for a folder that paired,
      // since a refused one's line holds why)
      const say = missed && ctx.pair()?.handle === dir ? [missed] : [];
      if (late.length) say.push(`${kernelWord(m)} was made from the folder without ${late.join(", ")}`);
      if (!onFn) say.push(`the folder was made for ${m.function}, but ${AppLive.func?.() || "another function"} is on screen`);
      if (mine() && say.length) ctx.passWarn(say.join("; "));
    }
    const refreshCatalog = async () => { await window.AppLive?.refreshIndex?.(); await window.AppLive?.refreshSubjects?.(); };
    // The folder's function on screen (10 s at most), whose plan is the folder's launch.toml: false when it is not.
    async function openFunction(fn) {
      if (!fn || !window.AppLive?.func || AppLive.func() === fn) return true;
      if (kernelFuncs().indexOf(fn) < 0) return false;
      window.KSubject?.navigate?.({ kernel: fn });
      for (let i = 0; i < 200 && AppLive.func() !== fn; i++) await sleep(50);
      return AppLive.func() === fn;
    }
    // Navigate to the folder's kernel and wait until it is the subject (30 s at most). A project target the catalog
    // cannot open yet (never built here) is built by `unbuilt` first, once.
    async function openKernel(m, unbuilt) {
      if (projectHere(m)) return;
      const coords = Object.assign(ofProject(m) ? { project: m.project, target: m.target } : { file: m.file },
                                   m.function ? { kernel: m.function } : {});
      const go = () => new Promise((resolve, reject) => {
        const done = (error, opened = true) => { clearTimeout(timer); document.removeEventListener("kscope:subject", ready);
          error ? reject(error) : resolve(opened); };
        const ready = e => { if (e.detail?.phase !== "prepare" && projectHere(m)) done(); };
        const timer = setTimeout(() => done(new Error(`${kernelWord(m)} did not open`)), 30000);
        document.addEventListener("kscope:subject", ready);
        if (!window.KSubject?.navigate?.(coords)) done(null, false);
      });
      if (await go()) return;
      if (ofProject(m) && unbuilt) { await unbuilt(); if (await go()) return; }
      throw new Error(`${kernelWord(m)} is not in this CUDA Explorer`);
    }
    // A build's body under the person's Split mode (liveedit.js splitModeBody, splitModeBodyFor).
    const liveEdit = () => window.LiveEdit || {};
    async function buildTarget(m) {
      const body = Object.assign({ id: m.project, target: m.target }, gpuOf(m));
      if (liveEdit().splitModeBody) liveEdit().splitModeBody(body);
      const r = (await Panes.httpPost("api/project_build", body)).json;
      if (!r || !r.ok) throw new Error(`Could not build ${kernelWord(m)}: ${(r && r.error) || "the server refused it"}`);
      return r;
    }
    // A kernel this store lacks, made from its folder: the sources as the folder holds them, the GPU and build record the
    // manifest names, then each launch plan the manifest lists.
    async function makeFromFolder(dir, m) {
      const word = kernelWord(m), texts = {};
      // a source that is not UTF-8 refuses the kernel in its own words, which say to save it as UTF-8
      const source = async (rel) => {
        let t = null;
        try { t = await folderSource(dir, rel); } catch (e) { if (e && e.name === "SourceNotUtf8") throw e; }
        if (t === null) throw new Error(`The folder has no readable ${rel}, so ${word} cannot be made from it`);
        return t;
      };
      for (const rel of m.files) texts[rel] = await source(rel);
      let name = m.file.replace(/\.json$/, "");
      const late = [];
      if (ofProject(m)) {
        // the project's own document with the folder's files, saved new, then the folder's target built from it
        if (!m.project_doc || !Array.isArray(m.project_doc.targets))
          throw new Error(`The folder's ${PROJECT_FILE} has no project document, so ${word} cannot be made from it`);
        const files = {};
        for (const rel of (m.project_files || m.files)) files[rel] = rel in texts ? texts[rel] : await source(rel);
        const doc = Object.assign({}, m.project_doc, { files });
        const r = (await Panes.httpPost("api/project_save", { id: m.project, project: doc, expect_updated_ns: 0 })).json;
        if (!r || !r.ok) throw new Error(`Could not make ${m.project} from the folder: ${(r && r.error) || "the server refused it"}`);
        // A target builds under the name its project and target give it, the manifest's file, so the record goes first
        // and the first build compiles under it (policy, flags, defines and unroll mode as the folder's kernel had them).
        // A build named otherwise gets the record after it, and builds again.
        const put = spoke(m.build) && await putRecord(name, m.build);
        if (spoke(m.build) && !put) late.push("its build settings");
        const built = (await buildTarget(m)).name || name;
        if (built !== name) {
          name = built;
          if (put) { if (await putRecord(name, m.build)) await buildTarget(m); else late.push("its build settings"); }
        }
      } else {
        // the build record first, so the first build compiles under it (flags, defines, unroll mode alike)
        if (spoke(m.build) && !(await putRecord(name, m.build))) late.push("its build settings");
        const main = m.files.indexOf(m.main) >= 0 ? m.main : m.files[0];
        const body = Object.assign(m.files.length === 1 ? { name, source: texts[main] } : { name, files: texts, main }, gpuOf(m));
        if (liveEdit().splitModeBodyFor) await liveEdit().splitModeBodyFor("kernel_new", body);
        const r = (await Panes.httpPost("api/kernel_new", body)).json;
        if (!r || !r.ok) throw new Error(`Could not make ${word} from the folder: ${(r && r.error) || "the server refused it"}`);
      }
      for (const fn of Object.keys(m.plans || {})) {
        const pl = m.plans[fn], src = await folderText(dir, pl.file);
        if (src === null || isUnreadable(src)) { late.push(pl.file); continue; }
        const at = pl.target_plan && ofProject(m) ? { project: m.project, target: m.target } : { name };
        const s = (await Panes.httpPost("api/plan", Object.assign(at, { function: fn, source: src,
                                                                        format: pl.format || "toml", allow_broken: true }))).json;
        if (!s || !s.ok) late.push(pl.file);
      }
      return late;
    }
    async function putRecord(name, build) {
      const s = (await Panes.httpPost("api/launch_spec", { name, build: recordEdit(build) })).json;
      return !!(s && s.ok);
    }
    // The guide, the agent's helper kgo.py, this server's inline SASS reference and its SASS atlas cheat sheet (for the
    // folder's GPU arch; none for an arch the atlas does not cover, such as A10G's sm_86) are KernelScope's, written again at
    // every pick so they match the serve that answers the folder (a failed fetch keeps the folder's copy), except over a
    // source or plan of that name, which a project made before the names were reserved can have. AGENTS.md, which Codex reads by itself, and
    // CLAUDE.md, Claude Code's, point at the guide, so they are written only beside one, and only when the folder has
    // none, so the person's own are never replaced.
    const GUIDE_FILE = "kscope-guide.md", SASS_REF_FILE = "kscope-sass-reference.txt",
          SASS_ATLAS_FILE = "kscope-sass-atlas.md", HELPER_FILE = "kgo.py";
    const AGENTS_MD = [
      "# Pairing with CUDA Explorer",
      "",
      "This folder is paired with CUDA Explorer in the browser. Edit the CUDA files here. Use `kgo.py`",
      "to request a build through `go` and read the reply in `kscope-state.json`. This needs no MCP server.",
      "",
      "Read `kscope-guide.md` before making changes. A CPU studio can build and inspect code. On a GPU",
      "server every GPU action is allowed until the person switches it off, and on Modal each one costs",
      "money. Check `allowed` and `mode` in `kscope-extra.json`, request only the GPU work the task needs,",
      "and check outputs and timings on the same GPU before reporting a speedup.",
      "",
      "Use `kscope-sass-reference.txt` for inline SASS and `kscope-sass-atlas.md` where available.",
      "The folder protocol supports `get` requests for `sass_diagnose`, `sass_banks`, `sass_check`,",
      "`isa` and `sass_atlas`. CUDA Explorer refreshes the guide when the folder is paired.",
      "",
      "Never break these rules:",
      "1. Read `kscope-state.json` before you edit (the `kgo.py` helper does, and notes its `base`), and send that `base`",
      "   with the request that follows the edit, so CUDA Explorer refuses it if the person changed the code meanwhile.",
      "2. Give every request a new `id`, and write `go` by renaming a temporary file over it.",
      "3. Send the next request only after `requests[\"<id>\"].state` is `done`, `refused`, `cancelled`, `stopped` or",
      "   `superseded`.",
      "4. Never write `kscope-state.json`, `kscope-extra.json`, `kscope-project.json` or anything under `kscope-results/`",
      "   or `kscope-history/`.",
      "5. When `edited_by` is `\"human\"`, read `human_diff` first: it is the person talking to you.",
      "",
    ].join("\n");
    const CLAUDE_MD = "@AGENTS.md\n@kscope-guide.md\n";
    // An AGENT.md that an older KernelScope wrote (one of its two headers) describes the protocol as it was, so it
    // becomes a pointer to the guide; any other AGENT.md is the person's and stays.
    const OLD_AGENT_MD = /^# (Pairing with KernelScope|KernelScope agent workspace)\n/;
    const AGENT_MD_NOW = "# Read kscope-guide.md\n\nThis file came from an older CUDA Explorer, then called KernelScope, and is out of date.\n" +
      "CUDA Explorer's instructions for the agent in this folder are now kscope-guide.md, which AGENTS.md and\n" +
      "CLAUDE.md point at.\n";
    // A slow server holds the picker for at most PICK_WAIT_MS, then the folder keeps its existing texts.
    // The inline SASS reference needs the engine, so allow it REF_WAIT_MS on a cold server and write it
    // later if necessary.
    const PICK_WAIT_MS = 10000, REF_WAIT_MS = 120000;
    // what a pick's pass could not write into the folder it paired, {op, gen, dir, text}, said as the pick ends (busy)
    let passMissed = null;
    // the newest guide written: a reference read that comes late writes only for it
    let guideGen = 0;
    // that guide's reference read, still under way when its pick went on ({dir, read, gen}), which the pick's attach lands
    let refLate = null;
    // A warning beside the one the line holds: the line holds one, and a pass's end writes its own words over it.
    function sayToo(text) {
      const said = window.FileWatch?.state?.().warn;
      ctx.passWarn(said && said !== text ? said + "; " + text : text);
    }
    const GPU_ARCH = {
      L4: "sm_89", A10G: "sm_86", L40S: "sm_89", "A100-40GB": "sm_80",
      H100: "sm_90a", H200: "sm_90a", "RTX-PRO-6000": "sm_120a",
      "RTX-5070": "sm_120a", "RTX-5080": "sm_120a", "RTX-5090": "sm_120a",
      B200: "sm_100a", B300: "sm_103a",
    };
    const archOf = (f) => (f && (f.arch || (f.gpu_type && GPU_ARCH[f.gpu_type]))) || "";
    async function writeGuide(dir, f) {
      const own = new Set([].concat(f.files || [], Object.values(f.plans || {}).map(p => p && p.file))
        .filter(Boolean).map(x => String(x).toLowerCase()));
      const isOwn = (name) => own.has(String(name).toLowerCase());
      const signal = (ms) => (typeof AbortSignal === "function" && AbortSignal.timeout ? AbortSignal.timeout(ms) : undefined);
      const get = (url, ms) => fetch(url, { cache: "no-store", signal: signal(ms) })
        .then(r => (r && r.ok ? r.text() : null)).catch(() => null);
      const late = {}, gen = ++guideGen;
      const refRead = isOwn(SASS_REF_FILE) ? null : get("api/inline_sass_reference.txt", REF_WAIT_MS);
      const targetArch = archOf(f);
      const atlasUrl = "api/sass_atlas.md?chapter=cheat_sheet" + (targetArch ? "&arch=" + encodeURIComponent(targetArch) : "");
      const atlasRead = isOwn(SASS_ATLAS_FILE) ? null : get(atlasUrl, REF_WAIT_MS);
      const [template, ref, atlas, helper] = await Promise.all([isOwn(GUIDE_FILE) ? null : get("pairguide.md", PICK_WAIT_MS),
                                                                refRead && Promise.race([refRead, sleep(PICK_WAIT_MS).then(() => late)]),
                                                                atlasRead && Promise.race([atlasRead, sleep(PICK_WAIT_MS).then(() => late)]),
                                                                isOwn(HELPER_FILE) ? null : get(HELPER_FILE, PICK_WAIT_MS)]);
      if (template !== null)
        await writeFile(dir, GUIDE_FILE, guideText(template, f, location.origin + location.pathname.replace(/[^/]*$/, "")));
      if (gen === guideGen) refLate = ref === late ? { dir, read: refRead, gen } : null;
      const missed = ref === late || !refRead ? null : await writeRef(dir, ref, false);
      if (atlas === late && atlasRead) {
        atlasRead.then(async (text) => {
          if (text !== null && gen === guideGen) try { await writeFile(dir, SASS_ATLAS_FILE, text); } catch (e) { console.warn("pairfolder:", e); }
        });
      } else if (atlas !== null) {
        try { await writeFile(dir, SASS_ATLAS_FILE, atlas); } catch (e) { console.warn("pairfolder:", e); }
      }
      if (helper !== null) await writeFile(dir, HELPER_FILE, helper);
      if (isOwn(GUIDE_FILE) || (template === null && await folderText(dir, GUIDE_FILE) === null)) return missed;
      if (!isOwn("AGENTS.md")) await writeMissing(dir, "AGENTS.md", AGENTS_MD);
      if (!isOwn("CLAUDE.md")) await writeMissing(dir, "CLAUDE.md", CLAUDE_MD);
      if (!isOwn("GEMINI.md")) await writeMissing(dir, "GEMINI.md", CLAUDE_MD);
      const agentMd = isOwn("AGENT.md") ? null : await folderText(dir, "AGENT.md");
      if (agentMd !== null && !isUnreadable(agentMd) && OLD_AGENT_MD.test(agentMd))
        await writeFile(dir, "AGENT.md", AGENT_MD_NOW);
      return missed;
    }
    // The reference the serve sent (`text`), or null when it sent none. The guide sends the agent to the file, so a
    // folder left with no copy says so on the folder pass's warning line, which the next pick takes down: the pick
    // says it as it ends (busy), a workspace's once it is paired, and the folder pairs either way, since the agent
    // works without it.
    // A reference that came `late` ({gen, doc}: its pick's guide and the document its pick paired in) writes and speaks
    // only while its pick is the newest, its document is on screen and its folder still paired, checked after each
    // wait: Stop, a switch of documents or another pick may come during any of them. Its write commits at close, so one
    // that lost the folder meanwhile aborts and a newer pick's copy stays.
    async function writeRef(dir, text, late) {
      const owns = () => !late || (late.gen === guideGen && late.doc === ctx.doc().gen && ctx.pair()?.handle === dir);
      if (!owns()) return null;
      let why;
      if (text !== null) {
        try {
          if (!late) { await writeFile(dir, SASS_REF_FILE, text); return null; }
          const fh = await (await folderOf(dir, SASS_REF_FILE, true)).getFileHandle(SASS_REF_FILE, { create: true });
          if (!owns()) return null;
          const w = await fh.createWritable();
          await w.write(text);
          if (owns()) await w.close(); else await w.abort?.();
          return null;
        } catch (err) { why = `could not write ${SASS_REF_FILE} (${String((err && err.message) || err)})`; }
      } else {
        if (await folderText(dir, SASS_REF_FILE)) return null;  // an earlier copy stays (an empty file is none)
        why = `${SASS_REF_FILE} was not written, because the serve did not send it: pick the folder again`;
      }
      if (!late) return why;
      if (owns()) sayToo(why);
      return null;
    }
    // A pick pairs its folder here, by any route: then the reference its guide still waits for writes when it comes. It
    // waits for the pair, since until then the folder is not yet the pair's and the write would be dropped, and
    // it takes the document the folder paired in, which opening a workspace's kernel may have switched to. It starts a
    // task after the pair at the soonest, once the pick's own words are said (they follow the attach at once), since
    // those would take down its warning.
    async function attach(dir, opts) {
      await ctx.attach(dir, opts);
      const r = refLate;
      if (!r || r.dir !== dir || r.gen !== guideGen) return;
      refLate = null;
      const late = { gen: r.gen, doc: ctx.doc().gen };
      r.read.then(async (text) => { await sleep(0); return writeRef(dir, text, late); });
    }
    // The rows of a folder pass (the watch's save pass for a pair): the manifest is written last, so a folder holds one
    // only once its files are there, and the folder is then paired with each written file starting in sync.
    async function written(dir, items, plans, gen, op) {
      const live = () => gen === ctx.doc().gen && ctx.passLive(op);
      const srcs = items.filter(i => !i.plan), seeds = {};
      // (a file that changed after its write starts unread: its first read lands the folder's text)
      srcs.forEach((i) => { if (i.seed && i.seed.mod != null) seeds[i.rel] = i.seed; });
      const m = Object.assign({ schema: PROJECT_SCHEMA }, await manifestFacts(ctx.doc().name, window.PairLoop?.version?.()), {
        main: srcs.length ? srcs[0].rel : null, files: srcs.map(i => i.rel), tabs: srcs.map(i => i.tab), plans });
      if (!live()) return false;
      let missed;
      try { missed = await writeGuide(dir, m); }
      catch (err) { ctx.passWarn(`could not write ${GUIDE_FILE} (${String((err && err.message) || err)})`); return false; }
      if (!live()) return false;
      try { await writeJsonFile(dir, PROJECT_FILE, m); }
      catch (err) { ctx.passWarn(`could not write ${PROJECT_FILE} (${String((err && err.message) || err)})`); return false; }
      if (!live()) return false;
      await attach(dir, { seeds });
      if (!live()) return false;
      passMissed = missed ? { op, gen, dir, text: missed } : null;
      return true;
    }

    // Stop: the person's typing not written back yet goes to its file first, so the folder holds everything a later
    // pick resumes from, and the manifest says the state it stopped at.
    // Typing that cannot go back (a change of the agent's to that file waits for its go, the file changed on disk, or the
    // folder's permission is gone) asks first, since the folder would not hold it: `Stop anyway` stops, and the typing
    // stays only in KernelScope.
    let stopAsk = null;                  // {gen, p}
    async function stopPair(force) {
      const p = ctx.pair();
      stopAsk = null;
      if (!p) return;
      const gen = ctx.doc().gen;
      if (ctx.unsaved().length && p.perm === "granted") { try { await ctx.writeBack(); } catch (e) { /* its alert says so */ } }
      if (ctx.pair() !== p || gen !== ctx.doc().gen) return;
      if (ctx.unsaved().length && !force) { stopAsk = { gen, p }; ctx.paint(); return; }
      refreshManifest(p);
      await ctx.detach();
    }

    return {
      manifests, refusal, refreshManifest, filesAdded, planFiles, written, busy, pairFolder, createWorkspace, stopPair,
      // the pick under way, which the Agent row names ({op, name, what, at}), or null
      pickUnderWay: () => folderBusy,
      // Stop's question is open for the folder and document on screen
      stopAsked: () => !!stopAsk && stopAsk.gen === ctx.doc().gen && stopAsk.p === ctx.pair(),
      stopCancel: () => { stopAsk = null; },
    };
  }

  window.PairFolder = { logic, io, create };
})();
