"use strict";
// window.KCubinImport: Import cubin, the New kernel dialog's way to bring in a kernel built elsewhere (Triton, CuTe DSL,
// cuTile or anything that writes a cubin) with no package to install (docs/IMPORT_BINARY.md section 7). A person picks
// or drops one .cubin, with its PTX, source and IR files if they have them, their folder, or one bundle (.tar.gz) that
// kscope_capture wrote. For loose files the page writes the bundle that kscope_capture's make_bundle_files would; a
// bundle goes as it came. Either way it is one POST of import_binary {bundle_b64, subject}, which validates and imports
// it as it does a pushed one. The serve trusts nothing the page worked out here: this half only saves the person writing
// bundle.json, and says early what is missing and what to do about it. dsl.html is the person's guide to the files.
(function (root) {
  // the serve's caps (kscope_capture/bundle.py): the inline form's whole bundle, and its subject and stage names
  const INLINE_MAX_BYTES = 6000000;
  const SUBJECT_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}$/;
  // An import's kernel is imp__<subject>, and the serve keeps a kernel's name to 128 characters (names.py _MAX_NAME)
  const SUBJECT_MAX = 123;
  // what the page reads of the files picked: a whole bundle's cap (MAX_TOTAL_BYTES), and of a picked bundle's gunzip,
  // the first bytes, which hold bundle.json in a tar kscope_capture writes (tar_bytes sorts it first)
  const READ_MAX_BYTES = 128 << 20;
  // the most files a dropped folder may hold: more is a whole checkout, not one kernel's files
  const FOLDER_MAX_FILES = 200;
  // the serve's caps on one bundle's texts (bundle.py): [what, the most files, the most bytes of one]
  const MIB = 1 << 20;
  const CAPS = { sources: ["source files", 256, 2 * MIB], library: ["library files", 64, 4 * MIB], ir: ["IR files", 16, 16 * MIB],
                 ptx: ["PTX files", 1, 16 * MIB] };
  const MANIFEST_HEAD_BYTES = 2 << 20;
  const DSLS = ["other", "triton", "cutedsl", "cutile"];
  const SCHEMA = "lineinfo-split/import-bundle@1";
  // the IR files a person may bring, by extension: [dialect, stage]; a stage of null is the file's own stem
  const IR_EXT = { mlir: ["mlir", null], source: ["mlir", "source"], ttir: ["mlir", "ttir"], ttgir: ["mlir", "ttgir"], llir: ["llvm", "llir"],
                   ll: ["llvm", "llir"], tileir: ["tileir", "tileir"] };
  // Triton's pipeline order, so its stages read in order whatever order they were picked in
  const STAGE_ORDER = ["source", "ttir", "ttgir", "llir"];

  // ---- reading a cubin: what kscope_capture's section_headers, elf_arch, cubin.kernels and line_table_files read
  const bad = (why) => Object.assign(new Error(why), { short: "Not a readable cubin" });

  // [{name, type, offset, size}] of a 64-bit little-endian ELF, each inside the file
  function elfSections(u8) {
    if (u8.length < 0x40 || u8[0] !== 0x7f || u8[1] !== 0x45 || u8[2] !== 0x4c || u8[3] !== 0x46)
      throw bad("the file is not an ELF file");
    if (u8[4] !== 2 || u8[5] !== 1) throw bad("the cubin is not a 64-bit little-endian ELF");
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const shoff = Number(dv.getBigUint64(0x28, true));
    const entsize = dv.getUint16(0x3a, true), num = dv.getUint16(0x3c, true), strndx = dv.getUint16(0x3e, true);
    if (entsize < 64 || strndx >= num || shoff + num * entsize > u8.length) throw bad("the section table is truncated");
    const raw = [];
    for (let i = 0; i < num; i++) {
      const at = shoff + i * entsize;
      raw.push({ nameOff: dv.getUint32(at, true), type: dv.getUint32(at + 4, true),
                 offset: Number(dv.getBigUint64(at + 24, true)), size: Number(dv.getBigUint64(at + 32, true)) });
    }
    const str = raw[strndx];
    if (str.offset + str.size > u8.length) throw bad("the section name table runs past the file");
    return raw.map((s) => {
      const from = str.offset + s.nameOff;
      const end = u8.subarray(0, str.offset + str.size).indexOf(0, from);
      if (s.nameOff >= str.size || end < 0) throw bad("a section name lies outside the name table");
      if (s.type !== 8 && s.offset + s.size > u8.length) throw bad("a section runs past the file");   // 8: NOBITS
      return { name: latin1(u8.subarray(from, end)), type: s.type, offset: s.offset, size: s.size };
    });
  }
  const latin1 = (u8) => { let s = ""; for (let i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]); return s; };
  // {name: bytes} of the sections that have bytes
  function sectionBytes(u8) {
    const out = {};
    for (const s of elfSections(u8)) if (s.type !== 8) out[s.name] = u8.subarray(s.offset, s.offset + s.size);
    return out;
  }

  // The cubin's arch as the serve checks it (import_ops.py _cubin_arch_ok): the SM number from the ELF header, an
  // "a" when .nv.compat's accelerator bit says so, and otherwise the suffix of the -arch the compiler recorded or
  // of the PTX's .target, for the same SM.
  function cubinArch(u8, secs, ptx) {
    const flags = new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(0x30, true);
    const sm = u8[8] >= 8 ? (flags >>> 8) & 0xff : flags & 0xff;     // CUDA 12.8+ (ABI 8) keeps it in bits 8..15
    // the whole cubin as one string, fast: the browser's "latin1" is windows-1252, which changes no ASCII byte
    const said = [...new TextDecoder("latin1").decode(u8).matchAll(/-arch[= ]+(sm_[0-9]{2,3}[af]?)\b/g)].map((m) => m[1])
      .concat([...String(ptx || "").matchAll(/^\s*\.target\s+(sm_[0-9]{2,3}[af]?)\b/gm)].map((m) => m[1]))
      .filter((a) => a.replace(/[af]$/, "") === "sm_" + sm);
    let arch = said[0] || "sm_" + sm;
    const specific = compatSpecific(secs[".nv.compat"]);
    if (specific === true) arch = "sm_" + sm + "a";
    else if (specific === false && arch.endsWith("a")) arch = "sm_" + sm;
    return arch;
  }
  // .nv.compat's accelerator bit (format 2, attribute 0x09): true for an "a" build, false for none, null when absent
  function compatSpecific(data) {
    if (!data) return null;
    for (let j = 0; j + 4 <= data.length;) {
      const fmt = data[j], attr = data[j + 1], value = data[j + 2] | (data[j + 3] << 8);
      if (fmt === 2 && attr === 0x09) return value === 1;
      if (fmt === 4) j += 4 + value;
      else if (fmt >= 1 && fmt <= 3) j += 4;
      else return null;
    }
    return null;
  }

  // The entry kernels: each .text.<symbol> with a .nv.info.<symbol> (a device function has none)
  const kernelsOf = (secs) => Object.keys(secs).filter((n) => n.startsWith(".text.") && secs[".nv.info." + n.slice(6)])
    .map((n) => n.slice(6));

  // Every file the .debug_line program selects, spelled as nvdisasm -g prints it (bundle.py line_program, DWARF 2-5)
  function lineFiles(secs) {
    const dl = secs[".debug_line"];
    const named = new Set();
    if (!dl || !dl.length) return named;
    const dv = new DataView(dl.buffer, dl.byteOffset, dl.byteLength);
    const strtabs = { 0x1f: secs[".debug_line_str"] || new Uint8Array(0), 0x0e: secs[".debug_str"] || new Uint8Array(0) };
    const uleb = (p) => { let v = 0, mul = 1, c; do { c = dl[p++]; if (c === undefined) throw bad(".debug_line is cut short"); v += (c & 0x7f) * mul; mul *= 128; } while (c & 0x80); return [v, p]; };
    const cstr = (b, p) => { const e = b.indexOf(0, p); if (e < 0) throw bad(".debug_line holds an unended name"); return [new TextDecoder().decode(b.subarray(p, e)), e + 1]; };
    const join = (d, n) => (!d || n.startsWith("/") ? n : d.replace(/\/+$/, "") + "/" + n);
    const SIZES = { 0x0b: 1, 0x05: 2, 0x06: 4, 0x07: 8, 0x1e: 16 };
    // bundle.py MAX_LINE_TABLE_ENTRIES: the most directories, and files, one unit's header may list
    const capped = (n) => { if (n > 65536) throw bad("a .debug_line header lists more than 65536 directories or files"); };
    const v5 = (p, osz) => {
      const fmt = [];
      const n = dl[p++];
      for (let i = 0; i < n; i++) { let ct, form; [ct, p] = uleb(p); [form, p] = uleb(p); fmt.push([ct, form]); }
      let count; [count, p] = uleb(p);
      if (count > dl.length - p || (count && !fmt.length)) throw bad("a DWARF 5 entry count runs past .debug_line");
      capped(count);
      const out = [];
      for (let i = 0; i < count; i++) {
        const ent = {};
        for (const [ct, form] of fmt) {
          let v;
          if (form === 0x08) [v, p] = cstr(dl, p);
          else if (form === 0x1f || form === 0x0e) {
            const o = osz === 8 ? Number(dv.getBigUint64(p, true)) : dv.getUint32(p, true);
            p += osz; v = cstr(strtabs[form], o)[0];
          } else if (form === 0x0f) [v, p] = uleb(p);
          else if (SIZES[form]) {       // little-endian, as Python's int.from_bytes reads it (a huge one stays huge)
            v = 0;
            for (let k = SIZES[form] - 1; k >= 0; k--) v = v * 256 + (dl[p + k] || 0);
            p += SIZES[form];
          }
          else if (form === 0x09) { let len; [len, p] = uleb(p); p += len; v = null; }
          else throw bad("DWARF 5 line table form 0x" + form.toString(16) + " is not supported");
          ent[ct] = v;
        }
        out.push(ent);
      }
      return [out, p];
    };
    for (let off = 0; off < dl.length;) {
      let p = off + 4, osz = 4, len = dv.getUint32(off, true);
      if (len === 0xffffffff) { len = Number(dv.getBigUint64(p, true)); p += 8; osz = 8; }
      const end = p + len;
      if (end > dl.length) throw bad("a line program runs past .debug_line");
      const version = dv.getUint16(p, true);
      if (version < 2 || version > 5) throw bad("line program version " + version + " is not supported");
      p += version >= 5 ? 4 : 2;
      const hdrLen = osz === 8 ? Number(dv.getBigUint64(p, true)) : dv.getUint32(p, true);
      p += osz;
      const prog = p + hdrLen;
      p += version >= 4 ? 2 : 1;                     // min_inst, then max_ops in DWARF 4+
      const lineRange = dl[p + 2], opcodeBase = dl[p + 3];
      if (!lineRange) throw bad("the line program's line_range is 0");
      p += 4;
      const stdLens = dl.subarray(p, p + opcodeBase - 1);
      p += opcodeBase - 1;
      let files;
      if (version < 5) {
        const dirs = [""];
        while (dl[p]) { let d; [d, p] = cstr(dl, p); dirs.push(d); capped(dirs.length - 1); }
        p += 1;
        files = [null];                               // DWARF < 5 file numbers start at 1
        while (dl[p]) {
          capped(files.length);
          let name, di; [name, p] = cstr(dl, p); [di, p] = uleb(p); [, p] = uleb(p); [, p] = uleb(p);
          files.push(join(di < dirs.length ? dirs[di] : "", name));
        }
      } else {
        let dirs, ents; [dirs, p] = v5(p, osz); [ents, p] = v5(p, osz);
        if (![...dirs, ...ents].every((e) => (!(1 in e) || typeof e[1] === "string") && (!(2 in e) || typeof e[2] === "number")))
          throw bad("a DWARF 5 line table path is not a string or its directory index is not a number");
        const ds = dirs.map((d) => d[1] || "");
        files = ents.map((e) => join((e[2] || 0) < ds.length ? ds[e[2] || 0] : "", e[1] || ""));
      }
      // the file register starts at 1; each row the program emits names the file it holds then
      let file = 1;
      const row = () => {
        if (!(file >= 0 && file < files.length && files[file])) throw bad(".debug_line selects a file its table lacks");
        named.add(files[file]);
      };
      for (p = prog; p < end;) {
        const op = dl[p++];
        if (op >= opcodeBase) row();
        else if (op === 0) {
          let n; [n, p] = uleb(p);
          if (!n) throw bad("a line program extended opcode has length 0");
          if (dl[p] === 1) { row(); file = 1; }
          p += n;
        } else if (op === 1) row();
        else if (op === 4) [file, p] = uleb(p);
        else if (op === 9) p += 2;
        else for (let k = 0; k < stdLens[op - 1]; k++) [, p] = uleb(p);
      }
      off = end;
    }
    return named;
  }

  // What a cubin says about itself: {arch, kernels, lineFiles}
  function cubinFacts(u8, ptx) {
    const secs = sectionBytes(u8);
    const embedded = secs[".nv_debug_ptx_txt"] ? new TextDecoder().decode(secs[".nv_debug_ptx_txt"]) : "";
    return { arch: cubinArch(u8, secs, ptx || embedded), kernels: kernelsOf(secs), lineFiles: [...lineFiles(secs)].sort() };
  }

  // ---- the person's files and the bundle they make
  // A file is {path, bytes, text}: path is its name, or for a file of a dropped folder its path from there on, and text
  // is false when its bytes are not UTF-8 text.
  const nameOf = (path) => path.slice(path.lastIndexOf("/") + 1);
  const extOf = (name) => { const m = /\.([A-Za-z0-9]{1,8})$/.exec(name); return m ? m[1].toLowerCase() : ""; };
  // what each picked file is: "bundle", "cubin", "ptx", "ir", "source", or "not used" for the .json of build facts that
  // Triton writes beside its cubin
  function roleOf(name) {
    if (/\.(tar\.gz|tgz)$/i.test(name)) return "bundle";
    const ext = extOf(name);
    return ext === "cubin" ? "cubin" : ext === "ptx" ? "ptx" : IR_EXT[ext] ? "ir" : ext === "json" ? "not used" : "source";
  }
  // a file the line table names under site-packages or the toolkit's include directory is a library file, shown
  // under its display path (bundle.py library_display_path)
  function libraryDisplay(origin) {
    const parts = origin.split("/");
    for (let i = parts.length - 1; i >= 0; i--)
      if ((parts[i] === "site-packages" || parts[i] === "dist-packages") && i + 1 < parts.length)
        return parts.slice(i + 1).join("/");
    const m = /\/targets\/[^/]+\/include\//.exec(origin);
    return m ? origin.slice(m.index + m[0].length) : null;
  }
  // Which of the line table's paths each chosen file is: the one path it shares the most trailing parts with (its name,
  // then its folder, and so on), when no other chosen file fits that path as well. A folder's own core.py is never taken
  // for a library's core.py: there the folder has to agree too. A file that fits several paths alike, or a path that
  // several files fit alike, is left alone, never guessed, and its name is `ambiguous`.
  // {origins: [a path or null for each file], missing: [paths no file was placed at], ambiguous: [names]}
  function matchSources(paths, named) {
    const all = [...named].sort();
    const fit = (path, origin) => {
      const a = path.split("/").reverse(), b = origin.split("/").reverse();
      let n = 0;
      while (n < a.length && n < b.length && a[n] === b[n]) n++;
      return n === 1 && a.length > 1 && libraryDisplay(origin) ? 0 : n;
    };
    const best = (list, score) => { const top = list.reduce((m, x) => Math.max(m, score(x)), 0); return top ? list.filter((x) => score(x) === top) : []; };
    const fits = new Map(all.map((origin) => [origin, best(paths, (p) => fit(p, origin))]));
    const ambiguous = new Set();
    const origins = paths.map((p) => {
      const to = best(all, (origin) => fit(p, origin)).filter((origin) => fits.get(origin).includes(p));
      if (to.length === 1 && fits.get(to[0]).length === 1) return to[0];
      if (to.length) ambiguous.add(nameOf(p));
      return null;
    });
    return { origins, missing: all.filter((origin) => !origins.includes(origin)), ambiguous: [...ambiguous] };
  }
  // What each chosen file is in the bundle: {sources, library, ir, ptx, unused, missing, ambiguous}. A file the line table
  // names is a source whatever its extension. A file it does not name is kept as a source when the person picked it
  // itself, and left out when it only came with a folder, unless the cubin names no file at all and it is code. For each
  // path no file was placed at, a note stands in, as kscope_capture's placeholder does, with a null path: the serve takes
  // no import with a path unaccounted for, and the note says in the Source pane why its lines have no text.
  function layout(files, named) {
    const texts = files.filter((f) => !["bundle", "cubin"].includes(roleOf(f.path)));
    const { origins, missing, ambiguous } = matchSources(texts.map((f) => f.path), named);
    const kept = (f) => roleOf(f.path) === "source" && !ambiguous.includes(nameOf(f.path)) &&
      (!f.path.includes("/") || (!named.length && /\.(py|cu|cuh|c|cc|cpp|cxx|h|hh|hpp|inl)$/i.test(f.path)));
    const chosen = texts.map((f, i) => Object.assign({ origin: origins[i] || (kept(f) ? f.path : null) }, f));
    const note = (path) => new TextEncoder().encode(
      "# " + (libraryDisplay(path) || path) + " did not come with this import, so its lines have no text to show.\n" +
      "# To add it, import the cubin again with this file, under another subject.\n");
    const all = chosen.filter((f) => f.origin).concat(missing.map((path) => ({ origin: path, path: null, bytes: note(path) })))
      .map((f) => Object.assign(f, { display: libraryDisplay(f.origin) }));
    // Triton's stages in its pipeline order, then any other in name order
    const taken = new Set(), rank = (s) => (STAGE_ORDER.indexOf(s) < 0 ? STAGE_ORDER.length : STAGE_ORDER.indexOf(s));
    const ir = texts.filter((f) => roleOf(f.path) === "ir")
      .map((f) => Object.assign({ stage: stageOf(nameOf(f.path), taken), dialect: IR_EXT[extOf(f.path)][0] }, f))
      .sort((a, b) => rank(a.stage) - rank(b.stage) || (a.path < b.path ? -1 : 1));
    return { sources: all.filter((f) => !f.display), library: all.filter((f) => f.display), ir,
             ptx: texts.filter((f) => roleOf(f.path) === "ptx"), missing, ambiguous,
             unused: chosen.filter((f) => !f.origin && !["ir", "ptx"].includes(roleOf(f.path))) };
  }
  // Why the serve would refuse these texts, as [a few words, the rest], or null: its caps, and its rule that each is text
  function overCap(parts) {
    for (const [kind, [what, most, bytes]] of Object.entries(CAPS)) {
      const list = parts[kind];
      if (list.length > most) return ["Too many " + what, "An import holds at most " + most + " " + what + ", and this one has " + list.length + "."];
      const big = list.find((f) => f.bytes.length > bytes), odd = list.find((f) => f.text === false);
      if (big) return [nameOf(big.path) + " is over " + bytes / MIB + " MiB", "Press Clear and choose the files again without " + big.path + "."];
      if (odd) return [nameOf(odd.path) + " is not text", "Its bytes are not UTF-8 text. Press Clear and choose the files again without " + odd.path + "."];
    }
    if (parts.library.reduce((n, f) => n + f.bytes.length, 0) > CAPS.library[2])
      return ["Library files over 4 MiB", "The library files of an import come to at most 4 MiB together. Press Clear and choose the files again without the largest."];
    return null;
  }
  // an IR file's stage, unique among the bundle's: the extension's own, else the file's last stem part
  function stageOf(name, taken) {
    const ext = extOf(name);
    let stage = IR_EXT[ext] && IR_EXT[ext][1];
    if (!stage) {
      const stem = name.slice(0, name.length - ext.length - 1).split(".").pop().toLowerCase().replace(/[^a-z0-9_]/g, "_");
      stage = (/^[a-z]/.test(stem) ? stem : "ir_" + stem).slice(0, 28);
    }
    let s = stage;
    for (let k = 2; taken.has(s); k++) s = stage + "_" + k;
    taken.add(s);
    return s;
  }

  // The bundle of loose files, as {path: bytes} with bundle.json, under the paths make_bundle_files uses.
  // files: [{path, bytes}] (one cubin, at most one PTX, sources, IR); facts: cubinFacts of the cubin;
  // sha: an async bytes -> hex sha256
  async function bundleFiles(files, facts, subject, dsl, sha) {
    const cubin = files.find((f) => roleOf(f.path) === "cubin"), parts = layout(files, facts.lineFiles), ptx = parts.ptx[0];
    const out = { "kernel.cubin": cubin.bytes };
    const m = { schema: SCHEMA, subject, producer: { dsl, version: "unknown", capture: "page" }, arch: facts.arch,
                cubin: { path: "kernel.cubin", sha256: await sha(cubin.bytes) } };
    if (ptx) { out["kernel.ptx"] = ptx.bytes; m.ptx = { path: "kernel.ptx", sha256: await sha(ptx.bytes) }; }
    m.kernels = facts.kernels.map((symbol) => ({ symbol }));
    m.sources = [];
    for (const kind of ["sources", "library"]) {
      if (parts[kind].length) m[kind] = [];
      for (const { origin, display, bytes } of parts[kind]) {
        const path = kind + "/" + m[kind].length + "." + (extOf(origin) || "txt");
        out[path] = bytes;
        m[kind].push(Object.assign({ path, origin }, display ? { display } : {}, { sha256: await sha(bytes) }));
      }
    }
    if (parts.ir.length) m.ir = [];
    for (const { stage, dialect, bytes } of parts.ir) {
      const path = "ir/" + m.ir.length + "." + stage + "." + (dialect === "llvm" ? "ll" : dialect === "mlir" ? "mlir" : "txt");
      out[path] = bytes;
      m.ir.push({ stage, dialect, path, sha256: await sha(bytes) });
    }
    out["bundle.json"] = new TextEncoder().encode(JSON.stringify(m, null, 1) + "\n");
    return out;
  }

  // A plain ustar archive of {path: bytes}, sorted, as kscope_capture's tar_bytes writes (its reader takes plain tar)
  function tarOf(files) {
    const enc = new TextEncoder(), blocks = [];
    const field = (h, at, len, text) => h.set(enc.encode(text).subarray(0, len), at);
    for (const path of Object.keys(files).sort()) {
      const data = files[path], h = new Uint8Array(512);
      field(h, 0, 100, path);
      field(h, 100, 8, "0000644\0"); field(h, 108, 8, "0000000\0"); field(h, 116, 8, "0000000\0");
      field(h, 124, 12, data.length.toString(8).padStart(11, "0") + "\0");
      field(h, 136, 12, "00000000000\0");
      field(h, 148, 8, "        ");
      h[156] = 0x30;                                  // a regular file
      field(h, 257, 8, "ustar\x0000");
      field(h, 148, 8, h.reduce((a, b) => a + b, 0).toString(8).padStart(6, "0") + "\0 ");
      blocks.push(h, data, new Uint8Array((512 - (data.length % 512)) % 512));
    }
    blocks.push(new Uint8Array(1024));
    const out = new Uint8Array(blocks.reduce((a, b) => a + b.length, 0));
    let at = 0;
    for (const b of blocks) { out.set(b, at); at += b.length; }
    return out;
  }
  // bundle.json's subject inside a plain tar, or null
  function tarSubject(tar) {
    for (let at = 0; at + 512 <= tar.length;) {
      const h = tar.subarray(at, at + 512);
      if (!h.some((b) => b)) return null;
      const name = latin1(h.subarray(0, 100)).replace(/\0.*$/s, "").replace(/^(\.\/)+/, "");
      const size = parseInt(latin1(h.subarray(124, 136)).replace(/\0.*$/s, "").trim() || "0", 8);
      if (!(size >= 0)) return null;
      if (name === "bundle.json" && (h[156] === 0x30 || h[156] === 0)) {
        try { return JSON.parse(new TextDecoder().decode(tar.subarray(at + 512, at + 512 + size))).subject || null; }
        catch (e) { return null; }
      }
      at += 512 + Math.ceil(size / 512) * 512;
    }
    return null;
  }

  // files the person picked one by one, as [{path, file}]
  const picks = (files) => [...files].map((file) => ({ path: file.name, file }));
  // The files of a drop, [{path, file}], or a promise of them when a folder was dropped, whose files are read from every
  // level (hidden files and Python's own caches left out). The entries are asked for now, because the drop's data is gone
  // once its event ends.
  function dropped(data) {
    const entries = [...data.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    if (!entries.some((e) => e.isDirectory)) return picks(data.files);
    const ask = (how) => new Promise((yes, no) => how(yes, no));
    const files = [];
    const walk = async (entry, under) => {
      if (/^\.|^__pycache__$/.test(entry.name)) return;
      const path = under + entry.name;
      if (entry.isFile) {
        files.push({ path, file: await ask((yes, no) => entry.file(yes, no)) });
        if (files.length > FOLDER_MAX_FILES)
          throw Object.assign(new Error("The folder holds more than " + FOLDER_MAX_FILES + " files. Drop one that holds only " +
                                        "this kernel's files."), { short: "Too many files in the folder" });
        return;
      }
      const reader = entry.createReader();
      for (let some; (some = await ask((yes, no) => reader.readEntries(yes, no))).length;)   // up to 100 at a time
        for (const e of some) await walk(e, path + "/");
    };
    const all = (async () => {
      for (const e of entries) await walk(e, "");
      if (!files.length) throw Object.assign(new Error("Every file in the folder is hidden, or it is empty."), { short: "No files in the folder" });
      return files;
    })();
    all.catch(() => {});                             // take reports it when its turn comes
    return all;
  }

  const PURE = { INLINE_MAX_BYTES, SUBJECT_RE, SUBJECT_MAX, subjectFor, elfSections, cubinFacts, roleOf, libraryDisplay, matchSources,
                 layout, overCap, dropped, stageOf, bundleFiles, tarOf, tarSubject };
  if (typeof module === "object" && module.exports) module.exports = PURE;
  if (typeof document === "undefined") return;

  // ---- the dialog
  // a refusal's few words, by the serve's code; its own words go on hover (importview's codes, IMPORT_BINARY.md)
  const SHORT = {
    name_taken: "Name taken: change the subject", subject_collision: "Name taken: change the subject",
    subject_mismatch: "Subject differs from the bundle",
    missing_source: "Source files are missing", arch_mismatch: "The arch does not match", bad_cubin: "Not a readable cubin",
    unknown_kernel: "A kernel is missing", too_big: "Too big for an import", public_serve: "This server takes no imports",
    person_hour_budget: "No builds left this hour", space_full: "Workspace full: delete a kernel",
    unreachable: "No answer: press Import again", bad_subject: "The subject is too long",
  };
  const $ = (id) => document.getElementById(id);
  // picked: the files chosen so far, [{path, bytes, text}]; facts: what the chosen cubin says, read once per choice (null, or
  // {error} when it cannot be read); reading: choices still being read, in turn, behind `reads`; choice: how many times
  // the selection was cleared, so a read that began before a Clear adds nothing
  let dlg = null, picked = [], busy = false, bundleSubject = null, facts = null, reading = 0, reads = Promise.resolve();
  let choice = 0;
  // whether the person chose to import without the sources they do not have (kiWithout), until the files change
  let without = false;

  async function sha(bytes) {
    if (!(root.crypto && crypto.subtle)) throw Object.assign(new Error("This page reads files only over https or on this computer."), { short: "This page needs https" });
    return [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  async function gzip(u8) {
    if (typeof CompressionStream === "undefined") return u8;
    return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer());
  }
  // The first `max` bytes a picked bundle expands to, or null where the browser cannot read gzip. It stops there, so a
  // bundle that expands without end never fills the tab.
  async function gunzipHead(u8, max) {
    if (u8[0] !== 0x1f || u8[1] !== 0x8b) return u8.subarray(0, max);
    if (typeof DecompressionStream === "undefined") return null;
    const reader = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
    const out = new Uint8Array(max);
    let n = 0;
    try {
      while (n < max) {
        const { done, value } = await reader.read();
        if (done) break;
        const take = Math.min(value.length, max - n);
        out.set(value.subarray(0, take), n);
        n += take;
      }
    } finally {
      reader.cancel().catch(() => {});
    }
    return out.subarray(0, n);
  }
  function b64(u8) {
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }

  // the status line: a few words, the rest on hover
  function say(short, long, isBad) {
    const el = $("kiStatus");
    el.textContent = short || "";
    el.title = long || "";
    el.className = "kc-status" + (isBad ? " kc-bad" : "");
  }

  function ensure() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.id = "kcImport";
    dlg.className = "kc-dlg kc-new";
    dlg.setAttribute("aria-labelledby", "kiTitle");
    const opt = (v) => `<option value="${v}">${v === "other" ? "other or unknown" : v}</option>`;
    dlg.innerHTML = `<form method="dialog" class="kc-frame" id="kiForm">
      <div class="kc-head"><h2 id="kiTitle">Import cubin</h2>
        <button type="button" class="kc-x" id="kiX" aria-label="Close">✕</button></div>
      <div class="kc-body">
        <p class="kc-hint">Choose or drop one <code>.cubin</code> with the source it was built from, and its PTX and IR files
          if you have them. A folder or a <code>.tar.gz</code> bundle works too. Nothing is compiled again.
          <a href="dsl.html#hand" target="_blank" rel="noopener">How to get these files from Triton or CuTe DSL</a></p>
        <button type="button" class="kc-btn" id="kiPick">Choose files${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
        <button type="button" class="kc-btn" id="kiClear" hidden>Clear</button>
        <input type="file" id="kiFiles" multiple hidden>
        <ul class="kc-hint" id="kiList"></ul>
        <label class="kc-lbl" for="kiSubject">Subject</label>
        <input id="kiSubject" class="kc-input" autocomplete="off" spellcheck="false"
               placeholder="triton.my_kernel" data-tip="help"
               title="The import's name: letters, digits, underscores, dots and dashes, at most 123 characters.">
        <label class="kc-lbl" for="kiDsl">Made by</label>
        <select id="kiDsl" class="kc-input">${DSLS.map(opt).join("")}</select>
        <div class="kc-status" id="kiStatus" role="status" aria-live="polite"></div>
        <button type="button" class="kc-btn" id="kiWithout" hidden>Import without them</button>
      </div>
      <div class="kc-foot"><span class="kc-gap"></span>
        <button type="button" class="kc-btn" id="kiCancel">Cancel</button>
        <button type="submit" class="kc-btn kc-primary" id="kiGo" disabled>Import</button>
      </div></form>`;
    document.body.appendChild(dlg);
    $("kiX").onclick = $("kiCancel").onclick = () => { if (!busy) dlg.close(); };
    dlg.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); });     // Escape waits for the import too
    $("kiPick").onclick = () => $("kiFiles").click();
    $("kiClear").onclick = () => { if (!busy) clear(); };
    $("kiFiles").onchange = (e) => { take(picks(e.target.files)); e.target.value = ""; };
    dlg.addEventListener("dragover", (e) => e.preventDefault());
    $("kiWithout").onclick = () => { without = true; go(); };
    dlg.addEventListener("drop", (e) => { e.preventDefault(); take(dropped(e.dataTransfer)); });
    $("kiSubject").oninput = $("kiDsl").onchange = check;
    $("kiForm").addEventListener("submit", (e) => { e.preventDefault(); go(); });
    return dlg;
  }

  // Add the files (dropped's array, or its promise for a folder) to those chosen so far, so a cubin and its source can
  // come from two folders: a file of the same path takes the old one's place, and a new cubin starts the choice again.
  // Each choice is read in turn, and Import waits for every one. Clear and a reopened dialog drop the choices still
  // being read too (`choice` tells them apart), and no later choice waits for those. A choice that cannot be read
  // empties the selection, so the list never names a file whose old bytes would go in its place.
  function take(chosen) {
    if (busy || chosen.length === 0) return;
    const mine = choice;
    reading++;
    $("kiGo").disabled = true;
    $("kiClear").hidden = false;
    reads = reads.then(() => chosen).then((list) => (mine === choice ? add(list, mine) : null)).then(() => null, (e) => e).then((err) => {
      if (mine !== choice) return;
      reading--;
      if (err) {
        empty();
        check();                                     // the subject and "Made by" as for no file
        say(err.short || "The files could not be read", (err && err.message) || String(err), true);
      } else {
        paintList();
        if (!reading) check();
      }
    });
  }
  async function add(list, mine) {
    const paths = new Set(list.map((f) => f.path));
    if (paths.size < list.length)
      throw Object.assign(new Error("Two of the files chosen together have the same name, and an import cannot tell them " +
                                    "apart. Choose only the one this kernel was built from."),
                          { short: "Two files share a name" });
    // A cubin in place of one already chosen starts the choice again: the files chosen with the old cubin go too, so
    // another build's source never stands for this one's under a name both line tables share
    const anew = ofRole("cubin").length > 0 && list.some((f) => roleOf(f.path) === "cubin");
    const kept = anew ? [] : picked.filter((f) => !paths.has(f.path));
    const size = list.reduce((a, f) => a + f.file.size, 0) + kept.reduce((a, f) => a + f.bytes.length, 0);
    if (size > READ_MAX_BYTES)
      throw Object.assign(new Error("The files chosen come to " + size + " bytes, and a bundle holds at most " +
                                    READ_MAX_BYTES + "."), { short: "Over 128 MiB: choose fewer files" });
    const read = await Promise.all(list.map(async ({ path, file }) => {
      const bytes = new Uint8Array(await file.arrayBuffer());
      return { path, bytes, text: ["bundle", "cubin"].includes(roleOf(path)) || isText(bytes) };
    }));
    if (mine !== choice) return;                     // cleared while it was read
    picked = kept.concat(read);
    without = false;
    if (bundleSubject && $("kiSubject").value === bundleSubject) $("kiSubject").value = "";
    bundleSubject = null;
    const bundle = picked.length === 1 && roleOf(picked[0].path) === "bundle" ? picked[0] : null;
    if (bundle && bundle.bytes.length <= INLINE_MAX_BYTES) {
      const head = await gunzipHead(bundle.bytes, MANIFEST_HEAD_BYTES).catch(() => null);
      if (mine !== choice) return;
      bundleSubject = head ? tarSubject(head) : null;
      if (bundleSubject) $("kiSubject").value = bundleSubject;
    }
    // what the one cubin says, read once for this choice rather than at each keystroke of the subject
    facts = null;
    const cubins = ofRole("cubin"), ptxs = ofRole("ptx");
    if (cubins.length === 1 && ptxs.length <= 1) {
      try { facts = cubinFacts(cubins[0].bytes, ptxs.length ? new TextDecoder().decode(ptxs[0].bytes) : ""); }
      catch (e) { facts = { error: e }; }
    }
  }
  function isText(bytes) {
    try { new TextDecoder("utf-8", { fatal: true }).decode(bytes); return true; } catch (e) { return false; }
  }
  // No file chosen; a bundle's subject goes with its bundle
  function empty() {
    picked = []; facts = null; without = false;
    if (bundleSubject && $("kiSubject").value === bundleSubject) $("kiSubject").value = "";
    bundleSubject = null;
    paintList();
  }
  // Clear: no file chosen, and no choice still being read will add one
  function clear() {
    choice++;
    reading = 0; reads = Promise.resolve();
    empty();
    check();
  }

  // One line for each file that goes into the import, and one for those that do not, their names on hover
  function paintList() {
    const parts = facts && !facts.error ? layout(picked, facts.lineFiles) : { sources: [], library: [], unused: [] };
    const unused = parts.unused, left = new Set(unused.map((f) => f.path));
    // a source's hover names the cubin's own path for it, which a file from another folder may not be the right one for
    const origins = new Map(parts.sources.concat(parts.library).map((f) => [f.path, f.origin]));
    const kindOf = (f) => (origins.has(f.path) ? "source" : roleOf(f.path));
    const hover = (f) => f.path + ((origins.get(f.path) || f.path) === f.path ? "" : ", for the cubin's " + origins.get(f.path));
    const line = (text, title) => {
      const li = document.createElement("li");
      li.textContent = text;
      li.title = title || "";
      return li;
    };
    $("kiList").replaceChildren(
      ...picked.filter((f) => !left.has(f.path)).map((f) => line(nameOf(f.path) + " · " + kindOf(f), hover(f))),
      ...(left.size ? [line((left.size === 1 ? nameOf(unused[0].path) : left.size + " other files") + " · not used", [...left].join(", "))] : []));
    $("kiClear").hidden = !picked.length;
  }

  const ofRole = (role) => picked.filter((f) => roleOf(f.path) === role);
  const refuse = (short, long) => { say(short, long, true); return null; };

  // The subject offered for loose files: the DSL and the kernel's name, as kscope_capture's assemble.subject names it. A
  // character a subject cannot hold becomes "_", and a name too long for a subject, as CuTe DSL's often are (they spell
  // out each argument's type), is cut. Either way it ends in a hash of the whole name, so two names that come out alike
  // still import as two kernels, and each rebuild of one kernel as versions of one.
  function subjectFor(dsl, kernel) {
    const whole = dsl + "." + kernel;
    const clean = whole.replace(/[^A-Za-z0-9_.-]/gu, "_");     // one "_" per character, as Python's re counts them
    if (clean === whole && whole.length <= SUBJECT_MAX) return whole;
    let h = 0x811c9dc5;                                        // FNV-1a, 32 bits, over UTF-16 code units
    for (let i = 0; i < whole.length; i++) h = Math.imul(h ^ whole.charCodeAt(i), 0x01000193) >>> 0;
    return clean.slice(0, SUBJECT_MAX - 9) + "_" + h.toString(16).padStart(8, "0");
  }

  // The refusals the page can say before it asks: which files, and what the subject may be. -> {facts, subject}, where
  // facts is null for a bundle, or null when the import cannot go yet. While an import is under way it says nothing,
  // since that import keeps the subject and files it was sent with.
  function check() {
    if (busy) return null;
    const typed = $("kiSubject").value.trim();
    const bundle = ofRole("bundle");
    $("kiSubject").readOnly = !!bundleSubject;
    $("kiDsl").disabled = bundle.length > 0;
    $("kiGo").disabled = true;
    $("kiWithout").hidden = true;
    if (!picked.length) { say("", ""); return null; }
    if (bundle.length && picked.length > 1)
      return refuse("Choose the bundle by itself", "A bundle (.tar.gz) already holds its cubin and files.");
    if (bundle.length && bundle[0].bytes.length > INLINE_MAX_BYTES)
      return refuse("Over 6 MB: import loose files", "The page imports at most " + INLINE_MAX_BYTES + " bytes at once. " +
                    "Choose the kernel's own .cubin and Python files instead of the bundle, without the IR, which is often the largest part.");
    const cubins = ofRole("cubin"), ptxs = ofRole("ptx");
    if (!bundle.length && cubins.length !== 1)
      return refuse(cubins.length ? "Choose only one cubin" : "Add the kernel's .cubin file",
                    "An import is one .cubin, with its source, PTX and IR files. Each build of a Triton or CuTe DSL kernel " +
                    "writes a cubin of its own, so drop the folder of one build.");
    if (ptxs.length > 1) return refuse("Choose only one PTX file", "An import keeps one PTX file beside its cubin.");
    if (!bundle.length) {
      if (!facts) return null;                                 // still being read
      if (facts.error) return refuse(facts.error.short || "Not a readable cubin", facts.error.message);
      if (!facts.kernels.length) return refuse("This cubin has no kernel", "It names no kernel that a program can launch. Choose the cubin of the kernel itself.");
      const parts = layout(picked, facts.lineFiles), { missing, ambiguous } = parts;
      const cap = overCap(parts);
      if (cap) return refuse(...cap);
      // a library's own file that was not chosen is no reason to stop: few people know where theirs is (layout)
      const own = missing.filter((p) => !libraryDisplay(p));
      if (ambiguous.length && !without) {
        $("kiWithout").hidden = false;
        return refuse("Several files are called " + ambiguous[0], "It is not clear which chosen file is which: " + ambiguous.join(", ") +
                      ". Press Clear and drop the folder that holds them in their own folders, or import without them to see the " +
                      "SASS with no text for their lines.");
      }
      if (own.length && !without) {
        $("kiWithout").hidden = false;
        return refuse("Also choose " + nameOf(own[0]) + (own.length > 1 ? " and " + (own.length - 1) + " more" : ""),
                      "The kernel was also built from these files: " + own.join(", ") + ". Choose them too, under the same " +
                      "names, or import without them to see the SASS with no text for their lines.");
      }
      $("kiSubject").placeholder = subjectFor($("kiDsl").value, facts.kernels[0]);
    }
    // a bundle's own subject stands when none is typed; loose files take the placeholder's
    const subject = typed || (!bundle.length ? $("kiSubject").placeholder : "");
    // the length first: the pattern caps it too, and would call a long name's letters wrong
    if (subject.length > SUBJECT_MAX)
      return refuse("The subject is too long", "A subject has at most " + SUBJECT_MAX + " characters, because the " +
                    "server names the kernel imp__ and the subject, in at most 128. " +
                    (bundleSubject ? "Capture the bundle again under a shorter one." : "Type a shorter one."));
    if (subject && !SUBJECT_RE.test(subject))
      return refuse("Subject: letters, digits, _ . -", "A subject starts with a letter, a digit or _, then letters, " +
                    "digits, _ . and -.");
    const f = bundle.length ? null : facts;
    if (f) sayReady(f); else say("a bundle", "");
    $("kiGo").disabled = reading > 0;
    return { facts: f, subject };
  }

  // What will be imported, in a few words, and what it will lack: the source's link to the SASS, or some files' text
  function sayReady(f) {
    const count = (n, what) => n + " " + what + (n === 1 ? "" : "s");
    const bare = layout(picked, f.lineFiles).missing.map((p) => libraryDisplay(p) || p);
    const lacks = !f.lineFiles.length ? " · no line information" : bare.length ? " · " + count(bare.length, "file") + " without text" : "";
    say(f.arch + " · " + count(f.kernels.length, "kernel") + lacks,
        "Kernels: " + f.kernels.join(", ") + "." +
        (!f.lineFiles.length ? " The cubin does not say which source line each instruction came from, so the source and the SASS " +
                               "will not be linked. CuTe DSL writes that only with CUTE_DSL_LINEINFO=1, and Triton unless " +
                               "TRITON_DISABLE_LINE_INFO is set."
         : bare.length ? " Without text: " + bare.join(", ") + ". Choose such a file too to see its lines." : ""));
  }

  async function go() {
    // Remember the navigation before packing the bundle so the import leaves a later choice alone.
    // If the imported kernel is already open or loading, openKernel reloads it.
    const nav = window.KSubject ? KSubject.navigation() : null;
    const ready = check();
    if (busy || reading || !ready) return;
    const { facts: f, subject } = ready;
    busy = true;
    $("kiGo").disabled = true;
    let r;
    try {
      const bundle = ofRole("bundle")[0];
      const bytes = bundle ? bundle.bytes : await gzip(tarOf(await bundleFiles(picked, f, subject, $("kiDsl").value, sha)));
      if (bytes.length > INLINE_MAX_BYTES)
        throw Object.assign(new Error("The files come to " + bytes.length + " bytes when compressed, and the page imports at " +
                                      "most " + INLINE_MAX_BYTES + ". The cubin and your own sources are enough to read a kernel."),
                            { short: ofRole("ir").length ? "Over 6 MB: leave out the IR" : ofRole("ptx").length
                                     ? "Over 6 MB: leave out the PTX" : "Over the 6 MB import cap" });
      say("Importing" + /* not a wait: an action label, input hint or layout measurement. */ "…", "The server checks the cubin with ptxas and nvdisasm.");
      r = await Panes.op("import_binary", Object.assign({ bundle_b64: b64(bytes) }, subject ? { subject } : {}));
      if (!r || r.ok !== true || r.stage !== "done")
        throw Object.assign(new Error((r && (r.error || r.message)) || "the server said no"),
                            { short: SHORT[r && (r.code || r.stage)] || "The import was refused" });
    } catch (e) {
      busy = false;
      // a refusal stays on screen until the person changes something; Import may be pressed again
      say(e.short || "The import failed", e.message, true);
      $("kiGo").disabled = reading > 0;
      return;
    }
    busy = false;
    dlg.close();
    clear();
    // The import is done whatever opening it says: the toast reports both, and a bundle's launch, which is kept apart
    // from its cubin and on a public server not at all (import_launches._bundle_launch)
    let unopened = null;
    try { if (window.KCatalog && KCatalog.openKernel) await KCatalog.openKernel(r.name, r.version_row, nav); }
    catch (e) { unopened = (e && e.message) || String(e); }
    const launch = r.launch && r.launch.ok !== true ? r.launch : null;
    const stored = r.launch && r.launch.ok === true && r.launch.unchanged === false;
    const done = !r.unchanged ? "Imported " + r.name + " (" + (r.kernels || []).join(", ") + ")"
      : r.name + " already holds this cubin, so " + (stored ? "only its new launch was stored" : "nothing was added. To add files, import it under another subject");
    if (window.KCatalog && KCatalog.toast)
      KCatalog.toast(done + (launch ? ". Its launch was not kept: " + (launch.error || launch.code) : "") +
                     (unopened ? ". It could not be opened: " + unopened : ""));
  }

  function open() {
    ensure();
    if (!busy) { clear(); $("kiSubject").value = ""; }
    if (!dlg.open) dlg.showModal();
  }
  // Offered where this serve takes the page's import (status page_import) and outside a visitor's preview
  function offered() {
    const st = window.UICaps && UICaps.status ? UICaps.status() : null;
    return !!(st && st.page_import) && !(window.Panes && Panes.preview && Panes.preview());
  }
  root.KCubinImport = Object.assign({ open, offered }, PURE);
})(typeof window !== "undefined" ? window : globalThis);
