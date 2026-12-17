# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pytest==9.1.1", "numpy==2.5.3", "zstandard==0.25.0", "pyelftools==0.33", "blake3==1.0.10",
#                 "mcp==1.30.0", "h5py==3.16.0", "modal==1.5.5", "libclang==18.1.1"]
# ///
"""contract_smoke.py — ONE cheap real invocation per DECLARED public surface.

`make api-check` only reads imports; this proves each surface units.toml
declares can be invoked: modules import in a child interpreter, symbols are
looked up, CLIs answer `--help` naming every declared flag, artifacts parse at
format level (a file that exists but does not parse FAILS), crates answer
`cargo metadata`. HTTP, MCP, js and unknown kinds are UNMEASURABLE.

Outcomes: ok, uninstalled (this checkout lacks a build, venv or declared
dependency: never green, never a failure), FAIL, UNMEASURABLE. A declaration
that cannot be trusted, or zero surfaces verified ok, REFUSES (exit 2).
`--selftest` drives every outcome and refusal over a forged tree.

    python3 scripts/contract_smoke.py [--list] [--verbose] [--only UNIT]
                                      [--format json] [--selftest]

Exit: 0 = no FAIL and nothing uninstalled, 1 = at least one FAIL, 2 = REFUSED,
97 = NOT MEASURED: a surface is uninstalled here (0 with --allow-skip). Stdlib only.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import glob as globmod
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOML_REL = "units.toml"

OK = "ok"
FAIL = "FAIL"
UNINSTALLED = "uninstalled"
UNMEASURABLE = "UNMEASURABLE"
STATES = (OK, UNINSTALLED, FAIL, UNMEASURABLE)
#: an uninstalled surface was not verified: exit this, never 0 (QuickRunCUDA's NOT MEASURED code)
NOT_MEASURED = 97

# the same fact in a tool's own words when it refuses
NOT_INSTALLED_OUT = re.compile(
    r"ModuleNotFoundError|No module named|NOT MEASURED|not installed|fix: set \$",
    re.I)

DIST_OF = {"yaml": "pyyaml", "PIL": "pillow", "sklearn": "scikit-learn",
           "cv2": "opencv-python", "bs4": "beautifulsoup4", "google": "protobuf",
           "dateutil": "python-dateutil"}
SKIP_DIRS = (".git", "node_modules", "__pycache__", ".venv", "target")
LIB_EXT = (".so", ".o", ".a", ".dylib")

# kinds whose exercise is a side effect or needs hardware; each with its report sentence
KIND_REFUSALS = {
    "http": ("an HTTP surface is only exercised by starting its server; that is a "
             "side effect this checker refuses"),
    "mcp": ("an MCP tool call runs on the deployed GPU server (remote side effect, "
            "spends GPU); no GPU on this box"),
}
NO_GPU_HINT = "no GPU on this box (GPU work routes to Modal), so this cannot be exercised here"
GPU_WORDS = re.compile(r"\b(gpu|silicon|ncu|nsight|modal|mcp|cuda-gdb)\b", re.I)

HELP_MARKERS = ("argparse", "ArgumentParser", "--help", "usage:", "Usage:", "usage()",
                "getopts", "docopt", "import click", "import typer")
# a pure forwarder hands `--help` to another program (lab/quickrun/QuickRunCUDA)
FORWARDER_RE = re.compile(r'exec\s+[^\n]*"\$@"|-m\s+[\w.]+\s+"\$@"')

# "usage" anywhere counts (cuda-edit's `dump --help` errors with a usage line);
# a silent non-zero exit does not
HELP_SHAPED = re.compile(r"(?im)\busage\b|^\s*(options|commands|positional arguments"
                         r"|subcommands)\b|--help")
# ...but a usage error naming the probed verb unknown is a FAIL
VERB_REJECTED = re.compile(r"invalid choice: '|No such command")


class Refusal(Exception):
    """Fail-closed: the declaration, or the run, cannot be trusted to mean anything."""



PROBE_KEYS = ("module", "symbol", "cli", "artifact", "crate", "js")
IDENT = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


class Section:
    def __init__(self, raw, root):
        self.header = raw.get("title") or raw["path"]
        self.dir_rel = raw["path"]
        self.dir_abs = os.path.join(root, self.dir_rel)
        base = os.path.basename(self.dir_rel)
        self.packages = list(raw.get("package", [])) + ([base] if IDENT.fullmatch(base) else [])
        self.surfaces = []


class Surface:
    def __init__(self, section, raw, line):
        self.section = section
        self.cell = raw["surface"]
        self.kind_cell = raw["kind"]
        self.stability = raw.get("stability", "")
        self.built = bool(raw.get("built"))
        self.specs = raw.get("probe", [])
        self.line = line
        self.kinds = parse_kinds(self.kind_cell)
        self.probes = []

    @property
    def label(self):
        flat = re.sub(r"\s+", " ", self.cell).strip()
        return flat if len(flat) <= 96 else flat[:93] + "..."

    def verdict(self):
        """FAIL if anything failed; ok only when every declared kind has a green
        probe and none went unmeasured; UNMEASURABLE otherwise."""
        if any(p.outcome == FAIL for p in self.probes):
            return FAIL
        if any(p.outcome == UNINSTALLED for p in self.probes):
            return UNINSTALLED
        if self.missing_kinds() or not self.probes or any(
                p.outcome == UNMEASURABLE for p in self.probes):
            return UNMEASURABLE
        return OK

    def missing_kinds(self):
        # one `--help` satisfies every command-ish kind of the row: it is one program
        ok = {p.kind for p in self.probes if p.outcome == OK}
        return [k for k in self.kinds if k not in ok and not (k in CMD_KINDS and ok & CMD_KINDS)]

    def why_unmeasured(self):
        out = []
        for k in self.missing_kinds():
            reasons = [p.detail for p in self.probes if p.kind == k and p.outcome == UNMEASURABLE]
            out.append("kind '%s' has no green probe%s"
                       % (k, (": " + reasons[0]) if reasons else ""))
        if not self.probes:
            out.append("the row declares no probe")
        return out


class Probe:
    def __init__(self, kind, label, primary=True):
        self.kind = kind
        self.label = label
        self.primary = primary
        self.outcome = None          # never initialised to a passing value
        self.detail = ""
        self.seconds = 0.0

    def set(self, outcome, detail=""):
        self.outcome = outcome
        self.detail = detail
        return self


class Tok:
    """One declared probe target: absent is a FAIL, or `uninstalled` when `built = true`."""
    declarative = True

    def __init__(self, text, built=False):
        self.text = text.strip()
        self.built = built
        self.shape = "ident" if IDENT.fullmatch(self.text) else "path"


def parse_kinds(cell):
    """Map the Kind cell onto probe families; unknown words stay, to surface as UNMEASURABLE."""
    kinds = []
    flat = re.sub(r"\([^)]*\)", " ", cell.replace("`", ""))   # `(candidates/)` names a
    for raw in re.split(r"[+/,]", flat):                      # thing, not a kind
        w = raw.strip().lower()
        if not w or not re.search(r"[a-z]", w):
            continue
        for key, k in (("mcp", "mcp"), ("js", "artifact"), ("javascript", "artifact"),
                       ("crate", "crate"), ("artifact", "artifact"), ("format", "artifact"),
                       ("http", "http"), ("protocol", "protocol"), ("binary", "binary"),
                       ("cli", "cli"), ("module", "module")):
            if (w.startswith(key) if key == "js" else key in w):
                break
        else:
            k = "?" + w
        if k not in kinds:
            kinds.append(k)
    return kinds


def load_toml(path, root):
    """(sections, notes); Refusal on anything that makes the enumeration untrustworthy."""
    if not os.path.isfile(path):
        raise Refusal("no such file: %s" % path)
    text = open(path, encoding="utf-8").read()
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise Refusal("%s does not parse: %s" % (path, exc))
    sections = {s["path"]: Section(s, root) for s in doc.get("section", []) if "path" in s}
    if not sections:
        raise Refusal("no [[section]] rows in %s" % path)
    lines = [i for i, ln in enumerate(text.splitlines(), 1) if ln.strip() == "[[surface]]"]
    notes = []
    for n, raw in enumerate(doc.get("surface", [])):
        where = "units.toml L%d" % (lines[n] if n < len(lines) else 0)
        sec = sections.get(raw.get("section"))
        if sec is None:
            raise Refusal("%s: section %r is not a [[section]] path" % (where, raw.get("section")))
        for k in ("surface", "kind"):
            if not raw.get(k):
                raise Refusal("%s: [[surface]] has no %s" % (where, k))
        for spec in raw.get("probe", []):
            keys = [k for k in PROBE_KEYS if k in spec]
            if (len(keys) != 1 or set(spec) - set(PROBE_KEYS) - {"of"}
                    or not isinstance(spec[keys[0]], str)
                    or (keys == ["symbol"]) != ("of" in spec)):
                raise Refusal("%s: probe %r needs exactly one string of %s "
                              "(and `of` for a symbol, only)" % (where, spec, PROBE_KEYS))
        sec.surfaces.append(Surface(sec, raw, lines[n] if n < len(lines) else 0))
    total = sum(len(s.surfaces) for s in sections.values())
    if total == 0:
        raise Refusal("ZERO surfaces declared in %s — a run over an empty set passes "
                      "vacuously, so this refuses instead" % path)
    for s in sections.values():
        if not os.path.isdir(s.dir_abs):
            notes.append("section %r: no directory %s" % (s.header[:60], s.dir_rel))
    return list(sections.values()), notes




def expand(tok_text):
    """{a,b} -> two strings; <ARCH> -> a glob."""
    out = [tok_text]
    while re.search(r"\{([^{}]*)\}", out[0]):
        nxt = []
        for s in out:
            m = re.search(r"\{([^{}]*)\}", s)
            nxt += [s[:m.start()] + alt.strip() + s[m.end():] for alt in m.group(1).split(",")]
        out = nxt
    return [re.sub(r"<[^>]*>", "*", s) for s in out]


class Env:

    def __init__(self, root, timeout, doc_path):
        self.root = root
        self.timeout = timeout
        self.doc_path = doc_path
        self.verbose = False
        self.tmp = tempfile.mkdtemp(prefix="contract_smoke.")
        atexit.register(self.cleanup)     # leave nothing behind, crash or not
        venv = os.path.join(root, "studio", ".venv", "bin", "python")
        self.python = venv if os.path.isfile(venv) else sys.executable
        # only the canonical venv's bin: /usr/bin would find /usr/bin/install for
        # an `install` command
        self.bin_dirs = [os.path.dirname(venv)] if os.path.isfile(venv) else []
        self.roots = []          # every discovered section dir + the repo root
        self.declared_exe = {}   # basename -> abs path, from path tokens in the doc
        self._index = None
        self._help_cache = {}
        self._tree_modules = None
        self._declared_deps = None

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @property
    def index(self):
        """Tracked-file index, used only to resolve bare filenames."""
        if self._index is None:
            try:
                out = subprocess.run(["git", "-C", self.root, "ls-files", "-z"],
                                     capture_output=True, timeout=60)
                self._index = [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]
            except Exception:
                self._index = []
        return self._index

    def _tracked_or_walked(self):
        """Repo-relative file paths: the git index, or a walk outside a checkout (the selftest)."""
        if self.index:
            return self.index
        out = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            rel = os.path.relpath(dirpath, self.root)
            out += [os.path.normpath(os.path.join(rel, f)) for f in filenames]
        return out

    def absence_reason(self, top):
        """Why a missing import `top` is this checkout lacking an install (its
        source is in the repo, or a unit declares it), or None."""
        if self._tree_modules is None:
            mods, deps = set(), set()
            for rel in self._tracked_or_walked():
                base = os.path.basename(rel)
                if base == "__init__.py":
                    mods.add(os.path.basename(os.path.dirname(rel)))
                elif base.endswith(".py"):
                    mods.add(base[:-3])
                elif base in ("pyproject.toml", "setup.cfg") or (
                        base.startswith("requirements") and base.endswith(".txt")):
                    deps |= _declared_deps(os.path.join(self.root, rel))
            self._tree_modules, self._declared_deps = mods, deps
        if top in self._tree_modules:
            return "its source is in the tree"
        if _norm_dist(DIST_OF.get(top, top)) in self._declared_deps:
            return "a declared dependency"
        return None

    def candidate_roots(self, section):
        seen, out = set(), []
        for r in ([section.dir_abs] if section.dir_abs else []) + [self.root] + self.roots:
            if r and r not in seen:
                seen.add(r)
                out.append(r)
        return out

    def resolve_path(self, tok, section):
        """(matches, tried) for a path-ish token against the section dir, the repo
        root and every other section dir."""
        tried = []
        for pat in expand(tok):
            pat = pat.strip()
            if pat.startswith("~"):
                cand = os.path.expanduser(pat)
                tried.append(cand)
                hits = sorted(globmod.glob(cand))
                if hits:
                    return hits, tried
                continue
            if os.path.isabs(pat):
                tried.append(pat)
                hits = sorted(globmod.glob(pat))
                if hits:
                    return hits, tried
                continue
            rel = pat[2:] if pat.startswith("./") else pat
            first = rel.split("/", 1)[0]
            for base in self.candidate_roots(section):
                # strip a leading component only when it repeats the base's name:
                # unconditionally, `arch/*/row_cache.bin` falsely matches sass-isa/docs/
                variants = [rel]
                if "/" in rel and os.path.basename(base.rstrip("/")) == first:
                    variants.append(rel.split("/", 1)[1])
                for v in variants:
                    cand = os.path.join(base, v)
                    tried.append(os.path.relpath(cand, self.root)
                                 if cand.startswith(self.root) else cand)
                    hits = sorted(globmod.glob(cand))
                    if hits:
                        return hits, tried
        return [], tried

    def resolve_exe(self, name, section, allow_path=True):
        """The venv bin and paths the doc declares first, then the section dir, then PATH."""
        if os.sep in name or name.startswith("."):
            hits, _ = self.resolve_path(name, section)
            for h in hits:
                if os.access(h, os.X_OK):
                    return h
            return None
        for d in self.bin_dirs:
            cand = os.path.join(d, name)
            if os.access(cand, os.X_OK) and os.path.isfile(cand):
                return cand
        if name in self.declared_exe:
            return self.declared_exe[name]
        if section.dir_abs:
            found = self._walk_find(section.dir_abs, name)
            if found:
                return found
        if allow_path:
            which = shutil.which(name)
            if which:
                return which
        return None

    @staticmethod
    def _walk_find(base, name, max_depth=5):
        base = os.path.abspath(base)
        for dirpath, dirnames, filenames in os.walk(base):
            depth = dirpath[len(base):].count(os.sep)
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in (".git", "node_modules", "__pycache__"))
            if name in filenames:
                cand = os.path.join(dirpath, name)
                if os.access(cand, os.X_OK) and os.path.isfile(cand):
                    return cand
        return None

    def run(self, argv, timeout=None):
        t0 = time.time()
        try:
            p = subprocess.run(argv, capture_output=True, cwd=self.tmp,
                               timeout=timeout or self.timeout)
            out = (p.stdout + p.stderr).decode("utf-8", "replace")
            return p.returncode, out, time.time() - t0
        except subprocess.TimeoutExpired:
            return None, "", time.time() - t0
        except OSError as exc:
            return -1, "OSError: %s" % exc, time.time() - t0

    def help_of(self, argv):
        key = tuple(argv)
        if key not in self._help_cache:
            self._help_cache[key] = self.run(list(argv) + ["--help"])
        return self._help_cache[key]


def index_declared_executables(env, sections):
    """Executable paths a row names resolve the same basename used bare elsewhere."""
    for sec in sections:
        for surf in sec.surfaces:
            paths = re.findall(r"`([^`\s]*/[^`\s]*)`", surf.cell) + [
                spec[k].split()[0] for spec in surf.specs for k in ("cli", "artifact")
                if k in spec and "/" in spec[k].split()[0]]
            for path in paths:
                hits, _ = env.resolve_path(path, sec)
                for h in hits:
                    if os.path.isfile(h) and os.access(h, os.X_OK):
                        env.declared_exe.setdefault(os.path.basename(h), h)



CHILD = r"""
import importlib, importlib.util, json, os, sys
spec = json.loads(sys.argv[1])
for p in spec.get("paths", []):
    if p and p not in sys.path:
        sys.path.insert(0, p)


def load_path(target):
    target = target.rstrip("/")
    parent = os.path.dirname(os.path.abspath(target))
    if os.path.isdir(target):
        parts = [os.path.basename(target)]
    else:
        parts = [os.path.splitext(os.path.basename(target))[0]]
    top = parent
    while os.path.isfile(os.path.join(top, "__init__.py")):
        parts.insert(0, os.path.basename(top))
        top = os.path.dirname(top)
    sys.path.insert(0, top)
    sys.path.insert(0, parent)
    try:
        return importlib.import_module(".".join(parts))
    except Exception:
        if os.path.isdir(target):
            raise
        name = "contract_smoke_" + parts[-1]
        s = importlib.util.spec_from_file_location(name, target)
        m = importlib.util.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
        return m


def load_dotted(target):
    parts = target.split(".")
    err = None
    for i in range(len(parts), 0, -1):
        try:
            m = importlib.import_module(".".join(parts[:i]))
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, e)
            continue
        obj = m
        for a in parts[i:]:
            obj = getattr(obj, a)
        return m
    raise ImportError(err or ("not importable: " + target))


target = spec["target"]
mod = load_path(target) if spec["mode"] == "path" else load_dotted(target)
where = getattr(mod, "__file__", "?")
missing = []
for cands in spec.get("syms", []):
    for c in cands:
        try:
            obj = mod
            for a in c.split("."):
                obj = getattr(obj, a)
            break
        except AttributeError:
            continue
    else:
        missing.append("|".join(cands))
if missing:
    print("MISSING " + ", ".join(missing))
    sys.exit(3)
print("OK %s %s" % (getattr(mod, "__name__", "?"), where))
"""


def probe_module(env, section, tok, syms, primary=True):
    label = "module %s" % tok.text
    pr = Probe("module", label, primary)
    pr.imported = None
    t0 = time.time()
    if tok.shape in ("ident",):
        target = tok.text.rstrip("()")
        cands = [target] + ["%s.%s" % (p, target) for p in section.packages]
        last, errs = "", []
        for c in cands:
            spec = {"mode": "dotted", "target": c, "syms": syms, "paths": []}
            rc, out, _ = env.run([env.python, "-c", CHILD, json.dumps(spec)])
            if rc == 0:
                pr.seconds = time.time() - t0
                pr.imported = out.split()[1] if len(out.split()) > 1 else c
                return pr.set(OK, "imported %s via %s" % (c, pr.imported))
            last = out.strip().splitlines()[-1][:160] if out.strip() else "rc=%s" % rc
            errs.append(last)
        pr.seconds = time.time() - t0
        # any candidate's missing module: only the first names the declared package
        absent = next((a for a in map(_nodep_name, errs)
                       if a and _module_in_tree(section, a)), None)
        if absent:
            return pr.set(UNINSTALLED,
                          "declared surface is in the tree; `%s` is not "
                          "importable by this interpreter (%s): %s"
                          % (absent, env.python, last))
        return pr.set(_unresolved_outcome(tok),
                      "not importable as %s: %s" % (" / ".join(cands), last))
    hits, tried = env.resolve_path(tok.text, section)
    if not hits:
        pr.seconds = time.time() - t0
        return pr.set(_unresolved_outcome(tok), "no such module path; tried %s" % _fmt_tried(tried))
    paths = [section.dir_abs] if section.dir_abs else []
    spec = {"mode": "path", "target": hits[0], "syms": syms, "paths": paths}
    rc, out, _ = env.run([env.python, "-c", CHILD, json.dumps(spec)])
    pr.seconds = time.time() - t0
    if rc == 0:
        return pr.set(OK, "imported %s" % os.path.relpath(hits[0], env.root))
    last = (out.strip().splitlines() or ["<no output>"])[-1][:200]
    own = os.path.splitext(os.path.basename(hits[0].rstrip("/")))[0]
    absent = _nodep_name(last)
    why = absent and absent != own and env.absence_reason(absent)
    if why:
        return pr.set(UNINSTALLED,
                      "%s is in the tree; its dependency `%s` (%s) is not "
                      "installed in this interpreter (%s)"
                      % (os.path.relpath(hits[0], env.root), absent, why, env.python))
    if absent and absent != own:
        return pr.set(FAIL, "%s imports `%s`, which is neither in the tree nor a "
                      "declared dependency: %s"
                      % (os.path.relpath(hits[0], env.root), absent, last))
    return pr.set(FAIL, "import of %s failed (rc=%s): %s"
                  % (os.path.relpath(hits[0], env.root), rc, last))


def probe_symbols(env, section, parent, tok, cands, primary=False):
    pr = Probe("module", "symbol %s" % tok.text, primary)
    t0 = time.time()
    if parent is None:
        return pr.set(UNMEASURABLE, "no module named beside it to look it up in")
    mode, target, paths = parent
    spec = {"mode": mode, "target": target, "syms": [cands], "paths": paths}
    rc, out, _ = env.run([env.python, "-c", CHILD, json.dumps(spec)])
    pr.seconds = time.time() - t0
    if rc == 0:
        return pr.set(OK, "%s.%s" % (os.path.basename(target.rstrip("/")), cands[0]))
    if rc == 3:
        return pr.set(_incomplete_outcome(tok),
                      "%s has no attribute %s" % (target, " / ".join(cands)))
    return pr.set(FAIL, "could not load %s to look up %s: %s"
                  % (target, cands[0], (out.strip().splitlines() or ["?"])[-1][:160]))


def _module_in_tree(section, top, max_depth=5):
    """Whether `top` is a package or module inside its declaring unit ("not
    installed here" rather than "the surface is gone")."""
    base = section.dir_abs
    if not base or not os.path.isdir(base):
        return False
    if os.path.basename(base) == top and os.path.isfile(os.path.join(base, "__init__.py")):
        return True             # the unit directory IS the package (numscope)
    for dirpath, dirnames, filenames in os.walk(base):
        if dirpath[len(base):].count(os.sep) >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", "node_modules", "__pycache__", ".venv")]
        if top in dirnames and os.path.isfile(os.path.join(dirpath, top, "__init__.py")):
            return True
        if top + ".py" in filenames:
            return True
    return False


def _nodep_name(last):
    m = re.search(r"No module named ['\"]?([\w.]+)", last or "")
    return m.group(1).split(".")[0] if m else None


def _norm_dist(name):
    return re.sub(r"[-_.]+", "_", name).lower()


def _declared_deps(path):
    """Normalized distribution names the unit's packaging files declare."""
    reqs = []
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return set()
    if path.endswith(".toml"):
        try:
            import tomllib
            data = tomllib.loads(text)
        except Exception:                 # no tomllib (<3.11) or a bad file
            return set()
        proj = data.get("project", {})
        reqs += proj.get("dependencies", [])
        for group in (list(proj.get("optional-dependencies", {}).values())
                      + list(data.get("dependency-groups", {}).values())):
            reqs += [r for r in group if isinstance(r, str)]
    elif path.endswith(".cfg"):
        m = re.search(r"(?m)^install_requires\s*=\s*\n((?:[ \t]+\S.*\n?)+)", text)
        reqs += m.group(1).split("\n") if m else []
    else:
        reqs += [ln for ln in text.splitlines() if not ln.strip().startswith("-")]
    names = set()
    for r in reqs:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", r.split("#", 1)[0])
        if m:
            names.add(_norm_dist(m.group(1)))
    return names


def _unresolved_outcome(tok):
    return UNINSTALLED if tok.built else FAIL


def _incomplete_outcome(tok):
    """It ran or imported and a declared piece is missing: never `uninstalled`."""
    return FAIL


def _fmt_tried(tried, n=4):
    return ", ".join(tried[:n]) + (" (+%d more)" % (len(tried) - n) if len(tried) > n else "")


def probe_cli(env, section, tok, kind="cli", primary=True):
    """Run one `--help`; the command's long flags must appear in its own help."""
    text = tok.text.strip()
    parts = text.split()
    pr = Probe(kind, "cli %s" % text, primary)
    t0 = time.time()
    if parts[0].lower().endswith(LIB_EXT):
        return pr.set(UNMEASURABLE, "%s is a shared object, not a program to run" % parts[0])
    head, rest = parts[0], parts[1:]
    if head in ("python", "python3"):
        argv = [env.python]
    elif os.sep in head or head.startswith((".", "~")) or head.lower().endswith(
            (".py", ".sh", ".bash")):
        hits, tried = env.resolve_path(head, section)
        runnable = [h for h in hits
                    if os.path.isfile(h) and (os.access(h, os.X_OK)
                                              or h.endswith((".py", ".sh", ".bash")))]
        if not runnable:
            if any(os.path.isdir(h) for h in hits):
                return pr.set(UNMEASURABLE, "%s is a directory, not a program" % head)
            return pr.set(_unresolved_outcome(tok),
                          "no runnable file at %r; tried %s" % (head, _fmt_tried(tried)))
        argv = [runnable[0]]
    else:
        exe = env.resolve_exe(head, section)
        if not exe:
            return pr.set(UNMEASURABLE,
                          "no executable named %r on PATH, in %s, or among the "
                          "binary paths units.toml declares" % (head, env.bin_dirs))
        argv = [exe]
    flags, prev_flag = [], False
    for a in rest:
        if a.startswith("--"):
            flags.append(a)              # asserted against the command's own help
            prev_flag = True
            continue
        if a.startswith("<") or prev_flag:
            prev_flag = False            # `<path>`, or the value of the flag before it
            continue
        argv.append(a)                   # a verb, or an interpreter switch like -m

    script = argv[0] if os.path.isfile(argv[0]) and argv[0].endswith(
        (".py", ".sh", ".bash")) else None
    if script:
        aff, read_err = _help_affordance(script)
        if read_err:
            return pr.set(FAIL, read_err)
        if aff is None:
            return pr.set(UNMEASURABLE,
                          "%s has no --help/argparse affordance in its source, and is not "
                          "a pure argv forwarder; invoking it would RUN the tool%s"
                          % (os.path.relpath(script, env.root),
                             " (" + NO_GPU_HINT + ")" if GPU_WORDS.search(open(
                                 script, encoding="utf-8", errors="replace").read(4000)) else ""))
    if script and script.endswith(".py"):
        argv = [env.python] + argv
    elif script and script.endswith((".sh", ".bash")) and not os.access(script, os.X_OK):
        argv = ["sh"] + argv

    rc, out, secs = env.help_of(tuple(argv))
    pr.seconds = time.time() - t0
    shown = " ".join(_short(a, env) for a in argv) + " --help"
    if rc is None:
        return pr.set(FAIL, "%s TIMED OUT after %ds — no help output" % (shown, env.timeout))
    if rc != 0 and VERB_REJECTED.search(out):
        return pr.set(FAIL, "%s: the verb is not accepted: %s"
                      % (shown, " ".join(out.split())[-160:]))
    if rc == 0 or HELP_SHAPED.search(out):
        if flags:
            # a whole flag: `--unit` is not satisfied by `--unitx`
            missing = [f for f in flags if not re.search(re.escape(f) + r"(?![\w-])", out)]
            if missing:
                return pr.set(FAIL, "%s ran (rc=%s) but its help never mentions %s"
                              % (shown, rc, ", ".join(missing)))
            return pr.set(OK, "%s -> rc=%s, help mentions %s" % (shown, rc, ", ".join(flags)))
        return pr.set(OK, "%s -> rc=%s, %d bytes of help" % (shown, rc, len(out)))
    absent = _nodep_name(out)
    why = absent and env.absence_reason(absent)
    if why:
        return pr.set(UNINSTALLED,
                      "%s: `%s` (%s) is not importable by this interpreter (%s)"
                      % (shown, absent, why, env.python))
    if absent:
        return pr.set(FAIL, "%s: `%s` is neither in the tree nor a declared "
                      "dependency: %s" % (shown, absent, " ".join(out.split())[-160:]))
    return pr.set(UNINSTALLED if NOT_INSTALLED_OUT.search(out) else FAIL,
                  "%s -> rc=%s, no help-shaped output: %s"
                  % (shown, rc, " ".join(out.split())[:160] or "<silent>"))


def _short(a, env):
    return os.path.relpath(a, env.root) if a.startswith(env.root) else a


def _help_affordance(script):
    """('marker'|'forwarder'|None, error); an unreadable source is its own outcome."""
    try:
        src = open(script, encoding="utf-8", errors="replace").read()
    except OSError as exc:
        return None, "cannot read %s to decide whether --help is safe: %s" % (script, exc)
    if any(m in src for m in HELP_MARKERS):
        return "marker", None
    if FORWARDER_RE.search(src):
        return "forwarder", None
    return None, None


def probe_artifact(env, section, tok, primary=True):
    pr = Probe("artifact", "artifact %s" % tok.text, primary)
    t0 = time.time()
    hits, tried = env.resolve_path(tok.text, section)
    pr.seconds = time.time() - t0
    if not hits:
        return pr.set(_unresolved_outcome(tok), "resolves to nothing; tried %s" % _fmt_tried(tried))
    path = hits[0]
    rel = os.path.relpath(path, env.root) if path.startswith(env.root) else path
    if len(hits) > 1:
        rel += " (+%d more matches)" % (len(hits) - 1)
    ok, detail = read_format(path)
    pr.seconds = time.time() - t0
    return pr.set(OK if ok else FAIL, "%s: %s" % (rel, detail))


def read_format(path):
    """Format-level read.  Existence is never the answer."""
    try:
        if os.path.islink(path):
            tgt = os.path.realpath(path)
            if not os.path.exists(tgt):
                return False, "symlink dangles -> %s" % tgt
        if os.path.isdir(path):
            n = len(os.listdir(path))
            if n == 0:
                return False, "directory is empty"
            return True, "directory, %d entries" % n
        size = os.path.getsize(path)
        if size == 0:
            return False, "file is empty (0 bytes)"
        low = path.lower()
        if low.endswith(".json"):
            obj = json.loads(open(path, encoding="utf-8").read())
            return True, "json.loads -> %s%s, %d bytes" % (
                type(obj).__name__, ("/%d keys" % len(obj)) if isinstance(obj, dict) else "", size)
        if low.endswith(".json.gz"):
            raw = gzip.open(path, "rb").read()
            obj = json.loads(raw.decode("utf-8"))
            return True, "gzip+json.loads -> %s, %d bytes -> %d" % (type(obj).__name__, size, len(raw))
        if low.endswith(".gz"):
            raw = gzip.open(path, "rb").read(1 << 20)
            return True, "gzip decodes, %d bytes -> >=%d" % (size, len(raw))
        if low.endswith(".pkl"):
            import pickletools
            ops = []
            with open(path, "rb") as fh:
                for op, arg, _pos in pickletools.genops(fh):
                    ops.append(op.name)
                    if len(ops) >= 3:
                        break
            if not ops:
                return False, "no pickle opcodes"
            return True, "pickle opcodes %s, %d bytes" % ("/".join(ops), size)
        if low.endswith((".h5", ".hdf5")):
            magic = open(path, "rb").read(8)
            if magic != b"\x89HDF\r\n\x1a\n":
                return False, "not HDF5 (magic %r)" % magic
            return True, "HDF5 magic, %d bytes" % size
        if low.endswith(".so") or low.endswith(".o"):
            magic = open(path, "rb").read(4)
            if magic != b"\x7fELF":
                return False, "not ELF (magic %r)" % magic
            return True, "ELF magic, %d bytes" % size
        if low.endswith((".js", ".css", ".html", ".md", ".txt", ".csv", ".tsv",
                         ".sh", ".py", ".toml", ".jsonl", ".cu", ".c", ".h", ".rs")):
            txt = open(path, encoding="utf-8").read()
            if not txt.strip():
                return False, "text file is blank"
            return True, "utf-8 text, %d lines / %d bytes" % (txt.count("\n") + 1, size)
        with open(path, "rb") as fh:
            head = fh.read(4096)
        if not head:
            return False, "no bytes readable"
        return True, "opaque, header %d bytes of %d readable" % (len(head), size)
    except Exception as exc:                      # a file that will not parse FAILS
        return False, "%s: %s" % (type(exc).__name__, str(exc)[:140])


def probe_crate(env, section, tok, primary=True):
    pr = Probe("crate", "crate %s" % tok.text, primary)
    t0 = time.time()
    want = tok.text.replace("-", "_")
    if not section.dir_abs:
        return pr.set(UNMEASURABLE, "section has no directory to look for a crate in")
    cargo = shutil.which("cargo")
    if cargo:
        rc, out, _ = env.run([cargo, "metadata", "--no-deps", "--offline",
                              "--format-version", "1", "--manifest-path",
                              os.path.join(section.dir_abs, "Cargo.toml")])
        pr.seconds = time.time() - t0
        if rc == 0:
            try:
                names = [p["name"].replace("-", "_") for p in json.loads(out)["packages"]]
            except Exception as exc:
                return pr.set(FAIL, "cargo metadata output unparseable: %s" % exc)
            if want in names:
                return pr.set(OK, "cargo metadata --no-deps names %s" % want)
            return pr.set(FAIL, "cargo metadata names %s, not %s" % (names, want))
    manifest = os.path.join(section.dir_abs, "Cargo.toml")
    if not os.path.isfile(manifest):
        pr.seconds = time.time() - t0
        return pr.set(FAIL, "no Cargo.toml in %s and cargo metadata unavailable" % section.dir_rel)
    txt = open(manifest, encoding="utf-8").read()
    m = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', txt)
    pr.seconds = time.time() - t0
    if m and m.group(1).replace("-", "_") == want:
        return pr.set(OK, "Cargo.toml [package] name = %s (cargo metadata unavailable)" % m.group(1))
    return pr.set(FAIL, "Cargo.toml declares %r, not %r" % (m.group(1) if m else None, want))



CMD_KINDS_ORDER = ("cli", "binary", "protocol")
CMD_KINDS = set(CMD_KINDS_ORDER)


def plan_surface(env, surf):
    sec = surf.section
    probes = []
    for k in surf.kinds:
        if k in KIND_REFUSALS:
            reason = KIND_REFUSALS[k]
            if GPU_WORDS.search(surf.cell) and "no GPU" not in reason:
                reason += "; " + NO_GPU_HINT
            probes.append(Probe(k, "%s surface" % k).set(UNMEASURABLE, reason))
        elif k.startswith("?"):
            probes.append(Probe(k, "kind %r" % k[1:])
                          .set(UNMEASURABLE, "unrecognised Kind word %r — no probe family "
                                             "knows how to invoke it" % k[1:]))
    cmd = next((k for k in CMD_KINDS_ORDER if k in surf.kinds), "cli")
    parents = {}             # module spec text -> (mode, target, paths)
    uninstalled = {}         # module spec text -> its UNINSTALLED probe
    module_probes = {}       # spec index -> its module probe
    # modules first, so a symbol's verdict does not depend on spec order
    for i, spec in enumerate(surf.specs):
        if next(k for k in PROBE_KEYS if k in spec) == "module":
            tok = Tok(spec["module"], surf.built)
            p = module_probes[i] = probe_module(env, sec, tok, [])
            if p.outcome == OK:
                parents[tok.text] = _parent(env, sec, tok, p)
            elif p.outcome == UNINSTALLED:
                uninstalled[tok.text] = p
    for i, spec in enumerate(surf.specs):
        key = next(k for k in PROBE_KEYS if k in spec)
        tok = Tok(spec[key], surf.built)
        if key == "symbol" and spec["of"].strip() not in parents and spec["of"].strip() not in uninstalled:
            # classify the symbol's module too, so a missing install is not a FAIL
            q = probe_module(env, sec, Tok(spec["of"]), [], primary=False)
            if q.outcome == UNINSTALLED:
                uninstalled[spec["of"].strip()] = q
        if key == "module":
            p = module_probes[i]
        elif key == "symbol" and spec["of"].strip() in uninstalled:
            # in the tree but not installed here: unverified, not broken
            p = Probe("module", "symbol %s" % tok.text, True).set(
                UNINSTALLED, "its module %s is not installed here: %s"
                % (spec["of"].strip(), uninstalled[spec["of"].strip()].detail))
        elif key == "symbol":
            of = Tok(spec["of"])
            parent = parents.get(of.text) or _parent(env, sec, of, None)
            p = probe_symbols(env, sec, parent, tok, [tok.text], True)
        elif key == "cli":
            p = probe_cli(env, sec, tok, cmd)
        elif key == "artifact":
            p = probe_artifact(env, sec, tok)
        elif key == "crate":
            p = probe_crate(env, sec, tok)
        else:
            p = Probe("module", "symbol %s" % tok.text).set(
                UNMEASURABLE, "a JavaScript symbol; this checker imports Python only")
        probes.append(p)
    surf.probes = probes
    return probes


def _parent(env, sec, tok, probe):
    if tok.shape == "ident":
        return ("dotted", getattr(probe, "imported", None) or tok.text, [])
    hits, _ = env.resolve_path(tok.text, sec)
    return ("path", hits[0], [sec.dir_abs]) if hits else None




def run_all(env, sections, only=None, jobs=12):
    surfaces = [s for sec in sections for s in sec.surfaces]
    if only:
        surfaces = [s for s in surfaces
                    if only.lower() in (s.section.header + " " + s.cell).lower()]
    if not surfaces:
        raise Refusal("filter %r selected ZERO surfaces" % only)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda s: plan_surface(env, s), surfaces))
    return surfaces


def report_text(sections, surfaces, notes, env, elapsed, only, out=sys.stdout):
    rows = {o: [] for o in STATES}
    for s in surfaces:
        rows[s.verdict()].append(s)
    probes = [p for s in surfaces for p in s.probes]
    pcount = {o: len([p for p in probes if p.outcome == o]) for o in STATES}

    print("contract_smoke: %s" % os.path.relpath(env.doc_path, env.root), file=out)
    print("  %d sections, %d declared surfaces%s; interpreter %s"
          % (len(sections), sum(len(s.surfaces) for s in sections),
             "" if not only else " (FILTERED to %r: %d)" % (only, len(surfaces)),
             _short(env.python, env)), file=out)
    for n in notes:
        print("  NOTE %s" % n, file=out)
    print("", file=out)

    for sec in sections:
        sel = [s for s in sec.surfaces if s in surfaces]
        if not sel:
            continue
        counts = {o: len([s for s in sel if s.verdict() == o]) for o in STATES}
        print("%-26s dir=%-24s %d surfaces: ok %d / uninstalled %d / FAIL %d / UNMEASURABLE %d"
              % (sec.header.split(" (")[0], sec.dir_rel or "<unresolved>", len(sel),
                 counts[OK], counts[UNINSTALLED], counts[FAIL],
                 counts[UNMEASURABLE]), file=out)
    print("", file=out)

    for s in surfaces:
        v = s.verdict()
        if v == OK and not env.verbose:
            continue
        print("%-13s L%-4d [%s] %s" % (v, s.line, ",".join(s.kinds), s.label), file=out)
        for r in s.why_unmeasured() if v == UNMEASURABLE else []:
            print("      why: %s" % r, file=out)
        shown = [p for p in s.probes if p.outcome != OK or env.verbose]
        for p in shown[:6]:
            print("      %-13s %-6s %s -- %s"
                  % (p.outcome, "" if p.primary else "detail", p.label, p.detail), file=out)
        if len(shown) > 6:
            print("      (+%d more probes)" % (len(shown) - 6), file=out)
        print("", file=out)

    print("SUMMARY surfaces %d = ok %d / uninstalled %d / FAIL %d / UNMEASURABLE %d"
          "  |  probes %d = ok %d / uninstalled %d / FAIL %d / UNMEASURABLE %d"
          "  |  %.1fs%s"
          % (len(surfaces), len(rows[OK]), len(rows[UNINSTALLED]), len(rows[FAIL]),
             len(rows[UNMEASURABLE]), len(probes), pcount[OK], pcount[UNINSTALLED],
             pcount[FAIL], pcount[UNMEASURABLE],
             elapsed, "  [PARTIAL RUN, filtered]" if only else ""), file=out)
    print("NOT a pass: %d uninstalled (no build/venv/install here) + %d UNMEASURABLE "
          "of %d declared surfaces were not verified here."
          % (len(rows[UNINSTALLED]), len(rows[UNMEASURABLE]), len(surfaces)), file=out)
    print("%d of %d declared surfaces verified" % (len(rows[OK]), len(surfaces)), file=out)
    return rows


def report_json(sections, surfaces, notes, env, elapsed, only, out=sys.stdout):
    doc = {
        "doc": os.path.relpath(env.doc_path, env.root),
        "sections": len(sections),
        "declared_surfaces": sum(len(s.surfaces) for s in sections),
        "measured_surfaces": len(surfaces),
        "filter": only,
        "notes": notes,
        "elapsed_s": round(elapsed, 2),
        "surfaces": [{
            "section": s.section.header, "dir": s.section.dir_rel, "line": s.line,
            "surface": s.cell, "kinds": s.kinds, "verdict": s.verdict(),
            "why": s.why_unmeasured() if s.verdict() == UNMEASURABLE else [],
            "probes": [{"kind": p.kind, "label": p.label, "primary": p.primary,
                        "outcome": p.outcome, "detail": p.detail,
                        "seconds": round(p.seconds, 2)} for p in s.probes],
        } for s in surfaces],
    }
    rows = {o: [s for s in surfaces if s.verdict() == o] for o in STATES}
    doc["totals"] = {o: len(rows[o]) for o in STATES}
    json.dump(doc, out, indent=2)
    out.write("\n")
    return rows


def list_surfaces(sections, out=sys.stdout):
    n = 0
    print("%-4s %-26s %-6s %-16s %s" % ("#", "subrepo (dir)", "line", "kind", "surface"), file=out)
    for sec in sections:
        for s in sec.surfaces:
            n += 1
            print("%-4d %-26s L%-5d %-16s %s"
                  % (n, sec.dir_rel or sec.header.split(" (")[0], s.line,
                     ",".join(s.kinds), s.label), file=out)
    print("\nTOTAL declared surfaces: %d in %d sections" % (n, len(sections)), file=out)
    return n


# selftest controls: every outcome and every refusal is driven

GOOD_MOD = "GOOD_CONST = 1\n\n\ndef good_fn():\n    return 1\n"
GOOD_CLI = ("import argparse\np = argparse.ArgumentParser(prog='goodcli')\n"
            "p.add_argument('--layout')\np.parse_args()\n")
VERB_CLI = ("import argparse\np = argparse.ArgumentParser(prog='verbcli')\n"
            "sub = p.add_subparsers(dest='verb', required=True)\n"
            "sub.add_parser('run').add_argument('--layout')\np.parse_args()\n")
NOHELP_CLI = "import sys\nopen('SIDE_EFFECT','w').write('ran')\nsys.exit(0)\n"
BROKEN_MOD = "from deleted_helper_zz import thing\n"
BROKEN_CLI = "import deleted_helper_zz\n" + GOOD_CLI
DEP_MOD = "import forged_dep_zz\n"          # declared in unitA/requirements.txt
POOL_MOD = ("def run_batch(plan, *, root, timeout):\n    pass\n\n\n"
            "class WorkerTimeout(Exception):\n    pass\n")

# name -> (surface kind, probe specs, extra fields); each row's surface text is its name
FORGED_ROWS = {
    "good module": ("module", [{"module": "tools/good_mod.py"},
                               {"symbol": "GOOD_CONST", "of": "tools/good_mod.py"},
                               {"symbol": "good_fn", "of": "tools/good_mod.py"}], {}),
    "absent module": ("module", [{"module": "tools/absent_module_xyz.py"}], {}),
    "absent symbol": ("module", [{"module": "tools/good_mod.py"},
                                 {"symbol": "NO_SUCH_SYMBOL_XYZ", "of": "tools/good_mod.py"}], {}),
    "good json": ("artifact", [{"artifact": "data/good.json"}], {}),
    "corrupt json": ("artifact", [{"artifact": "data/corrupt.json"}], {}),
    "absent artifact": ("artifact", [{"artifact": "data/absent_artifact_xyz.json"}], {}),
    "absent built artifact": ("artifact", [{"artifact": "data/absent_product_xyz.bin"}],
                              {"built": True}),
    "good cli": ("CLI", [{"cli": "bin/goodcli.py --layout"}], {}),
    "prefix flag cli": ("CLI", [{"cli": "bin/goodcli.py --lay"}], {}),
    "nohelp cli": ("CLI", [{"cli": "bin/nohelp.py"}], {}),
    "good verb cli": ("CLI", [{"cli": "bin/verbcli.py run --layout"}], {}),
    "misspelled verb cli": ("CLI", [{"cli": "bin/verbcli.py runx"}], {}),
    "absent cli": ("CLI", [{"cli": "bin/absent_command_xyz"}], {}),
    "http": ("HTTP", [], {}),
    "no-probe protocol": ("protocol", [], {}),
    "broken module": ("module", [{"module": "tools/broken_mod.py"}], {}),
    "dep module": ("module", [{"module": "tools/dep_mod.py"}], {}),
    "dep module symbol": ("module", [{"module": "tools/dep_mod.py"},
                                     {"symbol": "anything", "of": "tools/dep_mod.py"}], {}),
    "dep symbol first": ("module", [{"symbol": "anything", "of": "tools/dep_mod.py"},
                                    {"module": "tools/dep_mod.py"}], {}),
    "dep symbol alone": ("module", [{"symbol": "anything", "of": "tools/dep_mod.py"}], {}),
    "broken cli": ("CLI", [{"cli": "bin/brokencli.py --layout"}], {}),
    "js symbols": ("browser module", [{"artifact": "data/app.js"}, {"js": "App.render"}], {}),
    "installed words": ("module", [{"module": "tools/renamed_away_xyz.py"}],
                        {"stability": "installed by the release script"}),
    "dotted module": ("module", [{"module": "forgedpkg_zz.pool"},
                                 {"symbol": "run_batch", "of": "forgedpkg_zz.pool"},
                                 {"symbol": "WorkerTimeout", "of": "forgedpkg_zz.pool"}], {}),
    "dotted absent symbol": ("module", [{"module": "forgedpkg_zz.pool"},
                                        {"symbol": "copy", "of": "forgedpkg_zz.pool"}], {}),
}


def _toml_str(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[%s]" % ", ".join(_toml_str(x) for x in v)
    if isinstance(v, dict):
        return "{%s}" % ", ".join("%s = %s" % (k, _toml_str(x)) for k, x in v.items())
    return json.dumps(v)


def _forged_toml(rows, section="unitA"):
    out = ['[[section]]\npath = "unitA"\n', '[[section]]\npath = "unitC"\n'
           'package = ["forgedpkg_zz"]\n']
    for name, (kind, specs, extra) in rows.items():
        fields = {"section": "unitC" if name.startswith("dotted") else section,
                  "surface": name, "kind": kind, "consumers": "x", "stability": "y"}
        fields.update(extra)
        if specs:
            fields["probe"] = specs
        out.append("[[surface]]\n" + "".join("%s = %s\n" % (k, _toml_str(v))
                                             for k, v in fields.items()))
    return "\n".join(out)


def _forge_tree(base):
    ua = os.path.join(base, "unitA")
    for d in ("tools", "data", "bin"):
        os.makedirs(os.path.join(ua, d), exist_ok=True)
    files = {"tools/good_mod.py": GOOD_MOD, "data/good.json": '{"a": 1, "b": [2, 3]}',
             "data/corrupt.json": "{this is not json,,,", "bin/goodcli.py": GOOD_CLI,
             "bin/nohelp.py": NOHELP_CLI, "bin/verbcli.py": VERB_CLI, "tools/broken_mod.py": BROKEN_MOD,
             "tools/dep_mod.py": DEP_MOD, "bin/brokencli.py": BROKEN_CLI,
             "data/app.js": "export const App = {};\n",
             "requirements.txt": "forged-dep-zz>=1.0  # x\n"}
    for rel, text in files.items():
        open(os.path.join(ua, rel), "w").write(text)
    pkg = os.path.join(base, "unitC", "python", "forgedpkg_zz")
    os.makedirs(pkg, exist_ok=True)
    open(os.path.join(pkg, "__init__.py"), "w").write("")
    open(os.path.join(pkg, "pool.py"), "w").write(POOL_MOD)
    return base


def _verdicts(base, toml_text, timeout):
    path = os.path.join(base, "units.toml")
    open(path, "w").write(toml_text)
    sections, _ = load_toml(path, base)
    env = Env(base, timeout, path)
    index_declared_executables(env, sections)
    surfaces = run_all(env, sections, jobs=8)
    return {s.cell: s for s in surfaces}, env


def selftest(timeout=60):
    """Drive ok, uninstalled, FAIL, UNMEASURABLE and every refusal on a forged tree."""
    base = tempfile.mkdtemp(prefix="contract_smoke_selftest.")
    checks, bad = [], []

    def expect(name, got, want):
        checks.append(name)
        mark = "ok" if got == want else "MISMATCH"
        print("  [%s] %-46s want=%-13s got=%s" % (mark, name, want, got))
        if got != want:
            bad.append(name)

    try:
        _forge_tree(base)
        print("SELFTEST forged tree: %s" % base)
        saved_pp = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [os.path.join(base, "unitC", "python")] + ([saved_pp] if saved_pp else []))
        try:
            key, env = _verdicts(base, _forged_toml(FORGED_ROWS), timeout)
        finally:
            if saved_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = saved_pp
        try:
            v = {name: key[name].verdict() for name in FORGED_ROWS}
            for name, want, what in (
                    ("good module", OK, "positive control: real module + symbols"),
                    ("absent module", FAIL, "forged broken surface: module path absent"),
                    ("absent symbol", FAIL, "forged broken surface: symbol missing"),
                    ("good json", OK, "positive control: artifact parses"),
                    ("corrupt json", FAIL, "format-level read: file EXISTS but is not JSON"),
                    ("absent artifact", FAIL, "forged broken surface: artifact absent"),
                    ("absent built artifact", UNINSTALLED, "absent, built = true: uninstalled"),
                    ("good cli", OK, "positive control: CLI --help + declared flag"),
                    ("prefix flag cli", FAIL, "a flag the help names only as a prefix is FAIL"),
                    ("nohelp cli", UNMEASURABLE, "no --help affordance is UNMEASURABLE"),
                    ("good verb cli", OK, "positive control: a real verb's help + flag"),
                    ("misspelled verb cli", FAIL, "a verb argparse rejects is FAIL, not help"),
                    ("absent cli", FAIL, "forged broken surface: command absent"),
                    ("http", UNMEASURABLE, "HTTP surface is UNMEASURABLE"),
                    ("no-probe protocol", UNMEASURABLE, "a row with no probe is UNMEASURABLE"),
                    ("broken module", FAIL, "import of a deleted in-tree helper is FAIL"),
                    ("dep module", UNINSTALLED, "missing DECLARED dependency is uninstalled"),
                    ("dep module symbol", UNINSTALLED,
                     "a symbol of an uninstalled module is uninstalled, not FAIL"),
                    ("dep symbol first", UNINSTALLED,
                     "the same, with the symbol's spec before its module's"),
                    ("dep symbol alone", UNINSTALLED,
                     "the same, with no module spec for the symbol's module"),
                    ("broken cli", FAIL, "CLI crashing on a deleted helper is FAIL"),
                    ("js symbols", UNMEASURABLE, "JavaScript symbols are UNMEASURABLE"),
                    ("installed words", FAIL, "row words excuse nothing; only built does"),
                    ("dotted module", OK, "positive control: dotted module + symbols"),
                    ("dotted absent symbol", FAIL, "symbol missing from a dotted module")):
                expect(what, v[name], want)
            expect("side-effect refusal actually held (no file written)",
                   os.path.exists(os.path.join(base, "unitA", "bin", "SIDE_EFFECT")), False)
            expect("UNMEASURABLE is not counted as ok", v["http"] == OK, False)
        finally:
            env.cleanup()

        good = _forged_toml({"good json": FORGED_ROWS["good json"]})
        for name, text in (
                ("REFUSE: no units.toml at all", None),
                ("REFUSE: units.toml does not parse", "[[surface]\n"),
                ("REFUSE: zero surfaces", good.split("[[surface]]")[0]),
                ("REFUSE: probe with two kinds", good.replace(
                    '{artifact = "data/good.json"}',
                    '{artifact = "data/good.json", cli = "x"}')),
                ("REFUSE: surface in an unknown section", good.replace(
                    'section = "unitA"', 'section = "unitZ"'))):
            try:
                p = os.path.join(base, "forged2.toml")
                if text is None:
                    p = os.path.join(base, "does_not_exist.toml")
                else:
                    open(p, "w").write(text)
                load_toml(p, base)
                expect(name, "no refusal", "Refusal")
            except Refusal as exc:
                expect(name, "Refusal", "Refusal")
                print("        %s" % str(exc)[:150])

        p = os.path.join(base, "forged3.toml")
        open(p, "w").write(_forged_toml({"http": FORGED_ROWS["http"]}))
        sections, _ = load_toml(p, base)
        env2 = Env(base, timeout, p)
        try:
            surfaces = run_all(env2, sections, jobs=4)
            ok_rows = [s for s in surfaces if s.verdict() == OK]
            expect("vacuity guard: zero ok surfaces -> refuse", len(ok_rows), 0)
        finally:
            env2.cleanup()

        try:
            run_all(env2, sections, only="no-such-filter-zzz")
            expect("REFUSE: filter selects zero surfaces", "no refusal", "Refusal")
        except Refusal:
            expect("REFUSE: filter selects zero surfaces", "Refusal", "Refusal")

        expected = 34
        print("\nSELFTEST controls driven: %d (expected %d), mismatches: %d"
              % (len(checks), expected, len(bad)))
        if len(checks) != expected:
            print("SELFTEST REFUSED: %d controls ran, expected %d — a selftest that "
                  "silently drives fewer controls is the defect it exists to catch"
                  % (len(checks), expected))
            return 2
        if bad:
            print("SELFTEST FAILED: %s" % ", ".join(bad))
            return 1
        print("SELFTEST PASSED: the checker demonstrably reports ok, uninstalled, "
              "FAIL and UNMEASURABLE, refuses an untrustworthy declaration, and does "
              "not run a tool that has no --help affordance.")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)




def checkout_pythonpath(root):
    """Every unit's pythonpath (units.toml) and make test's import roots (tests/unit.py IMPORTS): this repository's
    packages are not installed, so a child finds them by path, as a tier leg does."""
    sys.path.insert(0, os.path.join(root, "testing"))
    try:
        import tier
        import units as units_toml
        entries = [e for u in units_toml.load() for e in u.pythonpath] + list(tier.shared_imports())
    except Exception:          # a forged tree (the selftest) has neither
        return os.environ.get("PYTHONPATH", "")
    finally:
        sys.path.pop(0)
    paths = list(dict.fromkeys(os.path.join(root, e) for e in entries))
    return os.pathsep.join(paths + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])


def main(argv=None):
    if os.path.isfile(os.path.join(ROOT, "units.toml")):
        os.environ["PYTHONPATH"] = checkout_pythonpath(ROOT)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--toml", default=None, help="path to units.toml")
    ap.add_argument("--root", default=ROOT, help="monorepo root")
    ap.add_argument("--only", default=None, help="substring filter (PARTIAL run)")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=90, help="seconds per probe")
    ap.add_argument("--format", choices=("text", "json"), default="text")
    ap.add_argument("--list", action="store_true", help="enumerate surfaces and stop")
    ap.add_argument("--verbose", action="store_true", help="print ok rows too")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--allow-skip", action="store_true",
                    help="exit 0, not 97 (NOT MEASURED), when a surface is uninstalled here")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(timeout=min(args.timeout, 60))

    root = os.path.abspath(args.root)
    doc = os.path.abspath(args.toml) if args.toml else os.path.join(root, TOML_REL)
    try:
        sections, notes = load_toml(doc, root)
    except Refusal as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return 2

    if args.list:
        list_surfaces(sections)
        return 0

    env = Env(root, args.timeout, doc)
    env.verbose = args.verbose
    t0 = time.time()
    try:
        index_declared_executables(env, sections)
        env.roots = [s.dir_abs for s in sections if s.dir_abs]
        surfaces = run_all(env, sections, only=args.only, jobs=args.jobs)
        elapsed = time.time() - t0
        emit = report_json if args.format == "json" else report_text
        rows = emit(sections, surfaces, notes, env, elapsed, args.only)
    except Refusal as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return 2
    finally:
        env.cleanup()

    probes = [p for s in surfaces for p in s.probes]
    if not probes:
        print("REFUSED: ZERO probes were derived from %d surfaces — nothing was measured, "
              "which is not a pass" % len(surfaces), file=sys.stderr)
        return 2
    if not rows[OK]:
        print("REFUSED: ZERO of %d surfaces verified ok — a report with no green surface "
              "measured nothing, and zero-of-zero passing is a vacuous green"
              % len(surfaces), file=sys.stderr)
        return 2
    if rows[FAIL]:
        return 1
    if rows[UNINSTALLED] and not args.allow_skip:
        print("NOT MEASURED: %d declared surface(s) uninstalled here (exit %d; --allow-skip exits 0)"
              % (len(rows[UNINSTALLED]), NOT_MEASURED), file=sys.stderr)
        return NOT_MEASURED
    return 0


if __name__ == "__main__":
    sys.exit(main())
