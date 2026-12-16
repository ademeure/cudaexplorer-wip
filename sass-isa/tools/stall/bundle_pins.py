"""Check the installed scheduler tables against their recorded digests."""

import contextlib

import hashlib

import json

import os

import pickle

import threading

def _fresh_lock():
    """Return a reentrant, fork-safe process lock when rsi_core is importable. Reentrant so that a signal
    handler which verifies while its thread is inside verify() finishes, as it did before the lock."""
    lock = threading.RLock()
    try:
        from rsi_core import forksafe
    except ImportError:
        return lock
    return forksafe.fresh(lock)

_VERIFY_LOCK = _fresh_lock()

HERE = os.path.dirname(os.path.abspath(__file__))

PINS = os.path.join(HERE, "bundle_pins.json")

def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def load():
    with open(PINS) as f:
        return json.load(f)

def data_dir(arg):
    return os.path.expanduser(arg or os.environ.get("SASS_SCHED_DATA") or os.path.normpath(os.path.join(HERE, "..", "..", "..", "scheduler")))

def resolve(pins, name):
    """The pin that carries the bytes for NAME (follows same_as)."""
    a = pins["artifacts"][name]
    return pins["artifacts"][a["same_as"]] if "same_as" in a else a

def aliases_of(pins, name):
    """The pinned names whose pin is `same_as` NAME."""
    return sorted(n for n, a in pins["artifacts"].items() if a.get("same_as") == name)

def status(pins, ddir, name):
    """-> (ok, why) for one pinned file in the bundle dir."""
    want = resolve(pins, name)
    p = os.path.join(ddir, name)
    if not os.path.exists(p):
        return False, "missing"
    if os.path.getsize(p) != want["bytes"]:
        return False, "size %d, pinned %d" % (os.path.getsize(p), want["bytes"])
    got = md5_of(p)
    if got != want["md5"]:
        return False, "md5 %s, pinned %s" % (got, want["md5"])
    return True, "ok"

def install_line(pins, name, ddir, source=None):
    return "Use scheduler/ and bundle_pins.json from the same commit. See docs/assembler.md."

SLIM_FILE = "SLIM.json"

SLICES_LAYOUT = "slices"

def big_names(pins):
    """The versioned artifacts that have per-arch slices."""
    return sorted(pins.get("slim", {}))

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def slim_covers(pins, name):
    """The big artifact NAME (or its same_as alias) that a slim install replaces."""
    a = pins["artifacts"][name]
    target = a.get("same_as", name)
    return target if target in pins.get("slim", {}) else None

def slim_stale(pins, big):
    """Why BIG's slice pins no longer match its full pin, or None."""
    want = pins["artifacts"][big]["md5"]
    got = pins["slim"][big].get("of_md5")
    return None if got == want else (
        "%s's slices were cut from md5 %s, the pinned full artifact is %s: "
        "the tables and pins must come from one commit" % (big, got, want))

def slice_path(ddir, big, arch):
    return os.path.join(ddir, "slim", "%s.%s.zst" % (big, arch))

def _join(parts, arches):
    """The union of per-arch slices: one object, deterministic in PARTS' order."""
    import artifact_io
    merged = None
    for part in parts:
        obj = artifact_io.load_pickle(part)
        if merged is None:
            merged = obj
            merged["_meta"] = dict(obj.get("_meta") or {})
            continue
        for k, v in obj.items():
            if isinstance(v, dict) and k != "_meta":
                merged[k].update(v)
    merged["_meta"]["slim_arches"] = sorted(arches)
    return merged

class _Sha256Sink:
    """A write-only file that hashes what is written to it."""
    def __init__(self):
        self.h = hashlib.sha256()
        self.n = 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return len(b)

def _join_sha256(parts, arches):
    """sha256 of the join's pickle stream (before zstd): deterministic, so it
    pins content byte for byte, not just equality (4 == 4.0)."""
    sink = _Sha256Sink()
    pickle.dump(_join(parts, arches), sink, protocol=5)
    return sink.h.hexdigest()

def _logical_sha256(path):
    """sha256 of an artifact's decompressed stream, via the zstd program."""
    import artifact_io
    h = hashlib.sha256()
    with artifact_io.open_artifact(path) as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

logical_sha256_of = _logical_sha256

def joined_key(arches):
    """The "joined" pin key of an arch set: its sorted, comma-joined names."""
    return ",".join(sorted(set(arches)))

def joined_pin_problem(pins, big, arches):
    """Why BIG has no joined pin for ARCHES (several arches), or None."""
    joined = pins["slim"][big].get("joined")
    if joined is None:
        return ("bundle_pins.json pins no %s joins (written before joined pins): "
                "no bundle here covers %s" % (big, joined_key(arches)))
    if joined_key(arches) not in joined:
        return ("no pinned %s join for arch set %s (pinned: %s): no bundle here covers %s" % (big, joined_key(arches), "; ".join(sorted(joined)) or "none",
                                 joined_key(arches)))
    return None

def read_listing(ddir):
    """DDIR's SLIM.json as a dict, None when absent, {} when unreadable."""
    path = os.path.join(ddir, SLIM_FILE)
    # never open an absent listing: the compat gate's audit hook binds every
    # opened bundle path
    if not os.path.lexists(path):
        return None
    try:
        with open(path) as f:
            got = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}

def slices_expected(pins, arches):
    """The file names slim/ holds in a slices-only bundle of ARCHES."""
    return sorted("%s.%s.zst" % (big, a) for big in big_names(pins) for a in arches)

def check_slices_only(pins, ddir, arches):
    """{name: (ok, why)} for a slices-only bundle: slim/ holds exactly each
    big artifact's pinned slice for ARCHES, and no joined or full floors."""
    try:
        present = set(os.listdir(os.path.join(ddir, "slim")))
    except OSError:
        present = set()
    extra = sorted(present - set(slices_expected(pins, arches)))
    redo = "check the scheduler tables for %s" % ",".join(arches)
    verdict = {}
    for big in big_names(pins):
        slices = pins["slim"][big].get("arches", {})
        why = slim_stale(pins, big)
        if why is None and any(a not in slices for a in arches):
            why = "no pinned %s slice for %s" % (big, ",".join(a for a in arches if a not in slices))
        if why is None:
            stray = [f for n in [big] + aliases_of(pins, big) for f in (n, n + ".zst")
                     if os.path.lexists(os.path.join(ddir, f))]
            if stray:
                why = "a slices-only bundle holds no %s, but %s is here (%s)" % (
                    big, " and ".join(stray), redo)
        if why is None and extra:
            why = "slim/ holds files that are not this bundle's slices: %s (%s)" % (
                ", ".join(extra), redo)
        for a in arches if why is None else ():
            sp = slice_path(ddir, big, a)
            if not os.path.isfile(sp):
                why = "slice %s is missing (%s)" % (sp, redo)
            elif sha256_of(sp) != slices[a]["sha256"]:
                why = "slice %s does not match its pin (%s)" % (sp, redo)
            if why:
                break
        verdict[big] = (why is None, why or "ok (slices only: %s)" % ",".join(arches))
    return {n: verdict[slim_covers(pins, n)] for n in pins["artifacts"] if slim_covers(pins, n)}

def check_slim(pins, ddir):
    """{name: (ok, why)} for slim-installed artifacts, from the pins alone: a
    one-arch install is its slice; a joined install equals the re-join of any
    slices present, else its pinned join stream. Slices-only:
    :func:`check_slices_only`."""
    listing = read_listing(ddir)
    if listing is None:
        return {}
    try:
        arches = sorted(set(listing["arches"]))
    except (KeyError, TypeError):
        arches = []
    if not arches or not all(isinstance(a, str) for a in arches):
        return {n: (False, "%s lists no arches: check the contents of scheduler/" % SLIM_FILE)
                for n in pins["artifacts"] if slim_covers(pins, n)}
    layout = listing.get("layout")
    if layout == SLICES_LAYOUT:
        return check_slices_only(pins, ddir, arches)
    if layout is not None:
        return {n: (False, "%s names layout %r, not one this bundle_pins knows (%r or none)"
                    % (SLIM_FILE, layout, SLICES_LAYOUT))
                for n in pins["artifacts"] if slim_covers(pins, n)}
    verdict = {}
    for big in big_names(pins):
        dst = os.path.join(ddir, big + ".zst")
        via = None
        if not os.path.exists(dst):
            # an image may ship only the same_as name, which must pass BIG's checks
            for n in aliases_of(pins, big):
                if os.path.exists(os.path.join(ddir, n + ".zst")):
                    dst, via = os.path.join(ddir, n + ".zst"), n
                    break
        slices = pins["slim"][big].get("arches", {})
        why = slim_stale(pins, big)
        if why is None and any(a not in slices for a in arches):
            why = "no pinned %s slice for %s" % (big, ",".join(a for a in arches if a not in slices))
        if why is None and os.path.exists(os.path.join(ddir, big)):
            why = "the full %s sits beside the slim one (check the contents of scheduler/)" % big
        if why is None and not os.path.exists(dst):
            why = "slim %s missing" % " and ".join(
                n + ".zst" for n in [big] + aliases_of(pins, big))
        # the slices are the evidence when any is here (then all must match)
        kept = any(os.path.lexists(slice_path(ddir, big, a)) for a in arches)
        for a in arches if why is None and kept else ():
            sp = slice_path(ddir, big, a)
            if not os.path.exists(sp) or sha256_of(sp) != slices[a]["sha256"]:
                why = "slice %s does not match its pin (check the contents of scheduler/)" % sp
                break
        # a pinned join is verified by its pin even with slim/ present; an
        # unpinned set needs the slices
        if why is None and len(arches) > 1 and (
                not kept or joined_pin_problem(pins, big, arches) is None):
            why = joined_pin_problem(pins, big, arches)
            if why is None:
                want = pins["slim"][big]["joined"][joined_key(arches)]["sha256"]
                import artifact_io
                try:
                    ok = logical_sha256_of(dst) == want
                except (artifact_io.ArtifactError, OSError, ValueError):
                    ok = False                   # unreadable: not the pinned join
                why = None if ok else ("slim %s.zst does not match its pinned join for %s"
                                       % (big, joined_key(arches)))
                if why is None:
                    verdict[big] = (True, "ok (slim: %s, joined pin%s)" % (
                        ",".join(arches), ", as %s.zst" % via if via else ""), dst)
                    continue
        if why is None:
            if len(arches) == 1:
                ok = sha256_of(dst) == slices[arches[0]]["sha256"]
            else:
                import artifact_io
                try:
                    with artifact_io.gc_disabled():
                        ok = logical_sha256_of(dst) == _join_sha256(
                            [slice_path(ddir, big, a) for a in arches], arches)
                except (artifact_io.ArtifactError, OSError, ValueError):
                    ok = False                   # unreadable: not the join
            why = None if ok else "slim %s.zst is not the join of its pinned slices" % big
        verdict[big] = (why is None, why or "ok (slim: %s%s)" % (
            ",".join(arches), ", as %s.zst" % via if via else ""), dst)
    out = {}
    for name in pins["artifacts"]:
        big = slim_covers(pins, name)
        if big is None:
            continue
        ok, why, target = verdict[big]
        alias = os.path.join(ddir, name + ".zst")
        # by content even when hardlinked: the recorded digests must not depend
        # on how the alias was made
        if ok and name != big and alias != target and not (
                os.path.exists(alias) and sha256_of(alias) == sha256_of(target)):
            ok, why = False, "slim %s.zst is not a copy of %s.zst" % (name, big)
        if ok and name != big and os.path.exists(os.path.join(ddir, name)):
            ok, why = False, "the full %s sits beside the slim one" % name
        out[name] = (ok, why)
    return out

def _listdir(path):
    try:
        return os.listdir(path)
    except OSError:
        return []

def check(pins, ddir, source=None, *, emit=None):
    emit = print if emit is None else emit
    bad = 0
    slim = check_slim(pins, ddir)
    for name in pins["artifacts"]:
        if name in slim:
            ok, why = slim[name]
            emit("%-32s %s" % (name, why))
            bad += 0 if ok else 1
            continue
        ok, why = status(pins, ddir, name)
        if not ok and why == "missing":
            # an image may ship only the same_as name: absent is fine then
            for alias in aliases_of(pins, name):
                if os.path.exists(os.path.join(ddir, alias)):
                    aok, awhy = status(pins, ddir, alias)
                    ok, why = aok, ("ok (absent; its alias %s holds the pinned bytes)" % alias
                                    if aok else "missing, and its alias %s: %s" % (alias, awhy))
                    break
        if (not ok and "slim" in pins and slim_covers(pins, name) and not slim
                and os.path.exists(os.path.join(ddir, name + ".zst"))):
            why += (": a slim %s.zst is here but %s is not (check the contents of scheduler/)"
                    % (name, SLIM_FILE))
        elif (not ok and "slim" in pins and slim_covers(pins, name) and not slim
              and any(n.startswith(slim_covers(pins, name) + ".")
                      for n in _listdir(os.path.join(ddir, "slim")))):
            why += (": slim/ holds %s slices but %s is not here (check the contents of scheduler/)" % (slim_covers(pins, name), SLIM_FILE))
        if ok and slim_covers(pins, name) and os.path.exists(os.path.join(ddir, name + ".zst")):
            # artifact_io refuses divergent NAME / NAME.zst twins at load
            ok, why = False, "a slim %s.zst sits beside the full file (check the contents of scheduler/)" % name
        emit("%-32s %s" % (name, why))
        if not ok:
            bad += 1
            emit("    " + install_line(pins, name, ddir, source))
    emit("bundle_pins: %d pinned, %d bad (%s)" % (len(pins["artifacts"]), bad, ddir))
    return bad == 0

STAMP_FILE = "BUNDLE.VERIFIED.json"

STAMP_FORMAT = "sass-sched-bundle-verified@1"

def pins_digest(pins):
    """sha256 of the pins as loaded (key order free)."""
    return hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()

def checked_paths(pins, ddir):
    """Every DDIR-relative path --check reads or tests for, present or not."""
    out = [SLIM_FILE, "slim"]
    for name in pins["artifacts"]:
        out += [name, name + ".zst"]
    slim = os.path.join(ddir, "slim")
    if os.path.isdir(slim):
        out += [os.path.join("slim", n) for n in sorted(os.listdir(slim))]
    return out

def bundle_state(pins, ddir):
    """{rel: [size, mtime_ns] or None} of :func:`checked_paths`, the stamp's
    binding. Size and mtime survive a Modal container copy; this guards a
    re-install or edit, not a same-size rewrite with the old mtime."""
    out = {}
    for rel in checked_paths(pins, ddir):
        try:
            st = os.stat(os.path.join(ddir, rel))
            out[rel] = [st.st_size, st.st_mtime_ns]
        except FileNotFoundError:
            out[rel] = None
    return out

def verify(pins, ddir, source=None, *, emit=None):
    """-> (ok, {rel: {algo: hex}}): :func:`check` with every compared digest
    recorded by bundle-relative path. With no emit, check's lines print as the check goes, as before the lock,
    and so under the lock: a redirected sys.stdout whose write hands a verify to another thread and waits for
    it would deadlock. A caller's emit gets them once the lock is released (unless this verify runs nested
    inside another's check, from a signal handler or digest hook), so it may verify again, on this thread or
    another, or fork. Two things stay off limits while a check runs, in a signal handler or digest hook:
    handing a verify to another thread and waiting for it, and forking a child that returns instead of ending
    with os._exit, which rsi_core.forksafe requires of every fork site."""
    global md5_of, sha256_of, logical_sha256_of
    seen = {}
    real = os.path.realpath(ddir)

    def rec(algo, fn):
        def hook(p):
            d = fn(p)
            rel = os.path.relpath(os.path.join(os.path.realpath(os.path.dirname(p)),
                                               os.path.basename(p)), real)
            if rel.split(os.sep, 1)[0] != os.pardir:   # "..x" is a name; ".." leaves
                seen.setdefault(rel, {})[algo] = d
            return d
        return hook
    lines = []
    sink = print if emit is None else lines.append
    try:
        with _VERIFY_LOCK:
            saved = md5_of, sha256_of, logical_sha256_of
            md5_of, sha256_of, logical_sha256_of = (rec("md5", saved[0]), rec("sha256", saved[1]),
                                                    rec("logical-sha256", saved[2]))
            try:
                ok = check(pins, ddir, source, emit=sink)
            finally:
                md5_of, sha256_of, logical_sha256_of = saved
    finally:
        for line in lines:   # also when check() raised, so the lines before the failure still show
            emit(line)
    return ok, seen

def write_stamp(pins, ddir):
    """--check --stamp: write the compared digests when the check passes and
    nothing it reads moved."""
    before = bundle_state(pins, ddir)
    ok, seen = verify(pins, ddir)
    if not ok or bundle_state(pins, ddir) != before:
        return False
    tmp = os.path.join(ddir, ".%s.%d.%d.tmp" % (STAMP_FILE, os.getpid(), threading.get_ident()))
    try:
        with open(tmp, "w") as f:
            json.dump({"format": STAMP_FORMAT, "pins": pins_digest(pins), "files": before,
                       "digests": seen}, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, os.path.join(ddir, STAMP_FILE))
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    print("bundle_pins: stamped %s (%d digests)" % (os.path.join(ddir, STAMP_FILE), len(seen)))
    return True

def read_stamp(pins, ddir):
    """The stamp's digests when written under these pins and every checked
    path still has its size and mtime; else None. Reads no artifact bytes."""
    try:
        with open(os.path.join(ddir, STAMP_FILE)) as f:
            got = json.load(f)
        if not isinstance(got, dict) or got.get("format") != STAMP_FORMAT \
                or got.get("pins") != pins_digest(pins) \
                or got.get("files") != bundle_state(pins, ddir):
            return None
        digests = got.get("digests")
        if not isinstance(digests, dict) or not all(
                isinstance(k, str) and isinstance(v, dict) and all(
                    isinstance(a, str) and isinstance(h, str) for a, h in v.items())
                for k, v in digests.items()):
            return None
        return digests
    except (OSError, ValueError, TypeError, AttributeError):
        return None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", required=True,
                    help="verify the scheduler tables against bundle_pins.json")
    ap.add_argument("--data-dir", help="override SASS_SCHED_DATA and the checkout's scheduler directory")
    ap.add_argument("--stamp", action="store_true",
                    help="write the digests of a successful check during an image build")
    args = ap.parse_args()
    verify_files = write_stamp if args.stamp else check
    raise SystemExit(0 if verify_files(load(), data_dir(args.data_dir)) else 1)
