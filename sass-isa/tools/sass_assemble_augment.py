"""The augmented schema: a schema with its reserved-value overrides and its assemble-only fills
applied, and the build that the shared cache in `sass_assemble_reserved` runs for it.

`apply_reserved_overrides` and `apply_schema_fills` are the two transforms, and `build_augmented`
turns the two sources' bytes into the augmented schema's bytes. `build_child_main` is that build as
the cache runs it: in a fresh `python -I -S` that has loaded only this module and what it imports.
That interpreter's code map (`rsi_core.identity.code`) therefore covers every line the build ran,
and it is the same map for every caller on the box, so one cache entry serves them all.

Only the standard library and rsi_core are imported, because the build runs with no site packages.
"""
import hashlib
import json
import os
import stat
import sys

from rsi_core import identity
from rsi_core.io import atomic_write_bytes

# the shape of a built entry's file name: the first 24 hex digits of its bytes' sha256
ENTRY_PREFIX, ENTRY_SUFFIX = "aug_", ".json"


def apply_reserved_overrides(schema, overrides, schema_name, ovr_name):
    """Apply {variant_key: [{start,len,value[,replaces][,add][,was]},...]} onto a
    loaded schema dict in place.

    `replaces` swaps the listed spans for one span of the new geometry (several
    entries may split one span); `add` appends a span over a hole, refusing any
    overlap; `was` attests the exact prior spans and then allows a
    non-monotone change. Unknown variants, missing spans and stale values raise."""
    variants = schema.get("variants") or {}
    stale = f"stale {ovr_name} vs {schema_name} — regenerate with tools/reserved_value_transplant.py"

    def refuse(msg):
        raise RuntimeError(f"{msg}; {stale}")
    for vk, spans in overrides.items():
        v = variants.get(vk)
        if v is None:
            refuse(f"override variant {vk!r} not in schema")
        rb_list = v.get("reserved_bits") or []
        rbs = {(r.get("start"), r.get("len")): r for r in rb_list}

        def reserved(st, ln, vk=vk, rbs=rbs):
            if (st, ln) not in rbs:
                refuse(f"override span ({st},{ln}) not a reserved span of {vk!r}")
            return rbs[(st, ln)]
        drops, appends, sets = set(), [], []
        for s in spans:
            new, start, length = s["value"], s["start"], s["len"]
            replaces = [tuple(x) for x in s.get("replaces") or []]
            if s.get("add"):
                for st, ln in rbs:
                    if st < start + length and start < st + ln:
                        refuse(f"added span ({start},{length}) for {vk!r} overlaps "
                               f"the schema's reserved span ({st},{ln})")
            elif s.get("was") is not None:
                for st, ln, wval in (tuple(x) for x in s["was"]):
                    have = reserved(st, ln).get("value", 0)
                    if have != wval:
                        refuse(f"override for {vk!r} attests span ({st},{ln}) = "
                               f"{wval} but the schema has {have}")
                attested = {(x[0], x[1]) for x in s["was"]}
                for st, ln in replaces:
                    if (st, ln) not in attested:
                        refuse(f"override for {vk!r} replaces ({st},{ln}) without attesting it in `was`")
                if not replaces:
                    reserved(start, length)
            else:
                # without `was` an override may only add constant bits
                for st, ln in replaces or [(start, length)]:
                    r = reserved(st, ln)
                    if not (start <= st and st + ln <= start + length):
                        refuse(f"override span ({st},{ln}) of {vk!r} outside the new "
                               f"({start},{length}) geometry")
                    cur = r.get("value", 0) << (st - start)
                    if (cur & new) != cur:
                        refuse(f"override value {new} for {vk!r} span ({start},{length}) drops learned bits "
                               f"(schema has {r.get('value', 0)} at ({st},{ln}))")
            if s.get("add") or replaces:
                drops.update(replaces if not s.get("add") else ())
                appends.append({"start": start, "len": length, "value": new})
            else:
                sets.append(((start, length), new))
        if drops or appends:
            rb_list = [r for r in rb_list
                       if (r.get("start"), r.get("len")) not in drops]
            rb_list.extend(appends)
            v["reserved_bits"] = rb_list
            rbs = {(r.get("start"), r.get("len")): r for r in rb_list}
        for key, new in sets:
            rbs[key]["value"] = new
    return schema


# Keys only the assembler reads (regen-rs assembler/fill.rs), so a fill changes
# no decode, routing or bound artifact.
_FILL_KEYS = ("absent_fill", "asm_code")


def apply_schema_fills(schema, fills, schema_name, ovr_name):
    """Apply a sidecar's `fills` (vrw3fx-edit@1 `set` ops) in place. Only an
    assemble-only key under /variants/<vk>/ is allowed, and each op's `old`
    must match ({"$absent": true} for a missing key); all are checked first."""
    stale = f"stale {ovr_name} vs {schema_name}: re-derive its fills"
    todo = []
    for op in fills:
        path = op.get("path", "")
        toks = [t.replace("~1", "/").replace("~0", "~") for t in path.split("/")[1:]]
        if (op.get("op") != "set" or len(toks) < 3 or toks[0] != "variants"
                or toks[-1] not in _FILL_KEYS):
            raise RuntimeError(f"fill {path!r}: only `set` of {_FILL_KEYS} under "
                               f"/variants/ is allowed in {ovr_name}")
        node = schema
        for t in toks[:-1]:
            try:
                node = node[int(t)] if isinstance(node, list) else node[t]
            except (KeyError, IndexError, ValueError, TypeError):
                raise RuntimeError(f"fill {path!r} not in the schema; {stale}") from None
        if not isinstance(node, dict):
            raise RuntimeError(f"fill {path!r} does not name a key; {stale}")
        old, key = op.get("old"), toks[-1]
        have = node[key] if key in node else {"$absent": True}
        if have != old:
            raise RuntimeError(f"fill {path!r}: the schema holds {have!r}, the "
                               f"sidecar expects {old!r}; {stale}")
        todo.append((node, key, op["new"]))
    for node, key, new in todo:
        node[key] = new
    return schema




class SourceChanged(Exception):
    """A source's bytes are not the bytes its caller keyed the build on."""


def build_augmented(schema_bytes, ovr_bytes, schema_name, ovr_name):
    """The augmented schema's bytes from the two sources' bytes. Raises RuntimeError when the
    sidecar does not fit the schema (a stale override, or fills made for another schema)."""
    schema = json.loads(schema_bytes)
    ovr = json.loads(ovr_bytes)
    apply_reserved_overrides(schema, ovr.get("overrides") or {}, schema_name, ovr_name)
    if ovr.get("fills"):
        # fills bind their schema's sha: `old` alone would let a sidecar for another schema
        # apply where its keys match
        have = hashlib.sha256(schema_bytes).hexdigest()
        want = ((ovr.get("_meta") or {}).get("target_schema") or {}).get("sha256")
        if want != have:
            raise RuntimeError(
                f"{ovr_name} carries fills for schema sha256 {str(want)[:12]}, "
                f"but {schema_name} is {have[:12]}: re-derive its fills")
    apply_schema_fills(schema, ovr.get("fills") or [], schema_name, ovr_name)
    # dumps uses the native encoder; dump is far slower here
    return json.dumps(schema).encode()


def read_keyed_sources(schema_path, ovr_path, want):
    """Both sources' bytes, refusing (SourceChanged) when their sha256 is not `want`, the pair of
    digests the caller keyed the build on. Hashing the very bytes that are parsed is what lets the
    key name content: no later change to a file can put other bytes under it."""
    got = []
    for path, sha in zip((schema_path, ovr_path), want):
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SourceChanged(path)
        got.append(data)
    return got


def entry_name(data):
    """The cache file name of an augmented schema's bytes."""
    return f"{ENTRY_PREFIX}{hashlib.sha256(data).hexdigest()[:24]}{ENTRY_SUFFIX}"


def _holds(path, data):
    """Whether the file at path holds exactly these bytes. It opens without blocking and only a
    regular file, as sass_assemble_reserved._open_entry does, so a FIFO or a lease at the path never
    hangs a build its caller waits on under the cache's lock; a refused open holds nothing."""
    try:
        if os.path.getsize(path) != len(data):
            return False
        h = hashlib.sha256()
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return False
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest() == hashlib.sha256(data).hexdigest()
    except OSError:
        return False


def write_entry(d, data):
    """Write the augmented bytes into the cache dir under their content name, durably and by
    rename, and return the name. A file already there with the same bytes is kept, so a live
    server keyed on its inode keeps serving it. Raises OSError."""
    name = entry_name(data)
    path = os.path.join(d, name)
    if _holds(path, data):
        return name
    # durable before it is trusted, and 0600 as before; rsi_core.io adds nothing to the build's
    # code map, since rsi_core.identity already imports it (tempfile would bring shutil and the
    # compression modules)
    atomic_write_bytes(path, data, create_mode=0o600)
    return name


def _error(kind, e):
    out = {"ok": False, "kind": kind, "message": str(e)}
    if isinstance(e, OSError):
        out.update(errno=e.errno, strerror=e.strerror, filename=e.filename)
    return out


def build_child_main(search):
    """The build as the shared cache runs it, in a fresh interpreter (see the module docstring).
    It reads one request from stdin, {"schema", "overrides", "want", "dir"}, writes the entry into
    "dir" and prints one reply: {"ok": true, "name", "code", "search"}, where "code" is the
    interpreter's code map (rsi_core.identity.Code.to_json), or null when it cannot be known (then the caller keeps no index entry),
    and "search" is the module search path the build imported through; or {"ok": false, "kind",
    "message"}. `search` is sys.path as it stood before this module was imported."""
    req = json.loads(sys.stdin.read())
    try:
        data = read_keyed_sources(req["schema"], req["overrides"], req["want"])
    except SourceChanged as e:
        return _reply({"ok": False, "kind": "changed", "message": str(e)})
    except OSError as e:
        return _reply(_error("OSError", e))
    try:
        out = build_augmented(data[0], data[1], req["schema"], req["overrides"])
    except RuntimeError as e:
        return _reply(_error("RuntimeError", e))
    except ValueError as e:     # a source that is not JSON
        return _reply(_error("ValueError", e))
    try:
        name = write_entry(req["dir"], out)
    except OSError as e:
        return _reply(_error("unwritable", e))
    code = identity.code()      # None too when a module ran from bytecode older than its source
    # a module that moved the search path imported through another one than the caller resolves
    known = code is not None and list(sys.path) == search
    return _reply({"ok": True, "name": name, "code": code.to_json() if known else None,
                   "search": search})


def _reply(obj):
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()
