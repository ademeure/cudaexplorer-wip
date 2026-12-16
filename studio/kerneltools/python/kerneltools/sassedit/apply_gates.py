"""Checks of the cubins produced by cuda-edit apply.

Each check judges the proposed bytes. A refusal discards only that proposal.
The writer in apply.py owns staging, replacing a prior output and the final redump.
"""
from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import shutil
import tempfile

from kerneltools.sassedit import changes as _changes
from kerneltools.sassedit import common as _common
from kerneltools.sassedit import project as _project
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import tools as _tools
from kerneltools.sassedit import verdict as _verdict
from rsi_core.io import atomic_write_bytes


def discard_applied_output(out: str | Path, redump_dir: str | Path | None) -> None:
    """Discard only the proposed file. A paired redump must go too."""
    if redump_dir is None:
        Path(out).unlink(missing_ok=True)
        return
    with suppress(OSError):
        os.unlink(out)
    shutil.rmtree(redump_dir, ignore_errors=True)


def embedded_cubins(out, expected: bytes) -> dict[int, bytes]:
    """Read the embedded CUDA images using the dump's indices. Bind the dump to the caller's bytes."""
    try:
        with tempfile.TemporaryDirectory(prefix="kbox_applied_") as tmp:
            root = Path(tmp)
            _project._cuda_edit_dump(Path(out), root, f"cuda-edit dump of {out} failed", expected=expected)
            return {c["idx"]: (root / c["dir"] / "cubin.cubin").read_bytes()
                    for c in _project._load_dump_manifest(root)["cubins"]}
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f"an extracted cubin cannot be read: {exc}") from None


def _ident(data):
    """A cubin's identity across a container rewrite: its SM and kernel names."""
    from kerneltools.sassedit import suspension as _suspension
    try:
        names = tuple(sorted(_verdict.text_sections(data) or {}))
    except Exception:          # noqa: BLE001 - an unreadable cubin matches nothing
        names = ("<unreadable>",)
    return (_suspension.cubin_sm(data), names)


def suspended_edit_gate(out, dump_dir, *, redump_dir=None, force=False, read_images=embedded_cubins) -> None:
    """The suspended-arch gate (suspension.py): the applied ``out`` changes no control field of a suspended arch's cubin,
    judged against the dump's input (install-cubin replaces cubin.cubin). A container's cubins are
    matched to their originals. A refusal removes ``out`` and the redump directory."""
    from kerneltools.sassedit import suspension as _suspension
    dump_dir = Path(dump_dir)
    data = Path(out).read_bytes()

    def judge():
        manifest = _project._load_dump_manifest(dump_dir)
        cubins = list(manifest.get("cubins") or ())
        single = _suspension.cubin_sm(data) is not None
        if single and not any(_suspension.edit_suspended(c.get("sm")) for c in cubins) \
                and not _suspension.edit_suspended(_suspension.cubin_sm(data)):
            return  # a cubin out, no suspended arch in or out
        originals = _project._dump_manifest_input_cubins(dump_dir, manifest, force=force)
        if single:
            base = originals[cubins[0]["dir"]]["payload"] if len(cubins) == 1 else None
            _suspension.check_cubin(base, data, "cuda-edit apply")
            return
        # a container: match each output cubin to its original by identity (SM and kernel names), never
        # by slot
        orig = [(_ident(originals[c["dir"]]["payload"]), originals[c["dir"]]["payload"]) for c in cubins]
        outs = [(_ident(emb), emb) for emb in read_images(out, data).values()]
        if not any(_suspension.edit_suspended(i[0]) for i, _b in orig + outs):
            return
        if sorted(i for i, _b in orig) != sorted(i for i, _b in outs):
            raise _common.refusal("sched", "refused: %s (cuda-edit apply changed the "
                                  "membership of a container holding a suspended "
                                  "arch's cubin); nothing written"
                                  % _suspension.suspension_message(next(
                                      i[0] for i, _b in orig + outs
                                      if _suspension.edit_suspended(i[0]))))
        used = set()  # one-to-one: each original matched once
        for i, emb in outs:
            if not _suspension.edit_suspended(i[0]):
                continue
            free = [k for k, (j, _b) in enumerate(orig) if j == i and k not in used]
            same = [k for k in free if orig[k][1] == emb]
            if same:  # byte-identical to an unused original
                used.add(same[0])
                continue
            if len({orig[k][1] for k in free}) != 1:
                raise _common.refusal(
                    "sched", "refused: %s (a container cubin %s; nothing written"
                    % (_suspension.suspension_message(i[0]),
                       "matches no unused original)" if not free else
                       "could be any of %d different originals, so its edit cannot be "
                       "judged)" % len({orig[k][1] for k in free})))
            used.add(free[0])
            _suspension.check_cubin(orig[free[0]][1], emb, "cuda-edit apply of a "
                                    "container cubin (sm_%s)" % i[0])

    try:
        judge()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        with suppress(OSError):
            discard_applied_output(out, redump_dir)
        if isinstance(exc, ValueError):
            raise
        raise _common.refusal("sched", "refused: cannot judge %s for KI-327 (%s: %s); "
                              "nothing written" % (out, type(exc).__name__, exc)) from None


def encoding_gate(out, *, redump_dir=None, read_images=embedded_cubins) -> None:
    """No word of the applied ``out`` has a stall of 12 or more with yield 1, a control word with
    no encoding. The plan's encode step and patch-words refuse such a word, but ``install-bin`` takes
    words no plan judged, so this judges the bytes that ship. A container's cubins are each judged. A
    refusal removes ``out`` and the redump directory."""
    from kerneltools.sassedit import cubin as _cubin
    from kerneltools.sassedit import suspension as _suspension
    data = Path(out).read_bytes()
    size = _cubin.INSTR_BYTES

    def judge():
        if _suspension.cubin_sm(data) is not None:
            cubins = [("", data)]
        else:
            cubins = [(f"cubin{i}:", emb) for i, emb in read_images(out, data).items()]
        for where, emb in cubins:
            sections = _verdict.text_sections(emb)
            if sections is None:
                raise ValueError("unencodable_yield: cannot read the .text sections of %s%s to judge "
                                 "their control words; nothing written" % (where, out))
            for name, text in sorted(sections.items()):
                _cubin.refuse_unencodable_yield(
                    ((i // size, int.from_bytes(text[i:i + size], "little"))
                     for i in range(0, len(text) - size + 1, size)),
                    label="cuda-edit apply of %s%s" % (where, name[len(".text."):]))

    try:
        judge()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        discard_applied_output(out, redump_dir)
        if isinstance(exc, ValueError):
            raise
        raise _common.refusal("sched", "refused: cannot judge %s for unencodable stall and yield (%s: %s); nothing written"
                              % (out, type(exc).__name__, exc)) from None


def jtcopy_reports(proc, out, redump_dir=None) -> list[dict]:
    """cuda-edit apply's parsed ``jtcopy@1`` records, which ``jump_table_gate`` notes as the fact
    ``jtcopy`` once the output passes. A line that does not parse refuses and removes the output."""
    from kerneltools.sassedit import jtcopy as _jtcopy
    try:
        got = _jtcopy.parse_reports(getattr(proc, "stdout", "") or "")
    except ValueError as exc:
        discard_applied_output(out, redump_dir)
        raise _common.refusal("jump-table", "%s (removed %s)" % (exc, out)) from None
    return got


def _jump_table_declarations(dump_dir: Path, cubins: list) -> tuple[dict, list]:
    """``({cubin dir: {kernel: declarations}}, problems)``: the map provenance and the copies and runs
    each kernel with jump-table records asked cuda-edit for (``jumptables.map_declarations``); no
    other kernel's map is read. An unreadable map is a problem: the gate refuses."""
    from kerneltools.sassedit import jumptables as _jt
    out: dict = {}
    probs: list = []
    for cubin in cubins:
        cdir = str(cubin.get("dir"))
        try:
            with_records = set(_jt.kernel_jump_tables(
                (dump_dir / cdir / "cubin.cubin").read_bytes()))
        except (OSError, ValueError):
            with_records = None             # unreadable: every map is read
        for kernel in cubin.get("kernels") or ():
            map_path = dump_dir / cdir / (str(kernel.get("bin", "")).removesuffix(".bin") + ".map")
            if not map_path.is_file():
                continue
            try:
                text = map_path.read_text()
                if with_records is not None and str(kernel.get("name")) not in with_records \
                        and not any(h in text for h in _jt.MAP_HEADS):
                    continue
                decl = _jt.map_declarations(text, str(map_path), always=True)
            except (OSError, ValueError) as exc:
                probs.append(("declared", "the map %s cannot be read for its jump-table "
                                          "declarations (%s)" % (map_path, exc)))
                continue
            out.setdefault(cdir, {})[str(kernel["name"])] = decl
    return out, probs


def jump_table_gate(out, dump_dir, *, redump_dir=None, reports=None, read_images=embedded_cubins) -> None:
    """Every EIATTR_INDIRECT_BRANCH_TARGETS record of ``out`` lands on its targets through its jump table
    (jumptables.py), against the dump's cubin: an older cuda-edit moves a BRX and leaves the table. A
    container is checked cubin by cubin. A refusal removes ``out`` and the redump directory. A kernel
    whose ``.map`` declares jump-table copies or runs (``jtcopy``/``jtrun``) is judged by the map's
    provenance, and ``reports`` (cuda-edit's parsed ``jtcopy@1`` lines; None: not read) must say what
    the maps asked (``jumptables.report_problems``)."""
    from kerneltools.sassedit import jumptables as _jt
    dump_dir = Path(dump_dir)
    base = None
    cubins: list = []
    try:
        cubins = list(_project._load_dump_manifest(dump_dir).get("cubins") or ())
        if len(cubins) == 1:
            # the bundle's cubin: the input, or a whole-cubin replacement, which ships byte for byte
            base = (dump_dir / str(cubins[0]["dir"]) / "cubin.cubin").read_bytes()
    except (OSError, ValueError, KeyError, TypeError):
        base = None
    decls, extra = _jump_table_declarations(dump_dir, cubins)
    if reports is not None:
        bases_by_dir: dict = {}
        for cubin in cubins:
            try:
                bases_by_dir[str(cubin["dir"])] = (dump_dir / str(cubin["dir"]) /
                                                   "cubin.cubin").read_bytes()
            except (OSError, KeyError, TypeError):
                pass
        extra += _jt.report_problems(
            list(reports), {(c, k): d for c, ks in decls.items() for k, d in ks.items()},
            bases_by_dir)

    def discard():
        discard_applied_output(out, redump_dir)

    def container():
        bases: dict = {}
        for cubin in cubins:
            try:
                idx = int(cubin["idx"])
            except (KeyError, TypeError, ValueError):
                return [("wrong", "the dump manifest names a cubin with no index")]
            try:
                bases[idx] = (dump_dir / str(cubin["dir"]) / "cubin.cubin").read_bytes()
            except (OSError, KeyError, TypeError):
                bases[idx] = None
        if not cubins:
            return [("wrong", "the dump manifest lists no cubin to check the container by")]

        by_idx = {}
        for cubin in cubins:
            try:
                by_idx[int(cubin["idx"])] = decls.get(str(cubin["dir"])) or {}
            except (KeyError, TypeError, ValueError):
                pass
        return _jt.check_container(lambda: read_images(out, Path(out).read_bytes()), bases, by_idx)

    one = decls.get(str(cubins[0].get("dir"))) if len(cubins) == 1 else None
    if any(_jt.declares(d) for ks in decls.values() for d in ks.values()) \
            and len(cubins) != 1 and _jt.is_cubin(Path(out).read_bytes()):
        extra.append(("declared", "the maps declare jump-table copies or runs, and a cubin output "
                               "of a %d-cubin dump has no one input to judge them by" % len(cubins)))
    _jt.refuse_stale_tables(out, base, _tools.locate_cuda_edit(), discard=discard,
                            container=container, decls=one, extra=extra)
    # the copies' records reach in-process callers only once the output passed
    for rec in reports or ():
        _session.note_append("jtcopy", rec)


def _input_cubins(dump_dir: Path, manifest: dict, *, force: bool = False):
    """``(base, replaced)`` for a dump's cubins: ``base(cubin)``, the dump input's bytes of that cubin (None
    when they cannot be read), never cubin.cubin, which a whole-cubin replacement is; ``replaced(cubin)``,
    whether cubin.cubin is such a replacement. ``force`` reads an input that changed since the dump,
    as ``cuda-edit apply --force`` does."""
    cubins = list(manifest.get("cubins") or ())
    try:
        if (manifest.get("input") or {}).get("kind") == "cubin" and len(cubins) == 1:
            # a cubin input is its one cubin: no extraction pass (100-270 ms per apply)
            _p, raw = _project._manifest_input_path_and_bytes(dump_dir, manifest, force=force)
            originals = {str(cubins[0]["dir"]): {"payload": raw}}
        else:
            originals = _project._dump_manifest_input_cubins(dump_dir, manifest, force=force)
    except (OSError, ValueError):
        originals = {}

    def base(cubin):
        got = (originals.get(str(cubin["dir"])) or {}).get("payload")
        return got if isinstance(got, bytes) else None

    def replaced(cubin):
        b = base(cubin)
        return b is not None and (dump_dir / str(cubin["dir"]) / "cubin.cubin").read_bytes() != b
    return base, replaced


def _words_of(raw: bytes) -> list[int]:
    """A function's 128-bit instruction words."""
    return [int.from_bytes(raw[i:i + 16], "little") for i in range(0, len(raw) - 15, 16)]


def _row_map(final: bytes, old: bytes, map_path: Path) -> list[int | None] | None:
    """Each row of a kernel's shipped body ``final``: the row of the input body ``old`` it came from, through
    the kernel's .map (None for a row the edit wrote); with no .map, every row stays where it was when the
    length is unchanged, and else None (no map)."""
    if map_path.exists():
        rows: list[int | None] = [None] * (len(final) // 16)
        for o, pc in _changes._parse_map_remap(map_path, len(final), len(old)).items():
            rows[pc // 16] = o // 16
        return rows
    return list(range(len(final) // 16)) if len(final) == len(old) else None


def _judge_shipped(cubin, arch, finals, maps, entries, old_secs, words_of) -> dict[str, str | None]:
    """hidden_desc_gate's judgment of one cubin's changed functions ``finals`` ({name: raw}) against the
    input's ``old_secs``: {name: None when judged, else why not}. Refuses through
    ``hidden_desc.unloaded_reads_gate``."""
    from kerneltools.sassedit import hidden_desc as _hidden_desc
    out: dict[str, str | None] = {}
    for name, final in sorted(finals.items()):
        old = old_secs.get(".text." + name)
        if final == old:
            continue
        after = words_of(final)
        before = words_of(old) if old else None
        rows = _row_map(final, old, maps[name]) if before is not None and name in maps else None
        out[f"{cubin['dir']}:{name}"] = _hidden_desc.unloaded_reads_gate(
            before, after, rows, arch, label=f"{cubin['dir']}:{name}", entry=name in entries)
    return out


def hidden_desc_gate(out, dump_dir, *, redump_dir=None) -> dict[str, str | None]:
    """On sm_80 to sm_89 no kernel the apply changed may ship a global-memory row that reads a descriptor
    pair nothing loaded on some path into it, where the row it came from did not (the reported case,
    ``hidden_desc.unloaded_reads_gate``): nvdisasm never prints that read, and a wrong pair faults. It judges
    every apply's bytes, whichever verb wrote the workspace (a recipe, insert-sass, a text edit,
    install-bin); a row maps back through the kernel's .map. A whole-cubin replacement is judged over its
    own functions. On a refusal ``out`` is removed. Returns {cubin dir:function: None when judged, else why
    not} for each changed function, noted as the fact ``hidden_desc`` ({"judged": [...], "not_judged":
    [{"function", "why"}]}), so a function the gate left alone is never read as one it judged clean."""
    from kerneltools.sassedit import hidden_desc as _hidden_desc
    from kerneltools.sassedit.junction import kernel_entries
    words_of = _words_of
    dump_dir = Path(dump_dir)
    verdicts: dict[str, str | None] = {}
    try:
        manifest = _project._load_dump_manifest(dump_dir)
        base_of, replaced = _input_cubins(dump_dir, manifest)
        for cubin in manifest.get("cubins") or ():
            sm = cubin.get("sm")
            arch = "sm_%d" % sm if isinstance(sm, int) else None
            if not _hidden_desc.is_hidden_desc_arch(arch):
                continue
            cdir = dump_dir / str(cubin["dir"])
            base = base_of(cubin)
            old_secs = (_verdict.text_sections(base) or {}) if base is not None else {}
            current = (cdir / "cubin.cubin").read_bytes()
            # a replacement ships as it is: every function it holds, its own entries
            replacement = ({name[len(".text."):]: raw for name, raw in (_verdict.text_sections(current) or {}).items()},
                           {}, kernel_entries(current))
            # the edited .bin files; without the input's bytes every finding counts (no baseline)
            bins = ({str(k["name"]): (cdir / str(k["bin"])).read_bytes() for k in cubin.get("kernels") or ()},
                    {str(k["name"]): cdir / (str(k["bin"]).removesuffix(".bin") + ".map")
                     for k in cubin.get("kernels") or ()},
                    kernel_entries(base if base is not None else current))
            # without the input's bytes cubin.cubin may be a replacement too (apply --force): judge both
            shipped = [replacement if replaced(cubin) else bins] if base is not None else [bins, replacement]
            for finals, maps, entries in shipped:
                for name, why in _judge_shipped(cubin, arch, finals, maps, entries, old_secs, words_of).items():
                    verdicts[name] = why or verdicts.get(name)      # not judged by either pass: not judged
    except Exception as exc:        # noqa: BLE001 - a gate that cannot run removes the output too
        discard_applied_output(out, redump_dir)
        if getattr(exc, "kind", None) == "hidden_desc_pair":
            raise _common.refusal("hidden_desc_pair", f"{exc} (removed {out})") from None
        raise _common.refusal("hidden_desc_pair", (
            f"hidden_desc_pair: the check that the apply keeps every hidden descriptor read loaded could not "
            f"run ({type(exc).__name__}: {exc}); removed {out}.")) from None
    if verdicts:
        _session.note("hidden_desc", {
            "judged": sorted(n for n, why in verdicts.items() if why is None),
            "not_judged": [{"function": n, "why": why} for n, why in sorted(verdicts.items()) if why is not None]})
        for n, why in sorted(verdicts.items()):
            if why is not None:
                _session.emit(f"hidden_desc_pair: not judged: {n}: {why}")
    return verdicts


#: why the backstop's refusal names no clear of its own: the route that wrote the words ran none
_NO_CLEAR_WHY = ("the route that wrote this kernel's bin cleared none (install-bin, assemble-text, or an apply from "
                 "before the stale .reuse check). A flag's window runs to the next BRA or row whose yield bit (bit 109) is 0, and in "
                 "an edited kernel every flag whose window holds a transfer (a jump, an indirect branch, a call or "
                 "return, EXIT, BSYNC, a waiting barrier and the like) must go, wherever it lies. A .map that marks a "
                 "row new makes the kernel an edited one and also judges every window through that row, while the "
                 "input's own words with a .map that keeps every row in place are not judged. To get past this, ship "
                 "words without these flags, or redo the kernel's edit on the dump's own input and ship what that "
                 "edit writes (apply-project from a fresh dump's workspace source .sass.jsonl, or a text edit of the "
                 "dump's cubin.cubin), whose own clear drops them")


def reuse_gate(out, dump_dir, *, redump_dir=None, planned=frozenset(), read_images=embedded_cubins) -> list[dict]:
    """The stale .reuse backstop for the kernels an apply ships that no .reuse clear saw: every changed kernel of plain apply
    and apply-redump, and each one apply-project ships that its plan did not assemble (``planned``, its "dir:kernel"
    ids, whose plan cleared them and whose shipped walk judged them), such as an installed bin in a dump with no
    workspace. No such kernel may ship a flag the rule must clear (reuse_cache.shipped_stale), and no other .text
    section that a launch may run with one may hold one (cubin.refuse_connected_reuse, as apply-project judges its
    own edits). The words judged are the ones ``out`` ships, read only when some kernel's bin is not the dump's
    own or has a .map, so an apply that writes over its own input is judged as it ships, the input's own words
    with a .map that marks a row new (a deleted and reinserted row loses its relocations) are judged, and a
    whole-cubin replacement, which ships cubin.cubin as it is, passes. Each is judged as the plan judges, against
    the dump's cubin.cubin and the kernel's .map, so words a clear already ran on pass, and so do ptxas's flags
    whose windows the edit left as they were and that reach no transfer (in an edited kernel, a flag whose window
    reaches one is judged wherever it lies). A flag refuses with kind stale_reuse, a reuse bit no port names with
    kind reuse_unnamed_bit, and a check that cannot run (a .map that cannot be read, or an output with no cubin for
    a dump cubin) with kind reuse_check_unavailable. Each removes ``out`` (and the redump directory), which
    cuda-edit has already written, and says so ("removed <out>"). A kernel of an unknown SM, one that cubin.cubin
    or the output does not hold, and one whose body changed length with no .map are not judged: each prints a
    "not judged" line, and the fact ``reuse_backstop`` records them ([{"function", "why"}]), which this returns."""
    from kerneltools.sassedit import cubin as _cubin
    from kerneltools.sassedit import reuse_cache as _reuse
    dump_dir = Path(dump_dir)
    not_judged: list[dict] = []
    try:
        cubins = list(_project._load_dump_manifest(dump_dir).get("cubins") or ())
        outputs = None
        for cubin in cubins:
            cdir = dump_dir / str(cubin["dir"])
            sm, data = cubin.get("sm"), (cdir / "cubin.cubin").read_bytes()
            old_secs = _verdict.text_sections(data) or {}
            bins = {str(k["name"]): (cdir / str(k["bin"])).read_bytes() for k in cubin.get("kernels") or ()}
            maps = {str(k["name"]): (cdir / str(k["bin"])).with_suffix(".map") for k in cubin.get("kernels") or ()}
            # a kernel whose bin is not the input's, or whose .map may mark a row new (a deleted and reinserted
            # row ships the input's word without its relocations)
            todo = [name for name in bins if f"{cubin['dir']}:{name}" not in planned
                    and (bins[name] != old_secs.get(".text." + name) or maps[name].exists())]
            if not todo:
                continue
            if outputs is None:
                outputs = _output_cubins(out, len(cubins), read_images)
            after = outputs[None] if None in outputs else outputs.get(int(cubin["idx"]))
            if after is None:
                raise ValueError("%s: the output holds no cubin for it" % cubin["dir"])
            new_secs = _verdict.text_sections(after) or {}

            def rows_of(name, new_secs=new_secs, old_secs=old_secs, maps=maps):
                final, old = new_secs.get(".text." + name), old_secs.get(".text." + name)
                return None if final is None or old is None or name not in maps else _row_map(final, old, maps[name])

            def shipped(name, new_secs=new_secs, rows_of=rows_of):
                """A section's words as ``out`` ships them and their input rows (cubin.Sections' ``shipped``)."""
                final = new_secs.get(".text." + name)
                return None if final is None else (_words_of(final), rows_of(name))
            changed, origins = {}, {}
            for name in todo:
                label = f"{cubin['dir']}:{name}"
                final, old = new_secs.get(".text." + name), old_secs.get(".text." + name)
                if final == old and final != bins[name]:
                    continue        # a whole-cubin replacement, which ships cubin.cubin and not the bin
                try:
                    rows = rows_of(name)
                except (OSError, ValueError):
                    if isinstance(sm, int):
                        raise
                    rows = None     # with no SM nothing is judged: the kernel is listed below
                if final == old and rows == list(range(len(final) // 16)):
                    continue        # the input's words in place: no edit
                why = ("its SM is unknown" if not isinstance(sm, int) else
                       "the output holds no such function" if final is None else
                       "cubin.cubin holds no such function" if old is None else
                       "its body changed length and it has no .map" if rows is None else None)
                if why:
                    not_judged.append({"function": label, "why": why})
                    continue
                words = _words_of(final)
                note = _reuse.shipped_stale(words, sm, kernel=label, before=_words_of(old), source=rows)
                if note:
                    raise _reuse.shipped_refusal(note, route="this apply", why=_NO_CLEAR_WHY)
                changed[name], origins[name] = words, rows
            if changed:
                _cubin.refuse_connected_reuse(data, changed, sm, shipped, origins)
    except (Exception, SystemExit) as exc:      # noqa: BLE001 - a gate that cannot run removes the output too
        discard_applied_output(out, redump_dir)
        if getattr(exc, "kind", None):
            # cuda-edit wrote out before this gate ran, so the refusal says out is gone, not "nothing written"
            text = str(exc).removesuffix("; nothing written")
            raise _common.refusal(exc.kind, f"{text}; removed {out}") from None
        raise _common.refusal(_reuse.UNAVAILABLE_KIND, (
            f"{_reuse.UNAVAILABLE_KIND}: the check that the apply ships no stale .reuse flag could not run "
            f"({type(exc).__name__}: {exc}); removed {out}.")) from None
    for item in not_judged:
        _session.emit(f"reuse_backstop: not judged: {item['function']}: {item['why']}")
    if not_judged:
        _session.note("reuse_backstop", not_judged)
    return not_judged


def _output_cubins(out, n_inputs: int, read_images) -> dict:
    """``{cubin index: bytes}`` of the cubins ``out`` holds: ``out`` itself when it is a cubin and the
    dump had one, else what ``cuda-edit dump`` extracts from it."""
    data = Path(out).read_bytes()
    if n_inputs == 1 and data[:4] == b"\x7fELF" and _verdict.text_sections(data) is not None:
        from kerneltools.sassedit import suspension as _suspension
        if _suspension.cubin_sm(data) is not None:
            return {None: data}
    return read_images(out, data)


def nvinfo_baseline(dump_dir, *, force: bool = False) -> dict:
    """``{cubin dir: the dump input's bytes of that cubin, or None}``, read before cuda-edit writes,
    which may write over the input itself (``apply dump input.cubin``): the bytes
    :func:`nvinfo_table_gate` judges an apply against."""
    try:
        manifest = _project._load_dump_manifest(Path(dump_dir))
    except (OSError, ValueError):
        return {}
    base_of, _replaced = _input_cubins(Path(dump_dir), manifest, force=force)
    return {str(c["dir"]): base_of(c) for c in manifest.get("cubins") or ()}


def nvinfo_table_gate(out, dump_dir, *, redump_dir=None, bases=None, read_images=embedded_cubins) -> None:
    """Every table of code offsets in the ``.nv.info`` of each function the apply changed still
    holds (rsi_core.nvinfo_tables): each entry sits on an instruction of the kind it listed, every
    EXIT is listed, EIATTR_COOP_GROUP_MASK_REGIDS still pairs with the cooperative-group list, and
    a function with a table that cuda-edit cannot rewrite keeps its code in place. It judges every
    apply's bytes, whichever verb wrote the workspace, against the dump's input, mapping each row
    through its kernel's .map; a whole-cubin replacement (install-cubin), which cuda-edit ships as
    it is, is judged by ``check_replacement``. ``bases`` is :func:`nvinfo_baseline`, read before
    cuda-edit wrote ``out``; without it the input is read now. A refusal removes ``out`` and the
    redump directory, so stale offsets are never written."""
    from rsi_core import nvinfo_tables as _tables
    dump_dir = Path(dump_dir)
    problems: list[str] = []
    try:
        cubins = list(_project._load_dump_manifest(dump_dir).get("cubins") or ())
        if bases is None:
            bases = nvinfo_baseline(dump_dir)
        outputs = _output_cubins(out, len(cubins), read_images)
        for cubin in cubins:
            cdir = dump_dir / str(cubin["dir"])
            after = outputs[None] if None in outputs else outputs.get(int(cubin["idx"]))
            if after is None:
                problems.append("%s: the output holds no cubin for it" % cubin["dir"])
                continue
            base = bases.get(str(cubin["dir"]))
            before = (cdir / "cubin.cubin").read_bytes()
            if base is not None and before != base:
                problems += ["%s: %s" % (cubin["dir"], p) for p in _tables.check_replacement(base, after)]
                continue
            # not replaced: cubin.cubin is the input's own bytes, the ones the .maps number
            old_text = _verdict.text_sections(before) or {}
            rows_of, copies_of = {}, {}
            for k in cubin.get("kernels") or ():
                name = str(k["name"])
                stem = str(k["bin"]).removesuffix(".bin")
                map_path = cdir / (stem + ".map")
                old = old_text.get(".text." + name)
                if not map_path.exists() or old is None:
                    continue
                new_bin = (cdir / str(k["bin"])).read_bytes()
                rows = [None] * (len(new_bin) // _tables.INSTR_BYTES)
                for o, pc in _changes._parse_map_remap(map_path, len(new_bin), len(old)).items():
                    rows[pc // _tables.INSTR_BYTES] = o
                rows_of[name] = rows
                copies_of[name] = _tables.map_copies(map_path.read_text())
            problems += ["%s: %s" % (cubin["dir"], p)
                         for p in _tables.check_cubin(before, after, rows_of, copies_of=copies_of)]
    except Exception as exc:        # noqa: BLE001 - a gate that cannot run removes the output too
        problems.append("the check could not run (%s: %s)" % (type(exc).__name__, exc))
    if not problems:
        return
    discard_applied_output(out, redump_dir)
    raise _common.refusal("nvinfo_tables", (
        "nvinfo_tables: the edit would leave the .nv.info tables of code offsets wrong, so nothing "
        "was written (removed %s):\n  " % out) + "\n  ".join(problems[:12])
        + ("\n  ... and %d more" % (len(problems) - 12) if len(problems) > 12 else ""))


def register_budget(out, dump_dir, *, redump_dir=None, bases=None, read_images=embedded_cubins,
                    cuda_edit="cuda-edit") -> list[dict]:
    """No edited kernel of ``out`` may name a register past its allocation (regbudget.py): its count is
    raised (fact ``regcount_raised``) or, when it cannot be (inside a container), the apply refuses
    and ``out`` is removed."""
    from kerneltools.sassedit import regbudget as _rb
    dump_dir = Path(dump_dir)
    try:
        data = Path(out).read_bytes()
        manifest = _project._load_dump_manifest(dump_dir)
        cubins = list(manifest.get("cubins") or ())
        if bases is None:
            bases = nvinfo_baseline(dump_dir)

        from kerneltools.sassedit.jumptables import is_cubin
        if is_cubin(data):
            cdir = cubins[0]["dir"] if len(cubins) == 1 else None
            base = bases.get(cdir)
            image = dump_dir / cdir / "cubin.cubin" if base is not None else None
            if image is not None and image.read_bytes() != base:
                # a whole-cubin replacement ships byte for byte: judged, never raised over
                try:
                    _rb.check_cubin(data, base, grow=False)
                except ValueError as exc:
                    raise ValueError("%s; %s is a whole-cubin replacement, shipped byte for "
                                     "byte: raise its count before installing it"
                                     % (exc, cubins[0]["dir"])) from None
                new, raised = data, []
            else:
                new, raised = _rb.check_cubin(data, base)
            if new != data:
                atomic_write_bytes(out, new, fsync=False)
        else:
            raised = []
            kind = (manifest.get("input") or {}).get("kind") or "container"
            outputs = read_images(out, data)
            if set(outputs) != {c["idx"] for c in cubins}:
                raise ValueError(f"register budget: the applied {kind} has a different set of cubins")
            for cubin in cubins:
                # Judge the images that will ship. Their metadata cannot grow inside the container.
                try:
                    _rb.check_cubin(outputs[cubin["idx"]], bases.get(cubin["dir"]), grow=False)
                except ValueError as exc:
                    image = dump_dir / cubin["dir"] / "cubin.cubin"
                    raise ValueError(f"{cubin['dir']}: {exc}. To change the allocation, edit {image} "
                                     "separately and use install-cubin to replace it") from None
    except (OSError, ValueError) as exc:
        discard_applied_output(out, redump_dir)
        message = f"{exc}. The proposed output was discarded."
        trial = getattr(exc, "count_trial", None)
        if trial:
            import shlex
            kernel, count = trial
            command = shlex.join([cuda_edit, "regcount", str(image), kernel, str(count),
                                  "trial.cubin", "--allow-shrink"])
            message += f" For an unverified trial of the count alone, run `{command}`."
        refusal = _common.refusal("registers", message)
        if trial:
            refusal.force_words_available = False
        raise refusal from None
    if raised:
        _session.note("regcount_raised", raised)
        for line in _rb.describe(raised):
            _session.emit(line)
    return raised
