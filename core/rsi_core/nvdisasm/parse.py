"""disasm() and stored() for one whole input, the parsers callers share, the CLI and selftest."""
from __future__ import annotations

import functools
import hashlib
import os
import re
import stat
import sys

from rsi_core import serve_mode

from . import admission, daemon, nvbinary, process, store, worddecode


PLR_COUNT_FLAGS = ("-c", "-plr", "-lrm", "count")


def disasm(src, *flags, arch=None, exe=None, timeout=None, out_cap=None, mem_cap=None,
           cache=True, soft=False, run_timeout=None, make=None):
    """nvdisasm's stdout for one whole input: a path (opened once; nvdisasm reads the descriptor
    that was hashed), bytes, or with arch= a blob of raw instruction words (--binary=SMxx first).
    timeout covers admission plus the run, and run_timeout the run alone (its breach is tagged
    "run-timeout"); out_cap and mem_cap are bytes; none of these is in the store's key. make: a
    producer of this listing that needs no run, for a caller that can make the text nvdisasm
    prints for this input from another listing (the oracle gate and KernelScope render a
    stall-only variant's listings from the cubin it differs from in scheduling bits alone).
    Where the call keeps listings, a miss in the memos and the store calls make(tag, digest) first,
    as the one producer that other calls for the same key wait on, with the identity().tag of the
    binary the key names and the input's sha256; its text, unless None, is the answer, kept as a
    run's is while that binary is still the one in use (answered_by() "made"), and otherwise
    nvdisasm runs, as it does when make raises: a producer is optional work, which never fails the
    call. Raises Error; soft=True returns an Outcome instead (Unavailable still raises)."""
    nvbinary._refuse_if_off()                    # before path(): a refusal says so, not that the binary is missing
    if soft:
        try:
            return nvbinary.Outcome(disasm(src, *flags, arch=arch, exe=exe, timeout=timeout,
                                  out_cap=out_cap, mem_cap=mem_cap, cache=cache,
                                  run_timeout=run_timeout, make=make))
        except nvbinary.Error as e:
            return nvbinary.Outcome(None if isinstance(e, nvbinary.Timeout) else e.output, e.soft_tag, e.stderr,
                           e.returncode, e.truncated)
    admission._answer.by, admission._answer.kept = None, False
    flags = ((nvbinary.arch_flag(arch),) if arch else ()) + tuple(str(f) for f in flags)
    binp, use = nvbinary.path(exe), cache and store.cache_on()
    admission._answer.kept = use
    ram = cache and not use and store._ram_only()
    once = functools.partial(store._once, store=False) if ram else store._once
    use = use or ram                            # below, "use" is: a memo keys this call
    if use:                                     # the identity keys the memo; no memo, no hash
        st_key, ident = nvbinary._identity(exe)
        h = hashlib.sha256()                    # the input's own digest: never runs into the flags

        def key():
            return store._listing_key(ident, flags, (), h.digest())

        def keep():
            return nvbinary._same_binary(st_key, ident.path)
    made = []

    def first_made(produce):
        """``produce``, the run, unless make's text answers first under the same binary."""
        if make is None:
            return produce

        def made_first():
            try:
                text = make(ident.tag, h.digest())
            except Exception:                   # a producer is optional: its failure is no answer
                text = None
            if text is not None and keep():     # read last: a binary replaced meanwhile runs
                made.append(True)
                return text
            return produce()
        return made_first

    def answered(text):
        if made:
            admission._answer.by = "made"
        return text
    warm = (daemon._warm_mode(binp)
            if arch and out_cap is None and mem_cap is None and daemon._warm_base(flags) else None)
    run = dict(timeout=timeout, out_cap=out_cap, mem_cap=mem_cap, run_timeout=run_timeout)
    if isinstance(src, (bytes, bytearray, memoryview)):
        data = bytes(src)
        if not use:
            text = daemon._run_bytes(binp, flags, data, warm, run)[0]
            admission._answer.by = "run"
            return text
        h.update(data)
        return answered(once(key(), first_made(lambda: daemon._run_bytes(binp, flags, data, warm, run)[0]),
                             keep, timeout))
    name = os.fspath(src)
    if warm == daemon._PIPE:                           # the pipe daemons take bytes: a path runs cold
        warm = None
    try:
        f = open(name, "rb", buffering=0)
    except OSError as e:
        raise nvbinary.Error(f"cannot open nvdisasm input {name}: {e}", tag="spawn") from e
    with f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise nvbinary.Error(f"nvdisasm input is not a regular file: {name}", tag="spawn")
        if use:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            if nvbinary._stat_key(os.fstat(f.fileno())) != nvbinary._stat_key(before):
                raise nvbinary.Error(f"nvdisasm input changed while hashing: {name}", tag="spawn")

        def run_it():
            fd = f.fileno()
            if process._PROC_FD and warm is None:
                text = process.spawn([binp, *flags, f"/proc/self/fd/{fd}"], pass_fds=(fd,), **run)
                same = nvbinary._stat_key(os.fstat(fd)) == nvbinary._stat_key(before)
            else:                                   # the daemon (or no /proc) opens by path
                real = os.path.realpath(name)
                text = process.spawn([warm[0] if warm else binp, *flags, real],
                              env=warm[1] if warm else None, **run)
                try:
                    same = nvbinary._stat_key(os.stat(real)) == nvbinary._stat_key(before) \
                        == nvbinary._stat_key(os.fstat(fd))
                except OSError:
                    same = False
            if not same:
                raise nvbinary.Error(f"nvdisasm input changed while it was read: {name}", tag="spawn")
            admission._answer.by = "run"
            return text
        return answered(once(key(), first_made(run_it), keep, timeout)) if use else run_it()


def stored(src, *flags, exe=None, tag=None, max_bytes=None, touch=True) -> str | None:
    """The listing disasm(src, *flags, exe=exe) would answer from this process's memo or the store,
    without running nvdisasm; None when neither holds it, when there is no oracle or it is not the
    binary whose identity().tag is ``tag``, when the stored row is damaged, or when the listing is
    longer than max_bytes bytes of UTF-8. A process that keeps nothing (cache_on) answers None, except
    a guest build's worker, whose RAM memo alone it reads (_ram_only), so a pass derived from the oracle
    gate's listing there costs no second run, as it costs none elsewhere (about 0.4 s). src:
    a regular file's path (read once) or bytes. A caller that can derive the listing it wants from
    another one asks for that one here, and runs its own pass on None. touch=False makes the store
    read an optional one: it writes nothing, counts no hit and waits for nothing, and it reads a
    listing file, or the SQLite file only while this process holds it open (_peek), so it answers
    None rather than wait."""
    ram = serve_mode.guest_worker() and store._ram_only()
    if not (store.cache_on() or ram):
        return None
    try:
        _st, ident = nvbinary._identity(exe)
    except nvbinary.Unavailable:
        return None
    if tag is not None and ident.tag != tag:
        return None
    flags = tuple(str(f) for f in flags)
    if isinstance(src, (bytes, bytearray, memoryview)):
        digest = hashlib.sha256(bytes(src)).digest()
    else:
        h = hashlib.sha256()
        try:
            fd = os.open(os.fspath(src), os.O_RDONLY | os.O_NONBLOCK)    # a FIFO never blocks
        except OSError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            for block in iter(lambda: os.read(fd, 1 << 20), b""):
                h.update(block)
        except OSError:
            return None
        finally:
            os.close(fd)
        digest = h.digest()
    key = store._listing_key(ident, flags, (), digest)
    with store._lock:
        scoped = not (serve_mode.process_memos() or ram)
        text = None if scoped else store._memo.hit(key)
    if text is None and ram:
        return None
    if text is None:
        # a cut-off, padded or too long entry is no listing; a touched hit is counted
        text = store._get_listing(key, max_bytes=max_bytes, touch=touch)
        if text is None:
            return None
        store._remember(key, text)
    elif max_bytes is not None and len(text.encode("utf-8")) > max_bytes:
        return None
    return text


# A -gi listing's inline chain rows, which -g prints as their innermost frame alone (plain_of_inline)
_LINE_ROW = "\t//## File "


_INLINED_AT = " inlined at "


_INLINE_ROW_RE = re.compile(r'\t//## File ("[^"\n]*", line \d+) inlined at ("[^"\n]*", line \d+)')


def plain_of_inline(text: str) -> str | None:
    """``-gi[ -hex]`` text -> ``-g[ -hex]`` text, or None when a line-info row has a shape this does
    not know, and then the caller runs the -g pass itself. -gi prints an instruction's inline chain
    innermost frame first, each frame naming the one it is inlined at, down to a frame inlined
    nowhere; -g prints the innermost frame alone:

        //## File "a.cuh", line 3 inlined at "k.cu", line 9      ->    //## File "a.cuh", line 3
        //## File "k.cu", line 9

    Byte-identical to nvdisasm's own -g, which KernelScope's tests/test_plain_of_inline.py checks
    over real cubins."""
    if _INLINED_AT not in text:
        return text
    out: list = []
    outer = None                    # the frame the row above said it is inlined at
    for ln in text.split("\n"):
        if outer is not None:
            # the chain goes on, so this row must be that frame, inlined further or not
            if ln == _LINE_ROW + outer:
                outer = None
                continue
            m = _INLINE_ROW_RE.fullmatch(ln)
            if m is None or m.group(1) != outer:
                return None
            outer = m.group(2)
            continue
        if _INLINED_AT in ln:
            m = _INLINE_ROW_RE.fullmatch(ln)
            if m is None:
                return None
            out.append(_LINE_ROW + m.group(1))
            outer = m.group(2)
            continue
        out.append(ln)
    return None if outer is not None else "\n".join(out)


# ---- parsers callers share ---------------------------------------------------------------------

# `-c -hex`: `.section .text.<kernel>,` headers, then `/*addr*/ TEXT ; /* 0xLO */` and a bare
# `/* 0xHI */` line per instruction.
_SEC_RE = re.compile(r"^\s*\.section\s+\.text\.(\S+?),")


_INSN_RE = re.compile(r"/\*(?P<pc>[0-9a-fA-F]+)\*/\s+(?P<sass>.*?);")


_WORD_RE = re.compile(r"\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s*")


def kernels(text: str) -> dict:
    """Read each kernel's (word, text) pairs in address order from a -c -hex listing.

    Row i must start at 16*i in its section and have two complete 64-bit
    words. Callers use the row index to locate the instruction in the cubin.
    """
    out: dict = {}
    cur = None
    lines = iter(text.splitlines())
    for line in lines:
        ms = _SEC_RE.match(line)
        if ms:
            name = ms.group(1)
            cur = out.setdefault(name, [])
            continue
        if cur is None:
            continue
        mi = _INSN_RE.search(line)
        if mi:
            expected = 16 * len(cur)
            if int(mi["pc"], 16) != expected:
                raise nvbinary.Error(
                    f"nvdisasm -c -hex: {name} at 0x{mi['pc']}, expected 0x{expected:x}",
                    tag="incomplete-listing")
            ml = _WORD_RE.fullmatch(line, mi.end())
            if not ml:
                raise nvbinary.Error(
                    f"nvdisasm -c -hex: {name} at 0x{mi['pc']} needs a 16-digit low word",
                    tag="incomplete-listing")
            mh = _WORD_RE.fullmatch(next(lines, ""))
            if not mh:
                raise nvbinary.Error(
                    f"nvdisasm -c -hex: {name} at 0x{mi['pc']} needs a 16-digit high word",
                    tag="incomplete-listing")
            word = int(ml[1], 16) | (int(mh[1], 16) << 64)
            cur.append((word, mi["sass"].strip()))
    return out


# `-c -plr -lrm count`: per instruction one `#` cell per register group in use (GPR, PRED, UGPR,
# UPRED), blank meaning 0; the row's count is their sum. Padding past `.size` gets no row.
_PLR_GROUPS = ("GPR", "PRED", "UGPR", "UPRED")


_PLR_SECTION_RE = re.compile(r"^\s*\.section\s+([^,\s]+)")


_PLR_ROW_RE = re.compile(r"^/\*([0-9a-fA-F]+)\*/\s*(\S.*)?$")


def _plr_bars(row: str) -> list:
    return [i for i, c in enumerate(row) if c == "|"]


def _plr_cells(row: str, bars: list) -> list:
    return [row[a + 1:b].strip() for a, b in zip(bars, bars[1:])]


#: an instruction line of a listing (its offset comment, then no directive), without its hex
_INSTRUCTION = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+([^\s.][^/]*)")


#: a local load or store (a call is not one: a callee's frame moves R1 in its own body, and
#: ptxas calls frameless subroutines for a division or a square root)
_LOCAL_OPS = re.compile(r"\b(?:LDL|STL)\b")


#: R1, the stack pointer, mentioned at all
_STACK_POINTER = re.compile(r"\bR1\b")


#: the local window's base, which a generic address of local memory is made from: c[0x0][0x20]
#: (and +4) on sm_75 to sm_90a, c[0x0][0x2f8] (and +4, or a 128-bit read at 0x2f0) on sm_100a to
#: sm_120a (CUDA 13.4); a register-indexed c[0x0] read, which may land there; or its special
#: registers (SR_LWINLO/HI, SR_LMEM*)
_LOCAL_WINDOW = re.compile(
    r"c\[0x0\]\[(?:0x(?:20|24|2f0|2f8|2fc)\]|U?R\d)|\bSR_L(?:WIN|MEM)")


#: a function's first word loading R1 from the constant bank: every kernel has one
_STACK_POINTER_LOAD = re.compile(r"\b(?:LDC|MOV|IMAD\.MOV\.U32)\s+R1,\s*(?:RZ,\s*RZ,\s*)?c\[0x0\]\[")


def reaches_local(text: str) -> bool:
    """Whether an instruction of a ``-gi -hex`` listing may reach local memory: an LDL or STL, any
    use of R1, the stack pointer, but loading it (an ``alloca`` or a local array reached through a
    generic pointer moves R1 and uses generic LD/ST, with no LDL or STL), or a read of the local
    window's base (``cvta.local`` of any address)."""
    for line in text.splitlines():
        # instructions only: a label, a directive or a symbol named LDL is not one
        m = _INSTRUCTION.match(line)
        if m and (_LOCAL_OPS.search(m[1]) or _LOCAL_WINDOW.search(m[1])
                  or (_STACK_POINTER.search(m[1]) and not _STACK_POINTER_LOAD.search(m[1]))):
            return True
    return False


def life_counts(text: str) -> tuple:
    """`-c -plr -lrm count` text -> (counts, errors): counts[kernel][addr] registers occupied at
    that offset. Any anomaly (unknown group, misaligned or non-numeric cell, duplicate address,
    no table) puts the kernel in errors instead. Only a trailing tail of NOP pad rows may lack a
    count."""
    counts: dict = {}
    errors: dict = {}
    func = table = header = bars = pad_at = None

    def finish():
        if func is None or func in errors:
            return
        if table is None:
            errors[func] = "no -plr count table for this section"
        else:
            counts[func] = table

    for raw in text.splitlines():
        p = raw.find("// ")
        code = (raw if p < 0 else raw[:p]).strip()
        trailer = None if p < 0 else raw[p + 3:].rstrip()
        if trailer is not None and not trailer.startswith(("|", "+")):
            trailer = None                             # a prose comment
        ms = _PLR_SECTION_RE.match(code)
        if ms:
            finish()
            name = ms.group(1)
            func = name[len(".text."):] if name.startswith(".text.") else None
            table = header = bars = pad_at = None
            if func is not None and (func in counts or func in errors):
                counts.pop(func, None)
                errors[func] = "section .text.%s appears twice in the -plr output" % func
            continue
        if func is None or func in errors:
            continue
        mi = _PLR_ROW_RE.match(code)
        is_insn = mi is not None and bool(mi.group(2))
        if bars is None:                              # still reading the header
            if trailer is None:
                if is_insn:
                    errors[func] = "instruction /*%s*/ before the -plr header" % mi.group(1)
                continue
            if trailer.startswith("+"):
                if header is None:
                    header = []
                    continue
                if len(header) != 2:
                    errors[func] = ("-plr header has %d rows, want the group names and the # "
                                    "row (-lrm count)" % len(header))
                    continue
                names_row, count_row = header
                b = _plr_bars(names_row)
                names = _plr_cells(names_row, b)
                if len(b) < 2 or _plr_bars(count_row) != b:
                    errors[func] = "-plr header rows misaligned: %r" % names_row[:80]
                elif not names or any(n not in _PLR_GROUPS for n in names) \
                        or len(set(names)) != len(names):
                    errors[func] = "unknown or repeated -plr register groups %r" % names
                elif any(c != "#" for c in _plr_cells(count_row, b)):
                    errors[func] = ("-plr header is not count mode (want one # per group): %r"
                                    % count_row[:80])
                else:
                    bars, table = b, {}
                continue
            if header is not None:
                header.append(trailer)
            continue
        if not is_insn:
            continue                                  # labels, directives, borders
        if trailer is None:                           # the trailing NOP pad: no count
            if not re.fullmatch(r"NOP\s*;?", mi.group(2).strip()):
                errors[func] = ("-plr row missing for a non-padding instruction: %r"
                                % raw.strip()[:120])
            elif pad_at is None:
                pad_at = mi.group(1)
            continue
        if pad_at is not None:
            errors[func] = ("-plr row missing for /*%s*/ inside the section, not in its "
                            "padding tail" % pad_at)
            continue
        if _plr_bars(trailer) != bars:
            errors[func] = "-plr row misaligned with its header: %r" % raw.strip()[:120]
            continue
        total = 0
        for cell in _plr_cells(trailer, bars):
            if cell == "":
                continue                              # nvdisasm's 0
            if not cell.isdigit():
                errors[func] = "non-numeric -plr count %r in %r" % (cell, raw.strip()[:120])
                break
            total += int(cell)
        if func in errors:
            continue
        addr = int(mi.group(1), 16)
        if addr in table:
            errors[func] = "duplicate -plr row for address %#x" % addr
            continue
        table[addr] = total
    finish()
    return counts, errors


# ---- CLI and selftest --------------------------------------------------------------------------

def _selftest(arch: str) -> int:
    """words() and disasm() against the live nvdisasm: batch decode, duplicates, illegal words
    (named and unnamed), pc0 independent of position, a raw blob."""
    dfma = 0x000FC20000000008000000060204722B    # DFMA R4, R2, R6, R8
    bra = 0x000FC2000380000000000000003C7947     # BRA 0x100 (PC-relative)
    dead = int.from_bytes(bytes.fromhex("deadbeef" * 4), "little")
    got = worddecode.words([dfma, bra, dead, 0, dfma], arch, cache=False)
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and bool(cond)

    check("legal word decodes", got[0] is not None and "DFMA" in got[0])
    check("duplicate word fans out", got[4] == got[0])
    check("named illegal -> None", got[2] is None)
    check("unnamed illegal (zeros) -> None", got[3] is None)
    check("PC-relative decoded", got[1] is not None and got[1].startswith("BRA"))
    check("pc0 regardless of position", got[1] == worddecode.words([bra], arch, cache=False)[0])
    raw = disasm(dfma.to_bytes(16, "little") * 2, arch=arch, cache=False)
    check("raw blob disassembles", raw.count("DFMA") == 2)
    print("selftest:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def _main(argv: list) -> int:
    import json
    if not argv or argv[0] in ("-h", "--help"):
        print(sys.modules[__package__].__doc__)     # the package's docstring is the usage text
        return 0 if argv else 2
    verb = argv[0]
    if verb == "identity":
        print(json.dumps(nvbinary.identity()._asdict(), indent=1))
    elif verb == "stats":
        print(json.dumps(store.stats(), indent=1))
    elif verb == "prune":
        # A person's prune also reconciles. `prune --pass` is the pass alone, which a put starts
        # (store._start_pass): it does nothing when the store's file is missing, so a removed store
        # is not made again. "busy" says another process's pass held the lock, so this ran none.
        # `prune --pass SECONDS` is a piece of a pass: it starts no step once SECONDS have gone, and
        # "stopped" says that the time ended it, so there may be more to do. The next piece goes on
        # from there, because a piece evicts whenever the store is over 90% of its cap.
        store._lower_priority()
        stopped = False
        if argv[1:2] == ["--pass"]:
            import time
            seconds = float(argv[2]) if argv[2:] else None
            if seconds is not None and not seconds > 0:         # 0, a negative number or nan: no step would run
                print("prune --pass SECONDS: SECONDS is a number above 0", file=sys.stderr)
                return 2
            cap, start = store._max_bytes(), time.monotonic()
            n = store._pass(cap, seconds) if cap is not None and os.path.exists(store.db_path()) else 0
            deleted, busy = n or 0, n is None
            stopped = seconds is not None and not busy and time.monotonic() - start >= seconds
        else:
            deleted, busy = store._prune(reconcile=True)
        print(json.dumps({"deleted": deleted, **({"busy": True} if busy else {}),
                          **({"stopped": True} if stopped else {})}))
    elif verb == "clear":
        store.clear()
        print("cleared", store.db_path())
    elif verb == "selftest":
        return _selftest(argv[1] if len(argv) > 1 else "SM100a")
    elif verb == "words":
        texts = worddecode.words([bytes.fromhex(h) for h in argv[2:]], argv[1])
        print("\n".join(f"{h}\t{t or ''}" for h, t in zip(argv[2:], texts)))
    else:
        sys.stdout.write(disasm(verb, *argv[1:]))
    return 0
