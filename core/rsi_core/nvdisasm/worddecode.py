"""words(): 128-bit instruction words to offset-0 text."""
from __future__ import annotations

import hashlib
import re

from . import admission, daemon, nvbinary, store


CHUNK = 4096                    # words per --binary call through the fork server, at most


COLD_CHUNK = 1 << 16            # words per cold call (1 MiB of input), at most


FAR_BASE = 0x4000000            # the pc0 render base: a token that moves with it is PC-relative


# Mnemonics whose operands are PC-relative (the reference engine's list). synthlib.PC_RELATIVE
# mirrors it.
PC_RELATIVE = frozenset({"BRA", "BRX", "BRXU", "CALL", "CALLU", "JMP", "JMX", "JMXU", "RET",
                         "BSSY", "BSYNC", "BREAK", "PBK", "SSY", "CAL", "PRET", "WARPSYNC",
                         "LEPC", "ULEPC"})


# ---- words: 128-bit instruction words, offset-0 text ----------------------------------------------

_LINE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*$")


_ADDR = re.compile(r"at address 0x([0-9a-fA-F]+)")


_HEX = re.compile(r"-?0x[0-9a-fA-F]+")


def mnemonic(text: str) -> str:
    """Base mnemonic: '@P0 IMAD.HI ..' -> 'IMAD'."""
    body = text.strip()
    if body.startswith("@"):
        parts = body.split(None, 1)
        body = parts[1] if len(parts) > 1 else ""
    return (body.split() or [""])[0].split(".")[0]


def is_pc_relative(text: str) -> bool:
    return mnemonic(text or "") in PC_RELATIVE


class _Rendered(dict):
    """render's {index: text}. ``forked``: a fork server answered, so decode has nvdisasm itself
    render a word it printed nothing for before that word counts as illegal."""
    forked = False


def render(group, flag, binp, base, timeout, cold=False, ready_only=False, raw=False) -> dict:
    """One --binary call over the packed words -> {index: text} (a _Rendered). Raises Error.
    cold=True skips the fork server: a silent verdict is only ever read from nvdisasm itself.
    ready_only: only a fork-server decoder already running answers, else _NotReady (_run_bytes).
    raw=True: each text is ``(column, row)``, the row as nvdisasm printed it from the column where
    its text starts, " ;" included, for a caller that places it in a listing (words_once raw=)."""
    argv_tail = [flag] + (["--base-address", hex(base)] if base else [])
    text, forked = daemon._run_bytes(binp, argv_tail, b"".join(group), None if cold else daemon._warm_mode(binp),
                              dict(timeout=timeout, out_cap=None, mem_cap=None), ready_only)
    lines = _Rendered()
    lines.forked = forked
    for ln in text.splitlines():
        m = _LINE.match(ln)
        if m:
            off = int(m.group(1), 16) - base
            if off >= 0 and off % 16 == 0 and off // 16 < len(group):
                lines[off // 16] = ((m.start(2), m.group(2)) if raw
                                    else " ".join(m.group(2).rstrip(";").split()))
    return lines


def refused(stderr, returncode) -> bool:
    """Whether a failed run's stderr is nvdisasm's verdict that the input holds an illegal
    instruction, the only failure a caller may read as "illegal". A signal, an exit other than
    0/1, a timeout or slot wait (returncode None), a cap, an allocation failure or a failure that
    names no instruction is a failed run, never a verdict."""
    err = stderr or ""
    fatal = err.find("nvdisasm fatal")
    decode_fatal = fatal >= 0 and "at address 0x" in err[fatal:]       # e.g. two patterns matched
    verdict = "Illegal instruction found" in err or decode_fatal or any(
        ln.startswith("nvdisasm error") and _ADDR.search(ln) for ln in err.splitlines())
    return (returncode in (0, 1) and verdict and "Memory allocation failure" not in err
            and (fatal < 0 or decode_fatal))


def _attempt(group, flag, binp, timeout, cold=False, ready_only=False, raw=False):
    """A render, or the Error whose stderr is nvdisasm's verdict on these words (refused());
    anything else raises: never "illegal", never stored."""
    try:
        return render(group, flag, binp, 0, timeout, cold, ready_only, raw)
    except nvbinary.Timeout:
        raise
    except nvbinary.Error as e:
        if e.tag not in ("exit", "error-lines") or not refused(e.stderr, e.returncode):
            raise
        return e


def decode(miss, flag, binp, timeout, keep=lambda rows: None) -> dict:
    """{word: text | None} for distinct, unstored words (section 4 of the door's design): one
    chunk per slot this caller may hold; named words are illegal and the rest run again; an unnamed
    reject halves (unless its "Illegal instruction found" count covers the chunk); words a clean
    call printed no line for are rendered once more among themselves, and illegal if still silent;
    then PC-relative words that sat at a non-zero offset are rendered at FAR_BASE and their targets
    rebased to offset 0. A job starts as soon as the call it follows answers: a long bisection
    chain never holds the others back. A cold call pays nvdisasm's table build (0.2-0.4 s), a
    fork-server call does not: only a cold chunk grows past CHUNK. keep(rows) gets each (word,
    answer) once, as soon as it is final: all but the far-base words while that pass runs."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    out, legal, line = {}, {}, admission.is_interactive()
    mode = daemon._warm_mode(binp)
    # a scoped process sends its daemons small calls only (_pipe_small): a larger batch chunks cold
    cold = mode is None or (mode == daemon._PIPE and not daemon._pipe_small(len(miss)))
    cap, n = (COLD_CHUNK if cold else CHUNK), admission.slots()
    lanes = n if n <= 2 or line else n - 1     # the reserved slot serves interactive calls only
    size = max(256, min(cap, -(-len(miss) // lanes)))

    def on_line(fn, *a):                       # pool threads keep the caller's slot line
        with admission.interactive(line):
            return fn(*a)

    def follow(g, quiet, r) -> list:
        """Record the verdicts call r gives on group g; return the jobs it leaves."""
        if isinstance(r, dict):
            for i, w in enumerate(g):
                if i in r:
                    legal[w] = (r[i], 16 * i)
            silent = [w for i, w in enumerate(g) if i not in r]
            # a fork server's silence is confirmed by nvdisasm itself, which answered a call no
            # pipe daemon could take
            if silent and (quiet or (len(g) == 1 and not r.forked)):
                out.update(dict.fromkeys(silent))
                return []
            return [(silent, True)] if silent else []
        named = {int(a, 16) // 16 for ln in r.stderr.splitlines()
                 if ln.startswith("nvdisasm error") for a in _ADDR.findall(ln)
                 if int(a, 16) % 16 == 0 and int(a, 16) // 16 < len(g)}
        if named:
            out.update((g[i], None) for i in named)
            rest = [w for i, w in enumerate(g) if i not in named]
            return [(rest, quiet)] if rest else []
        if len(g) == 1 or r.stderr.count("Illegal instruction found") >= len(g):
            out.update(dict.fromkeys(g))
            return []
        return [(g[:len(g) // 2], quiet), (g[len(g) // 2:], quiet)]

    with ThreadPoolExecutor(lanes + 1) as pool:   # + the store write; threads start on demand
        def each(fn, jobs):
            if len(jobs) == 1:
                return [fn(jobs[0])]
            return list(pool.map(lambda j: on_line(fn, j), jobs))
        jobs = [(miss[i:i + size], False) for i in range(0, len(miss), size)]
        if len(jobs) == 1:                     # a small batch: no thread hop unless it splits
            jobs = follow(*jobs[0], _attempt(jobs[0][0], flag, binp, timeout))
        pending = {pool.submit(on_line, _attempt, g, flag, binp, timeout, q): (g, q)
                   for g, q in jobs}
        try:
            while pending:
                for fut in wait(pending, return_when=FIRST_COMPLETED)[0]:
                    g, quiet = pending.pop(fut)
                    for g2, q2 in follow(g, quiet, fut.result()):
                        pending[pool.submit(on_line, _attempt, g2, flag, binp, timeout, q2)] = \
                            (g2, q2)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        moved = [w for w, (t, at) in legal.items() if at and is_pc_relative(t)]
        # one round of legal words (no bisection): even parts, one per lane, none much under
        # CHUNK words (each part pays a cold table build) and none over the cap
        k = max(-(-len(moved) // cap), min(lanes, len(moved) // CHUNK), 1)
        far = max(1, -(-len(moved) // k))
        parts = [moved[i:i + far] for i in range(0, len(moved), far)]
        # every other answer is final: a pool thread stores them while this thread renders (a
        # render stays on the caller's thread, where Ctrl-C reaches it and kills nvdisasm)
        held = set(moved)
        rows = [*out.items(), *((w, t) for w, (t, _) in legal.items() if w not in held)]
        kept = pool.submit(keep, rows) if parts else keep(rows)    # None: nothing to overlap
        alone = []
        for part, got in zip(parts, each(lambda p: render(p, flag, binp, FAR_BASE, timeout),
                                         parts)):
            for j, w in enumerate(part):
                t, at = legal[w]
                fixed = _rebase(t, at, got.get(j), FAR_BASE + 16 * j)
                if fixed is None:
                    alone.append(w)
                else:
                    legal[w] = (fixed, 0)
        for w, r in zip(alone, each(lambda w: render([w], flag, binp, 0, timeout), alone)):
            if r.get(0) is None:               # printed in company, silent alone: no verdict
                raise nvbinary.Error(f"nvdisasm printed word {w.hex()} in a batch but not alone at "
                            "offset 0", tag="exit", returncode=0)
            legal[w] = (r.get(0), 0)
        if kept is not None:
            kept.result()
    out.update((w, t) for w, (t, _) in legal.items())
    keep([(w, out[w]) for w in moved])
    return out


def _rebase(a: str, oa: int, b: str | None, ob: int) -> str | None:
    """Text a, rendered at byte offset oa, as it reads at offset 0, given b rendered at ob: a hex
    token that moved by exactly ob - oa is a PC-relative target and becomes its offset-0 value,
    printed the way nvdisasm prints (-0x.. when negative); no other token changes. None when the
    two do not align token for token (the word is then asked alone at offset 0)."""
    if b is None or _HEX.sub("#", a) != _HEX.sub("#", b):
        return None
    toks = iter(zip(_HEX.findall(a), _HEX.findall(b)))

    def one(_m):
        x, y = next(toks)
        va, vb = int(x, 16), int(y, 16)
        if va != vb and vb - va == ob - oa:
            v = va - oa
            return f"-0x{-v:x}" if v < 0 else f"0x{v:x}"
        return x
    return _HEX.sub(one, a)


def _pack(x) -> bytes:
    if isinstance(x, (bytes, bytearray, memoryview)):
        b = bytes(x)
        if len(b) != 16:
            raise ValueError(f"an instruction word is 16 bytes, got {len(b)}")
        return b
    return int(x).to_bytes(16, "little")


def words(ics, arch, *, exe=None, timeout=None, cache=True, held_only=False) -> list | None:
    """The text nvdisasm prints for each 128-bit word (int or 16 LE bytes; any order, duplicates
    fine) at offset 0, minus "/*addr*/" and " ;", whitespace runs collapsed; None only where
    nvdisasm itself calls the word illegal. Aligned to the input. Raises Error / Unavailable.
    ``held_only``: the answers only when the store already holds every one, else None, and
    nvdisasm never runs (a caller that would otherwise pay a run it can do without). Its store read
    is an optional one (_peek), which writes nothing and waits for nothing, and reads only a store
    this process holds open, so it answers None rather than wait."""
    keys = [_pack(x) for x in ics]
    if not keys:
        return []
    nvbinary._refuse_if_off()                    # before path(): a refusal says so, not that the binary is missing
    uniq = list(dict.fromkeys(keys))
    binp, flag, use, res = nvbinary.path(exe), nvbinary.arch_flag(arch), cache and store.cache_on(), {}
    if use:                                     # the identity keys the store; no store, no hash
        st_key, ident = nvbinary._identity(exe)
        pre = hashlib.sha256(b"W1\0" + "\0".join((ident.sha256, ident.version, flag)).encode()
                             ).digest()[:8]
        for k, v in (store._peek if held_only else store._get)([pre + w for w in uniq]).items():
            res[k[8:]] = None if v is None else v.decode("utf-8", "replace")
    miss = [w for w in uniq if w not in res]
    if miss and held_only:
        return None
    if miss:
        def keep(rows):                         # final answers, stored as decode finds them
            if use and nvbinary._same_binary(st_key, ident.path):
                store._put(sorted((pre + w, None if t is None else t.encode("utf-8"))   # B-tree order
                            for w, t in rows))
        res.update(decode(miss, flag, binp, timeout, keep))
    return [res[k] for k in keys]


def words_once(ics, arch, *, exe=None, timeout=None, raw=False) -> list | None:
    """Each word's text (int or 16 LE bytes; any order, duplicates fine) from one --binary call over
    the distinct words, aligned to the input, for a caller that falls back on a whole-cubin pass.
    None after that one call when nvdisasm calls any word illegal or prints no line for one, since
    telling which costs more runs (words bisects and renders again). None too, with no decoder
    started, nothing run cold and no wait for a slot, unless a fork-server decoder already running
    takes the call on a slot free now (render's ready_only), since a start, a cold run or a wait
    costs about what the whole pass does. The store is neither read nor written. A word reads at its
    place in the call, so a PC-relative word names the target it has there, not at offset 0 (words
    rebases those): such a reading is good for is_pc_relative only. ``raw`` answers render's raw
    rows, ``(column, row)``, instead of the texts. Raises Error / Unavailable, as words does."""
    keys = [_pack(x) for x in ics]
    uniq = list(dict.fromkeys(keys))
    if not uniq:
        return []
    nvbinary._refuse_if_off()                    # before path(): a refusal says so, not that the binary is missing
    try:
        got = _attempt(uniq, nvbinary.arch_flag(arch), nvbinary.path(exe), timeout, ready_only=True, raw=raw)
    except admission._NotReady:
        return None
    if not isinstance(got, dict) or len(got) < len(uniq):
        return None
    at = {w: i for i, w in enumerate(uniq)}
    return [got[at[k]] for k in keys]
