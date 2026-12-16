"""Exact pattern fills on the device, without materializing the buffer on the CPU. Only immutable
CPU tiles and their full-buffer digests are cached (32 entries of at most 1 MiB, nothing on the
GPU), keyed by the recipe, so the warm process hashes a recipe once; every apply rewrites the
destination. Beside them the process may keep one 64 MiB pinned host buffer: the device mix route's
first cold Run that reads back pins it, unless pinning fails (:func:`_read_back`).

Four routes: a fast random fill (randn, randbytes) rotates a tile with a Triton kernel, a word fill
(zero, constant, bits) writes its one repeated word with ``fill_``, a wrapped index (seq or linspace
with ``wrap``) copies its period over the buffer, and ``offsets`` is computed in exact int64
arithmetic. Each way the echoed digest is the digest of the recipe's own expansion, streamed by the
generator ``expand`` uses, and checked against the caller's, and the tile, word or period a route
writes is that stream's own first bytes. The word, period and offsets routes then read back the
buffer's first and last elements.

A mix fill (:func:`apply_mix_seed`) shares the digest memo: its bytes are regenerated on the host
each Run and copied up, or made on the device by a precompiled kernel for a large randbytes
recipe. The Run that finds the memo cold hashes the very bytes it copies, or reads back from the
device; a later Run trusts the generator to be deterministic and hashes nothing. Then its end
elements are read back.

The routes, the memo and the worker's seed caches (kernelbox._run_buffers) assume the generator
(kerneltools seed_patterns and seed_mix) is fixed for the life of the process: the token taken when
this module loads (``_PROVEN``) must still hold. Once it does not (a reload, a patch, a new
``__code__``, a changed default or closure, another C fill, a constant or table changed, in place
too), every route and cache declines and each recipe takes the general path, which expands it,
hashes the bytes it writes and echoes that digest. Code below those two modules, numpy itself
among it, is assumed fixed (seed_patterns.GeneratorToken says where the token's view ends)."""
from collections import OrderedDict
import contextlib
import json
import logging
import threading
import time
from typing import NamedTuple

from rsi_core import digest as _digest

from kerneltools import seed_patterns as sp

_MIN_BYTES = 1 << 20
_MAX_TILE_BYTES = 1 << 20
# Patterns whose expansion is one word repeated over every byte: an element for zero and constant,
# and bits' 32-bit word whatever the elem.
WORD_PATTERNS = sp.UNIFORM_PATTERNS + ("bits",)
_BITS_WORD_BYTES = 4

def _watch_the_generator():
    """``(the generator token, None)``, or ``(None, why)`` when the token refuses the generator:
    it watches only arrays of a plain built-in number type and refuses any other when it is taken
    (seed_patterns.GeneratorToken). A refused generator does not fail any Run: it turns every
    route and seed cache off for the process, and each recipe takes the general
    path. A changed generator turns them off only while it differs (:func:`generator_fixed`)."""
    try:
        return sp.generator_token(), None
    except ValueError as e:
        return None, str(e)


# The generator every route and seed cache is proven against, taken when this module loads. Taking
# it leaves seed_mix's C fill unloaded: the first mix fill loads it, and the token takes that fill.
_PROVEN, _UNWATCHED = _watch_the_generator()
_log = logging.getLogger(__name__)
_change_logged = False                          # the warning below, once per process


def generator_fixed() -> bool:
    """Is the generator still the one this process loaded (``_PROVEN``)? Every device route and
    seed cache asks before it serves a recipe and declines when it is not, so the recipe takes the
    general path, which hashes the bytes it writes: no route or cache serves bytes made by a
    generator other than the one it was proven against. The answer
    is not latched, so once the token holds again they serve again. The first time it is not, a
    warning is logged, once per process, since every Run while it differs is slower and its reply
    does not say so. A generator the token refused when this
    module loaded (``_UNWATCHED`` says why) is never fixed, and that warning says why."""
    global _change_logged
    if _PROVEN is not None and _PROVEN.holds():
        return True
    if not _change_logged:
        _change_logged = True
        if _PROVEN is None:
            _log.warning("the seed generator (kerneltools seed_patterns and seed_mix) cannot be "
                         "watched in this process (%s): every device seed route and seed cache is "
                         "off for the process, and each recipe is expanded and hashed in full",
                         _UNWATCHED)
        else:
            _log.warning("the seed generator (kerneltools seed_patterns and seed_mix) changed "
                         "since this process loaded it: every device seed route and seed cache is "
                         "off while the generator differs from the one this process loaded, and "
                         "each recipe is expanded and hashed in full")
    return False


class _Prepared(NamedTuple):
    head: bytes      # the expansion's first bytes: the word or tile a route repeats
    tail: bytes      # the expansion's last element
    digest: str      # the whole expansion's digest, in the recipe's algorithm


def _head_bytes(args, label) -> int:
    """How many of the expansion's first bytes a route repeats: a word pattern's word, a wrapped
    index's period, a fast fill's tile, else one element. A ``fast`` or ``wrap`` the pattern does
    not take is refused first, as ``expand`` refuses it and in its words under ``label`` (a zero
    or constant tile once reached the word route as a 64 KiB "word")."""
    eb = sp.ELEM_BYTES[args["elem"]]
    tile = sp.check_fast(args["pattern"], args["fast"], label)
    period = sp.wrap_period(args["pattern"], args["wrap"], label)
    if args["pattern"] == "bits":
        return _BITS_WORD_BYTES
    if period is not None:
        return period * eb
    if tile is not None and tile != sp.FAST_MIX:
        return max(1, tile // eb) * eb
    return eb


def _checked_args(spec, *, nbytes, label) -> dict:
    """The recipe's ``pattern_bytes`` arguments, refused as ``expand`` refuses the recipe and in its
    order: the digest's algorithm, then the recipe itself (recipe_args: its keys, count and elem),
    then a ``fast`` or ``wrap`` the pattern does not take. A route calls it only for a pattern it
    serves, which is the route's first check, so a seed with an unknown pattern or none (a file or
    inline seed) takes the general path and refuses or runs there in its own words,
    and pattern_bytes' other first checks (``sp.pattern_head``: the elem,
    the pattern, the count) cannot refuse what recipe_args passed. Every route calls it before any
    cache lookup or byte, so a recipe with two faults is refused for the one ``expand`` names
    (a mix recipe with a negative std and an md5 digest was refused for its
    std, since the route generated its bytes before it parsed the digest)."""
    sp.digest_alg(spec, label=label)
    args = sp.recipe_args(spec, nbytes=nbytes, label=label)
    sp.check_fast(args["pattern"], args["fast"], label)
    sp.wrap_period(args["pattern"], args["wrap"], label)
    return args


class _DigestMemo:
    """The last ``size`` recipes' :class:`_Prepared`, keyed by ``(recipe JSON, bytes, proven
    token)``. A route fills it only while the generator holds (:func:`generator_fixed`), and the
    token in the key keeps its entries from a process that takes the token again (a test that
    patches the generator). A refusal is never kept, so each is worded under the label of the
    buffer that asked."""

    def __init__(self, size=32):
        self._lock = threading.Lock()
        self._entries = OrderedDict()            # key -> _Prepared, the least recently used first
        self.size, self.hits, self.misses = size, 0, 0

    def __len__(self):
        return len(self._entries)

    def get(self, key):
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                self.misses += 1
            else:
                self.hits += 1
                self._entries.move_to_end(key)
            return hit

    def put(self, key, prepared) -> None:
        with self._lock:
            self._entries[key] = prepared
            self._entries.move_to_end(key)
            while len(self._entries) > self.size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = 0


_MEMO = _DigestMemo()


def _memo_key(recipe_json, nbytes):
    return recipe_json, nbytes, _PROVEN


def _hash_expansion(spec, chunks, *, nbytes, eb, head_bytes, label) -> _Prepared:
    """Hash ``chunks``, the recipe's expansion, with the recipe's algorithm and check the digest
    against the caller's, as ``expand`` does: never trust a supplied digest or one derived from a
    tile. The head (``head_bytes``) and the last element (``eb`` bytes) are those chunks' own."""
    digest = _digest.hasher(sp.digest_alg(spec, label=label))
    head, tail, size = b"", b"", 0
    for chunk in chunks:
        digest.update(chunk)
        if len(head) < head_bytes:
            head += chunk[:head_bytes - len(head)]
        tail = (tail + chunk[-eb:])[-eb:]
        size += len(chunk)
    if size != nbytes:
        raise ValueError(f"{label}: pattern expands to {size} bytes, the buffer needs exactly "
                         f"{nbytes}")
    got = digest.digest()
    sp.check_digest(spec, got, label=label)
    return _Prepared(head, tail, got)


def _prepared(recipe_json, nbytes, *, label, profile) -> _Prepared:
    """The recipe's head, tail and digest: the memo's, else the expansion streamed by the generator
    ``expand`` uses and hashed, refused in ``expand``'s words under ``label``."""
    from ._session_bench import _timed
    with _timed(profile, "resolve_s"):
        key = _memo_key(recipe_json, nbytes)
        hit = _MEMO.get(key)
        if hit is not None:
            return hit
        spec = json.loads(recipe_json)
        args = sp.recipe_args(spec, nbytes=nbytes, label=label)
        prepared = _hash_expansion(spec, sp.iter_pattern_bytes(**args), nbytes=nbytes,
                                   eb=sp.ELEM_BYTES[args["elem"]],
                                   head_bytes=_head_bytes(args, label), label=label)
        _MEMO.put(key, prepared)
        return prepared


def _exact_json(spec):
    """The recipe's JSON, which keys the memo, or None when it holds a NaN (JSON spells every NaN
    payload alike), a round trip through it gives another recipe (a tuple) or it is not JSON (a
    numpy scalar): such a recipe takes the general path, since the memo would describe another
    one. (The word route keeps a NaN constant whose word the JSON spelling names exactly:
    :func:`_word_recipe`.)"""
    try:
        text = json.dumps(spec, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return text if json.loads(text) == spec else None


def _word_dtype(torch, eb):
    # Integer views keep NaNs, signed zero, bf16 and random bytes.
    return {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[eb]


def _check_ends(torch, flat, want: bytes, *, label, what, profile):
    """The kernel must see the bytes the digest names: read back the first and last
    ``len(want) // 2`` bytes of ``flat`` (the buffer as uint8), which must be ``want``."""
    from ._session_bench import _timed
    with _timed(profile, "end_check_s"):
        ends = _ends(flat, len(want) // 2)
    if ends != want:
        raise RuntimeError(f"{label}: the device fill wrote {ends.hex()} at the buffer's ends, where "
                           f"the expansion has {want.hex()} ({what}); refusing to run on it")


def _ends(flat, n) -> bytes:
    """``flat``'s first and last ``n`` bytes, read back as two copies, which launch no kernel. A
    ``torch.cat`` of the two launches one, which its first use in a process can compile."""
    return flat[:n].cpu().numpy().tobytes() + flat[-n:].cpu().numpy().tobytes()


def apply_fast_seed(torch, view, spec, *, label, profile, fixed=None):
    """A seed echo if applied, else None for the general path, which every recipe takes while the
    generator differs from the one this process loaded (``fixed``: :func:`generator_fixed`'s
    answer, when the caller has it)."""
    if "fill" in spec:
        return None  # a fill form wins over a pattern (_run_buffers._seed_raw_bytes)
    if not (generator_fixed() if fixed is None else fixed):
        return None
    if spec.get("pattern") in WORD_PATTERNS:
        return _apply_word_seed(torch, view, spec, label=label, profile=profile)
    if spec.get("pattern") in sp.WRAP_PATTERNS and spec.get("wrap") is not None:
        return _apply_period_seed(torch, view, spec, label=label, profile=profile)
    if spec.get("pattern") == "offsets":
        return _apply_offsets_seed(torch, view, spec, label=label, profile=profile)
    if (spec.get("pattern") not in ("randn", "randbytes")
            or view.device.type != "cuda" or not view.is_contiguous()):
        return None
    nbytes = view.numel() * view.element_size()
    # Validate the recipe as expand does, before any cache lookup.
    args = _checked_args(spec, nbytes=nbytes, label=label)
    tile_bytes = sp.check_fast(args["pattern"], args["fast"], label)
    if tile_bytes == sp.FAST_MIX:
        return None  # mix fills write host bytes at memory speed
    if (tile_bytes is None or nbytes < _MIN_BYTES or tile_bytes >= nbytes
            or tile_bytes > _MAX_TILE_BYTES):
        return None
    recipe_json = _exact_json(spec)
    if recipe_json is None:
        return None
    try:
        from ._seed_tile_kernel import fill_tile, get_kernel
        get_kernel()
    except ImportError:
        return None  # Triton is optional locally
    from ._session_bench import _timed
    p = _prepared(recipe_json, nbytes, label=label, profile=profile)
    tile = p.head
    eb = sp.ELEM_BYTES[args["elem"]]
    dtype = _word_dtype(torch, eb)
    with _timed(profile, "host_stage_s"):
        host_tile = torch.frombuffer(bytearray(tile), dtype=dtype)
    with _timed(profile, "to_device_call_s"):
        device_tile = host_tile.to(view.device)
    with _timed(profile, "write_call_s"):
        with torch.cuda.device(view.device):
            fill_tile(view.view(dtype).reshape(-1), device_tile,
                      nbytes // eb, len(tile) // eb, sp.FAST_STRIDE)
    profile.update(path="device_tile", tile_bytes=len(tile))
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


def _word_recipe(spec, *, nbytes, label):
    """``(args, recipe JSON)`` of a zero, constant or bits recipe the word route can write over
    ``nbytes`` bytes, or None for the general path: a buffer under 1 MiB, which that path fills as
    fast, a bits buffer whose bytes end inside a word, or a word JSON cannot carry."""
    if nbytes < _MIN_BYTES:
        return None
    # Validate the recipe as expand does, before any cache lookup.
    args = _checked_args(spec, nbytes=nbytes, label=label)
    eb = sp.ELEM_BYTES[args["elem"]]
    wb = _head_bytes(args, label)
    if nbytes % wb:
        return None                               # bits' last word is cut short
    try:
        recipe_json = json.dumps(spec, sort_keys=True)
    except TypeError:
        return None                               # not JSON (a numpy scalar): the general path
    # The memo is keyed by the recipe's JSON, which spells every NaN alike, so the recipe must
    # name the same word after a round trip through it. These calls
    # also refuse what the general path refuses (fill params, a float bits value), in its words.
    one = dict(count=max(1, wb // eb), fast=None)
    if (sp.pattern_bytes(**dict(args, **one)) != sp.pattern_bytes(
            **dict(sp.recipe_args(json.loads(recipe_json), nbytes=nbytes, label=label), **one))):
        return None                               # a NaN's sign or payload: the general path
    return args, recipe_json


def word_seed_echo(spec, *, nbytes, label):
    """The echo a zero, constant or bits recipe gets on the word route, from the digest memo, or
    None when that route cannot write it over ``nbytes`` bytes or the generator changed. For a
    caller that writes the buffer later through :func:`apply_fast_seed` (the profile's run_cubin):
    nothing is expanded here."""
    if "fill" in spec or spec.get("pattern") not in WORD_PATTERNS or not generator_fixed():
        return None
    got = _word_recipe(spec, nbytes=nbytes, label=label)
    if got is None:
        return None
    p = _prepared(got[1], nbytes, label=label, profile=None)
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


def _apply_word_seed(torch, view, spec, *, label, profile):
    """Fill ``view`` with a zero, constant or bits recipe's repeated word -> its echo, or None for
    the general path (see :func:`_word_recipe`, or a view no word view fits)."""
    if not view.is_contiguous():
        return None
    nbytes = view.numel() * view.element_size()
    got = _word_recipe(spec, nbytes=nbytes, label=label)
    if got is None:
        return None
    args, recipe_json = got
    wb = _head_bytes(args, label)
    try:
        words = view.reshape(-1).view(torch.uint8).view(_word_dtype(torch, wb))
    except RuntimeError:
        return None                               # misaligned for this word: the general path
    p = _prepared(recipe_json, nbytes, label=label, profile=profile)
    word = p.head
    from ._session_bench import _timed
    signed = wb > 1                               # the uint8 view takes the byte as it is
    with _timed(profile, "write_call_s"):
        words.fill_(int.from_bytes(word, "little", signed=signed))
    _check_ends(torch, words.view(torch.uint8), word * 2, label=label,
                what=f"its {args['pattern']} word twice", profile=profile)
    profile.update(path="device_uniform", tile_bytes=wb)
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


def _apply_period_seed(torch, view, spec, *, label, profile):
    """Fill ``view`` with a wrapped seq or linspace recipe, which repeats its first period exactly
    (no rotation). That period, the expansion's own first bytes, is copied to the device and then
    doubled in place with byte copies until the buffer is full: the bytes copied so far are always
    whole periods, so the last copy ends with the partial period the expansion ends with. -> its
    echo, or None for the general path (a buffer under 1 MiB, a period over 1 MiB or as long as the
    buffer, or a recipe JSON cannot carry)."""
    if not view.is_contiguous():
        return None
    nbytes = view.numel() * view.element_size()
    if nbytes < _MIN_BYTES:
        return None
    # Validate the recipe as expand does, before any cache lookup.
    args = _checked_args(spec, nbytes=nbytes, label=label)
    period = sp.wrap_period(args["pattern"], args["wrap"], label)
    eb = sp.ELEM_BYTES[args["elem"]]
    if period >= args["count"] or period * eb > _MAX_TILE_BYTES:
        return None
    recipe_json = _exact_json(spec)
    if recipe_json is None:
        return None
    p = _prepared(recipe_json, nbytes, label=label, profile=profile)
    from ._session_bench import _timed
    flat = view.reshape(-1).view(torch.uint8)
    with _timed(profile, "host_stage_s"):
        host_tile = torch.frombuffer(bytearray(p.head), dtype=torch.uint8)
    with _timed(profile, "to_device_call_s"):
        flat[:len(p.head)].copy_(host_tile)
    with _timed(profile, "write_call_s"):
        done = len(p.head)
        while done < nbytes:
            n = min(done, nbytes - done)
            flat[done:done + n].copy_(flat[:n])
            done += n
    _check_ends(torch, flat, p.head[:eb] + p.tail, label=label,
                what=f"its first and last {args['pattern']} elements", profile=profile)
    profile.update(path="device_period", tile_bytes=len(p.head))
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


# offsets elements computed per device chunk: two int64 temporaries of 32 MiB each
_OFFSETS_CHUNK_ELEMS = 1 << 22


def _apply_offsets_seed(torch, view, spec, *, label, profile):
    """Fill ``view`` with an offsets recipe computed on the device. The expansion is
    ``i * q + min(i, r)`` for ``i`` in ``[0, count)`` and ``q, r = divmod(total, count - 1)``, in
    int64 (uint64 for u64), narrowed to the elem. Every term and every partial sum is an integer from
    0 to ``total``, so while ``total < 2**63`` this int64 arithmetic is exact, and since ``total``
    fits the elem, each element's bytes are the low bytes of its little-endian int64, which are
    copied as bytes. -> its echo, or None for the general path (a buffer under 1 MiB, a u64 total of
    2**63 or more, a big-endian host, or a recipe JSON cannot carry)."""
    import sys
    if not view.is_contiguous() or sys.byteorder != "little":
        return None
    nbytes = view.numel() * view.element_size()
    if nbytes < _MIN_BYTES:
        return None
    # Validate the recipe as expand does, before any cache lookup.
    args = _checked_args(spec, nbytes=nbytes, label=label)
    total, parts = sp.check_offsets(args["elem"], args["count"], args["params"], label)
    if total >= 1 << 63:
        return None
    recipe_json = _exact_json(spec)
    if recipe_json is None:
        return None
    p = _prepared(recipe_json, nbytes, label=label, profile=profile)
    from ._session_bench import _timed
    count, eb = args["count"], sp.ELEM_BYTES[args["elem"]]
    q, r = divmod(total, parts)
    rows = view.reshape(-1).view(torch.uint8).view(count, eb)
    with _timed(profile, "write_call_s"):
        for lo in range(0, count, _OFFSETS_CHUNK_ELEMS):
            i = torch.arange(lo, min(count, lo + _OFFSETS_CHUNK_ELEMS), dtype=torch.int64,
                             device=view.device)
            low = i.clamp(max=r)
            i.mul_(q).add_(low)
            rows[lo:lo + len(i)].copy_(i.view(torch.uint8).view(-1, 8)[:, :eb])
            del i, low
    _check_ends(torch, rows.view(-1), p.head[:eb] + p.tail, label=label,
                what="its first and last offsets", profile=profile)
    profile.update(path="device_offsets", tile_bytes=0)
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


def apply_mix_seed(torch, view, spec, *, label, profile, fixed=None):
    """A mix recipe (``"fast": "mix"``: randn, rand, randbytes) regenerated each Run by the
    generator ``expand`` uses (its threaded C loop when loaded) and copied to the device (the rule:
    hash once per recipe, regenerate each Run). The Run that finds the digest memo cold hashes the
    very bytes it copies and checks them against the caller's digest, as ``expand`` does, so the
    echoed digest names the bytes the kernel sees. A later Run regenerates with the same generator
    (:func:`generator_fixed`), which is deterministic (kerneltools tests/test_seed_mix.py: one
    thread or eight, whole or in chunks, C or numpy), and echoes the memo's digest without hashing
    again. Either way the buffer's first and last elements are read back and must be the
    expansion's. Once KernelBox's start turned the device route on (:func:`prewarm_device_mix`), a
    large randbytes recipe is made on the device instead (:func:`_device_mix`): a cold Run hashes
    the bytes it reads back from the buffer, and a warm Run reads back the ends. -> its echo, or
    None for the general path (not a mix recipe, a buffer under 1 MiB, a non-contiguous view, a
    recipe JSON cannot carry, or a changed generator: ``fixed`` as in :func:`apply_fast_seed`).

    A mix recipe is a mix pattern with ``"fast": "mix"``, as every route serves only its own
    patterns: a file or inline seed carrying ``"fast": "mix"`` was read as a recipe here and
    refused, where the general path writes it, and an unknown pattern takes
    the general path's words the same way."""
    if ("fill" in spec or spec.get("pattern") not in sp.MIX_PATTERNS
            or spec.get("fast") != sp.FAST_MIX or not view.is_contiguous()):
        return None
    if not (generator_fixed() if fixed is None else fixed):
        return None
    nbytes = view.numel() * view.element_size()
    if nbytes < _MIN_BYTES:
        return None
    # Validate the recipe as expand does, before any cache lookup.
    args = _checked_args(spec, nbytes=nbytes, label=label)
    recipe_json = _exact_json(spec)
    if recipe_json is None:
        return None
    from ._run_buffers import _host_tensor_over
    from ._session_bench import _timed
    eb = sp.ELEM_BYTES[args["elem"]]
    key = _memo_key(recipe_json, nbytes)
    p = _MEMO.get(key)
    flat = view.reshape(-1).view(torch.uint8)
    disputed = False
    if _device_mix_serves(flat, args):
        made, disputed = _device_mix(torch, flat, spec, args, p, eb=eb, label=label,
                                     profile=profile)
        if made is not None:
            if p is None:
                _MEMO.put(key, made)
            profile.update(path="device_mix")
            return sp.pattern_echo(_digest.recipe_digest(spec), made.digest)
    with _timed(profile, "resolve_s"):
        raw = sp.pattern_bytes(**args)
        if len(raw) != nbytes:
            raise ValueError(f"{label}: pattern expands to {len(raw)} bytes, the buffer needs "
                             f"exactly {nbytes}")
        if p is None:
            p = _hash_expansion(spec, (raw,), nbytes=nbytes, eb=eb,
                                head_bytes=_head_bytes(args, label), label=label)
            _MEMO.put(key, p)
    with _timed(profile, "host_stage_s"):
        host = _host_tensor_over(torch, raw)
    with _timed(profile, "write_call_s"):
        flat.copy_(host)
    del host, raw
    _check_ends(torch, flat, p.head[:eb] + p.tail, label=label,
                what=f"its first and last {args['pattern']} elements", profile=profile)
    if disputed:            # the host's bytes have the caller's digest, and the device's had not
        _route_off("its bytes for a recipe hashed to another digest than the host fill's")
    profile.update(path="host_mix")
    return sp.pattern_echo(_digest.recipe_digest(spec), p.digest)


# The device route's smallest buffer: below it its fixed costs (its uploads, a launch and a wait,
# an ends read-back, emptying torch's allocator) take much of what it saves.
_DEVICE_MIX_MIN_BYTES = 32 << 20
# The self-check's sample: ~340 segments, with both A signs, reads into each pool's extension and a
# last segment the count cuts short (the tests check each).
_SELF_CHECK_SAMPLE = {"count": (16 << 20) + 4099, "seed": 0x5EED, "salt": 3}
_FILL_BLOCK = 256                           # the kernel's threads per segment
_READ_BACK_CHUNK = 64 << 20                 # bytes per copy when a cold Run hashes the buffer
# The cold Run's read-back buffer: _READ_BACK_CHUNK bytes of pinned host memory, taken by the
# process's first cold Run that reads back and kept until the process ends, because on a rented
# B200 a pinned read-back of a 2 GiB buffer ran at 43.6 to 55.2 GB/s (run 2c) where a pageable
# one ran at 1.8 GB/s (run 2b). It holds {"buf": the tensor} once taken, or {"failed": why} when
# pinning failed, which is tried once. One read-back uses it at a time (_PINNED_LOCK).
_PINNED: dict = {}
_PINNED_LOCK = threading.Lock()
# {"ok": whether the route is on; once the kernel is loaded, "fn" the kernel, "ctx" its CUDA
# context and "device" its GPU}, set by prewarm_device_mix at KernelBox's start
_DEVICE_MIX: dict = {}
_PREWARM_LOCK = threading.Lock()            # one prewarm per process, even from two threads


class _OtherContext(RuntimeError):
    """The Run's thread holds another CUDA context than the one the kernel was loaded in."""


def prewarm_device_mix(torch) -> str:
    """Load the device fill's kernel on torch's current GPU and check its bytes for a sample
    against the host fill's, once, at KernelBox's start (``LocalGPU.prewarm``) and never inside a
    Run -> "on", or "off: <why>". Until it passes every randbytes fill takes the host fill, and
    after a failure every one does for the life of the process. The kernel is the generated
    ``seed_mix_fill.fatbin`` (:mod:`kernelbox._fatbins`), machine code with no PTX, so no
    driver compiles it here. The check allocates about 20 MiB on the GPU and gives it back.

    Only a process's first call loads and checks. A later one changes nothing and says whether
    the route is on (a second load swapped the kernel and its GPU under a route
    that was on, and turned on again a route that a Run had turned off for good)."""
    with _PREWARM_LOCK:
        if "ok" in _DEVICE_MIX:
            return "on" if _DEVICE_MIX["ok"] else "off: turned off earlier in this process"
        try:
            fn, ctx, device = _load_kernel(torch)
            _DEVICE_MIX.update(fn=fn, ctx=ctx, device=device.index)
            ok = _self_check(torch, device)
            why = "its bytes for the sample are not the host fill's"
        except Exception as exc:  # noqa: BLE001 — the host fill is the fallback
            ok, why = False, f"{type(exc).__name__}: {exc}"[:300]
        with contextlib.suppress(Exception):              # best effort
            torch.cuda.empty_cache()
        if not ok:
            _route_off(why)
            return f"off: {why}"
        _DEVICE_MIX["ok"] = True
        return "on"


def _load_kernel(torch):
    """The kernel, loaded from the generated fatbin into this thread's CUDA context, which is bound
    first (vmm.ensure_context) -> (it, that context, torch's current GPU)."""
    from cuda.bindings import driver as cu
    from . import _fatbins, vmm
    vmm.ensure_context()
    with open(_fatbins.paths("seed_mix_fill")[1], "rb") as fh:
        image = fh.read()
    err, module = cu.cuModuleLoadData(image)
    vmm._check(err, "cuModuleLoadData(seed_mix_fill.fatbin)")
    err, fn = cu.cuModuleGetFunction(module, b"seed_mix_fill")
    vmm._check(err, "cuModuleGetFunction(seed_mix_fill)")
    err, ctx = cu.cuCtxGetCurrent()
    vmm._check(err, "cuCtxGetCurrent")
    return fn, int(ctx), torch.device("cuda", torch.cuda.current_device())


def _device_mix_serves(flat, args) -> bool:
    """Is the device route on for this recipe: randbytes of ``_DEVICE_MIX_MIN_BYTES`` or more in a
    buffer on the GPU whose self-check passed at KernelBox's start? Only a recipe the host fill
    would make takes it, u8 with no fill params: the kernel reads count, seed and salt alone, so
    any other goes to the host fill, which refuses it in its own words."""
    return (args["pattern"] == "randbytes" and args["elem"] == "u8" and not args.get("params")
            and flat.device.type == "cuda"
            and flat.numel() >= _DEVICE_MIX_MIN_BYTES and _DEVICE_MIX.get("ok") is True
            and flat.device.index == _DEVICE_MIX["device"])


def _device_mix(torch, flat, spec, args, p, *, eb, label, profile):
    """Make a randbytes recipe in ``flat`` (the buffer as uint8) on its device -> (its memo entry,
    False), or (None, ``disputed``) for the host fill. A warm Run (``p``, the memo's entry) reads
    back the buffer's ends, which must be the expansion's. A cold Run (``p`` None) reads back the
    whole buffer and hashes exactly those bytes against the caller's digest, if it sent one, as
    the host fill hashes its own; when they differ, ``disputed`` leaves the verdict to the host
    fill. A failed fill or other end bytes turn the route off for the process; running out of
    memory does not. Its GPU allocations go back to the driver at once, while the pinned host
    buffer a cold Run reads back through stays with the process (:func:`_read_back`)."""
    from ._run_launch import _out_of_memory
    from ._session_bench import _timed
    made, disputed, why = None, False, "its fill wrote other bytes at the buffer's ends"
    try:
        _fill_randbytes(torch, flat, args["count"], seed=args["seed"], salt=args["salt"],
                        profile=profile)
        if p is not None:
            with _timed(profile, "end_check_s"):
                made = p if _ends(flat, eb) == p.head[:eb] + p.tail else None
        else:
            try:
                with _timed(profile, "hash_s"):
                    made = _hash_expansion(spec, _read_back(torch, flat, profile),
                                           nbytes=flat.numel(), eb=eb,
                                           head_bytes=_head_bytes(args, label), label=label)
            except ValueError:
                disputed = True
    except Exception as exc:              # noqa: BLE001 — the host fill is the fallback
        stays = _out_of_memory(exc) or isinstance(exc, _OtherContext)
        why = None if stays else f"{type(exc).__name__}: {exc}"[:300]
    with contextlib.suppress(Exception):              # best effort
        torch.cuda.empty_cache()
    if made is None and not disputed and why is not None:
        _route_off(why)
    return made, disputed


def _route_off(why) -> None:
    _DEVICE_MIX["ok"] = False
    _log.warning("the device randbytes mix fill is off for this process, so each randbytes mix "
                 "fill is made on the host: %s", why)


def _fill_randbytes(torch, flat, count, *, seed, salt, profile) -> None:
    """The device fill of ``count`` bytes, over MIX_DIRECT_MAX: the host fill's pools (2,686,984
    bytes) and segment rows uploaded, then one launch of the kernel on torch's stream, one block
    per segment, and a wait for it (``write_call_s``)."""
    import ctypes
    from cuda.bindings import driver as cu
    from . import vmm
    from ._session_bench import _timed
    with _timed(profile, "resolve_s"):
        a, b, c, rows = sp.mix_randbytes_parts(count, seed=seed, salt=salt)
    with _timed(profile, "to_device_call_s"):
        pools, on_device = _upload_parts(torch, (a, b, c), rows, flat.device)
    vmm.ensure_context()                   # torch binds the thread's context only when it needs it
    err, ctx = cu.cuCtxGetCurrent()
    vmm._check(err, "cuCtxGetCurrent")
    if int(ctx) != _DEVICE_MIX["ctx"]:
        raise _OtherContext("the device fill's kernel was loaded in another CUDA context")
    stream = torch.cuda.current_stream(flat.device)
    params = tuple(t.data_ptr() for t in (flat, *pools, on_device)) + (len(rows),)
    with _timed(profile, "write_call_s"):
        vmm._check(cu.cuLaunchKernel(_DEVICE_MIX["fn"], len(rows), 1, 1, _FILL_BLOCK, 1, 1, 0,
                                     stream.cuda_stream, (params, (ctypes.c_uint64,) * 6), 0),
                   "cuLaunchKernel(seed_mix_fill)")
        stream.synchronize()


def _upload_parts(torch, pools, rows, device):
    """The fill's three read-only pools and its rows, copied to ``device``. ``torch.tensor`` copies
    a read-only array without the warning ``torch.frombuffer`` gives, so no ``catch_warnings`` runs
    here: the self-check runs this on the prewarm thread, where swapping the process-wide warnings
    state can swallow every later warning of the process (see
    ``backends.LocalGPU._prewarm_bind_quiet``)."""
    return ([torch.tensor(pool, device=device) for pool in pools],
            torch.from_numpy(rows).to(device))


def _read_back(torch, flat, profile):
    """``flat``'s bytes, copied to the host in chunks of ``_READ_BACK_CHUNK``, the copies' time
    summed in ``read_back_s`` (inside the cold Run's ``hash_s``) and their way, "pinned" or
    "pageable", named in ``read_back``. Each chunk is copied into the process's pinned buffer
    (:func:`_pinned_buffer`) and handed out as a view of it, which the next copy overwrites, so
    the caller must be done with a chunk before it asks for the next one (``_hash_expansion``
    keeps copies of the head and tail). While another read-back holds that buffer, or when it
    could not be pinned, each chunk is a pageable copy of its own, as before: the same bytes
    under the same checks, only slower."""
    if not _PINNED_LOCK.acquire(blocking=False):
        yield from _pageable_chunks(flat, profile)
        return
    try:
        pinned = _pinned_buffer(torch)
        if pinned is None:
            yield from _pageable_chunks(flat, profile)
            return
        host, step = pinned.numpy(), min(_READ_BACK_CHUNK, pinned.numel())
        for k in range(0, flat.numel(), step):
            t0 = time.monotonic()
            n = min(step, flat.numel() - k)
            pinned[:n].copy_(flat[k:k + n])
            _count_read_back(profile, t0, "pinned")
            yield host[:n].data
    finally:
        _PINNED_LOCK.release()


def _pageable_chunks(flat, profile):
    """``flat``'s bytes as :func:`_read_back` gives them, each chunk a pageable copy of its own."""
    for k in range(0, flat.numel(), _READ_BACK_CHUNK):
        t0 = time.monotonic()
        chunk = flat[k:k + _READ_BACK_CHUNK].cpu().numpy()
        _count_read_back(profile, t0, "pageable")
        yield chunk.data


def _count_read_back(profile, t0, way) -> None:
    """Add one copy's time to the profile's ``read_back_s``, and name its way in ``read_back``."""
    if profile is not None:
        profile["read_back_s"] = round(profile.get("read_back_s", 0.0) + time.monotonic() - t0, 4)
        profile["read_back"] = way


def _pinned_buffer(torch):
    """The process's pinned read-back buffer, or None when it could not be pinned. The first call
    pins it, and the process keeps it until it ends. A failure is tried once and logged once, and
    leaves every later read-back on pageable copies. The caller holds ``_PINNED_LOCK``."""
    if not _PINNED:
        try:
            _PINNED["buf"] = torch.empty(_READ_BACK_CHUNK, dtype=torch.uint8, pin_memory=True)
        except Exception as exc:          # noqa: BLE001 — pageable copies are the fallback
            _PINNED["failed"] = f"{type(exc).__name__}: {exc}"[:300]
            _log.warning("a cold Run's read-back could not pin %d bytes of host memory, so this "
                         "process reads back through pageable copies (the same bytes and checks, "
                         "slower): %s", _READ_BACK_CHUNK, _PINNED["failed"])
    return _PINNED.get("buf")


def _self_check(torch, device) -> bool:
    """Does the device fill write the host fill's bytes for the sample?"""
    s = _SELF_CHECK_SAMPLE
    got = torch.empty(s["count"], dtype=torch.uint8, device=device)
    _fill_randbytes(torch, got, profile=None, **s)
    return got.cpu().numpy().tobytes() == sp.pattern_bytes(
        "randbytes", "u8", fast=sp.FAST_MIX, **s)
