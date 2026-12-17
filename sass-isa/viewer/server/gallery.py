"""Read the standalone Corpus Search examples without a GPU, toolkit or index service.

Only the small summary is needed for the architecture selector. Search runs
once per distinct instruction text and expands hits through a compact array
of text IDs in kernel order. Source and word files are independent, seekable
Zstandard frames. An ordinary search never opens the source file.
"""
from __future__ import annotations

from bisect import bisect_right
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

from viewer.server.corpus import CorpusIndex, InvalidGallery
from viewer.server.cache import LRU


def _unpack(path, expected, offset=0, size=-1):
    import zstandard as zstd

    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            blob = stream.read(size)
    except OSError as exc:
        raise InvalidGallery(f"Cannot read {path.name}. Restore the matching search examples.") from exc
    if sha256(blob).hexdigest() != expected:
        raise InvalidGallery(f"{path.name} changed. Restore the matching search examples.")
    try:
        return zstd.ZstdDecompressor().decompress(blob)
    except zstd.ZstdError as exc:
        raise InvalidGallery(f"Cannot unpack {path.name}. Restore the matching search examples.") from exc


class _Records:
    """Keep one compact record per entry. Materialize only the records in use."""

    def __init__(self, index):
        self.index = index

    def __len__(self):
        return self.index.meta["kernels"]

    def __getitem__(self, kid):
        path, name, n, mapped, cuda = self.index.catalog()["records"][kid]
        rec = {"id": kid, "arch": path.split("/")[1], "cubin": path, "function": name,
               "n_sass": n, "p_off": 0, "has_linemap": mapped, "has_srcmap": cuda}
        if cuda:
            rec["src_off"] = 0
        return rec


class _Words:
    def __init__(self, index):
        self.index = index

    def get(self, key, default=None, *, addresses=None):
        table = self.index.catalog()
        kid = table["ids"].get(key)
        if kid is None:
            return default
        codes, labels = self.index.frame("words", kid)
        count = table["records"][kid][2]
        if len(codes) != count * 32:
            raise InvalidGallery("Incomplete example instruction words.")
        if addresses is None:
            addresses = range(0, count * 16, 16)
        return {"ic": {a: "0x" + codes[2*a:2*a+32] for a in addresses
                       if 0 <= a < count * 16 and not a % 16},
                "labels": {int(a): text for a, text in labels.items()}}

    def select(self, wanted):
        # Read one frame at a time instead of letting the server's cubin
        # worker pool repeatedly inflate the same small group of examples.
        ids = self.index.catalog()["ids"]
        keys = [(path, fn) for path, functions in wanted.items() for fn in functions]
        return {key: self.get(key, addresses=wanted[key[0]][key[1]])["ic"]
                for key in sorted(keys, key=ids.__getitem__)}


# A personal checkout without ripgrep still supports regex search. Isolate
# Python's backtracking regex engine so that every pattern has a deadline.
_LOCAL_REGEX = """
import re, sys
pattern = re.compile(sys.argv[1], re.I if sys.argv[2] == '1' else 0)
for i, line in enumerate(sys.stdin.buffer):
    if pattern.search(line[:-1].decode()):
        print(i)
"""


def _regex_rows(rg, data, query, nocase, shared):
    use_rg = bool(rg and os.path.isfile(rg))
    if use_rg:
        args = [rg, "--no-config", "--no-filename", "--no-heading", "--line-number",
                "--color", "never", "-i" if nocase else "-s", "-e", query, "-"]
    elif shared:
        raise ValueError("install ripgrep for regex searches on a shared viewer")
    else:
        args = [sys.executable, "-IS", "-c", _LOCAL_REGEX, query, "1" if nocase else "0"]
    try:
        result = subprocess.run(args, input=data, capture_output=True, timeout=6)
    except subprocess.TimeoutExpired:
        raise TimeoutError("search timed out, refine the regex") from None
    if result.returncode and not (use_rg and result.returncode == 1):
        error = result.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(error[-1] if error else "invalid regex")
    if use_rg:
        return (int(m[1]) - 1 for m in re.finditer(rb"(?m)^(\d+):", result.stdout))
    return map(int, result.stdout.splitlines())


def _instruction_head(line):
    # A predicate such as @!P0 precedes the opcode and its modifiers.
    return line.split(None, 2)[int(line.startswith(b"@"))]


class _Search:
    def __init__(self, owner):
        import numpy as np

        self.np = np
        self.rg = owner.app.corpus.rg_bin
        self.shared = owner.app.cfg.shared
        records = owner.catalog()["records"]
        self.raw = owner.file("instructions.txt.zst")
        self.ends = np.flatnonzero(np.frombuffer(self.raw, dtype=np.uint8) == 10)
        ids = np.fromstring(owner.file("positions.csv.zst"), sep=",", dtype=np.uint32)
        self.stalls = (ids & 15).astype(np.uint8)
        ids >>= 4
        self.ids = ids
        self.offsets = np.cumsum([0] + [r[2] for r in records], dtype=np.intp)
        if (len(self.ends) != owner.meta["texts"] or self.ends[-1] + 1 != len(self.raw)
                or len(ids) != self.offsets[-1] or ids.max() >= len(self.ends)):
            raise InvalidGallery("Inconsistent search positions.")
        arches = [r[0].split("/")[1] for r in records]
        families = [r[0].partition("/")[0] for r in records]
        self.arches = {a: np.array([v == a for v in arches]) for a in owner.meta["arch_kernels"]}
        self.families = {name: np.array([v == name for v in families]) for name in sorted(set(families))}
        self.cuda = np.array([r[4] for r in records])
        self.masks = LRU(12)
        self._heads = None
        self._heads_lock = threading.Lock()

    def _line(self, n):
        start = self.ends[n-1] + 1 if n else 0
        return self.raw[start:self.ends[n]]

    def text(self, position):
        return self._line(int(self.ids[position])).decode()

    def matches(self, query, nocase):
        np = self.np
        key = (query, nocase)
        mask = self.masks.lookup(key)
        if mask is None:
            mask = np.zeros(len(self.ends), dtype=bool)
            if query == ".*":
                mask[:] = True
            elif re.fullmatch(r"[a-zA-Z0-9_ ]+", query):
                data = self.raw.lower() if nocase else self.raw
                pattern = (query.lower() if nocase else query).encode()
                hits = np.fromiter((m.start() for m in re.finditer(pattern, data)), dtype=np.intp)
                mask[np.searchsorted(self.ends, hits)] = True
            else:
                hits = _regex_rows(self.rg, self.raw, query, nocase, self.shared)
                mask[np.fromiter(hits, dtype=np.intp)] = True
            self.masks.put(key, mask)
        return mask[self.ids]

    def find(self, query, nocase, query_b, arch, ptx, src, keep, stall):
        np = self.np
        match = self.matches(query, nocase)
        if query_b:
            second = self.matches(query_b, nocase)
            if stall:
                for flags, low, high in ((match, *stall[:2]), (second, *stall[2:])):
                    if low is not None:
                        flags &= self.stalls >= low
                    if high is not None:
                        flags &= self.stalls <= high
            match[:-1] &= second[1:]
            match[self.offsets[1:] - 1] = False  # Never pair across a kernel boundary.
        counts = np.add.reduceat(match, self.offsets[:-1], dtype=np.int32)
        if arch:
            if arch not in self.arches:
                counts.fill(0)
            else:
                counts[~self.arches[arch]] = 0
        if ptx == "without":
            counts.fill(0)
        if src != "either":
            counts[self.cuda != (src == "with")] = 0
        if keep is not None:
            excluded = np.ones(len(counts), dtype=bool)
            excluded[list(keep)] = False
            counts[excluded] = 0
        return counts, match

    def _count_heads(self, matched):
        np = self.np
        # The three example searches have far fewer hits than the number
        # of distinct instructions. Read just those lines on a first visit.
        if len(matched) <= 4096:
            counts = {}
            indices, hits = np.unique(matched, return_counts=True)
            for i, n in zip(indices, hits):
                head = _instruction_head(self._line(int(i))).decode()
                counts[head] = counts.get(head, 0) + int(n)
            return counts
        # Broad queries benefit from a reusable vector of head IDs.
        if self._heads is None:
            with self._heads_lock:
                if self._heads is None:
                    names = {}

                    def heads():
                        for line in BytesIO(self.raw):
                            yield names.setdefault(_instruction_head(line), len(names))

                    ids = np.fromiter(heads(), dtype=np.uint32, count=len(self.ends))
                    self._heads = ids, [name.decode() for name in names]
        ids, names = self._heads
        hist = np.bincount(ids[matched])
        return {names[i]: int(hist[i]) for i in np.flatnonzero(hist)}

    def facets(self, counts, mask):
        """Count actual hits, including hits off the page. Pair searches count the first head."""
        np = self.np
        selected = mask & np.repeat(counts > 0, np.diff(self.offsets))
        heads = self._count_heads(self.ids[selected])
        sources = []
        for name, kernels in self.families.items():
            hits = counts[kernels]
            if hits.any():
                sources.append({"val": name, "kernels": int(np.count_nonzero(hits)), "matches": int(hits.sum())})
        sources.sort(key=lambda row: (-row["kernels"], -row["matches"], row["val"]))
        return {"heads": heads, "sources": sources}

    def row(self, kid, counts, mask, examples, pair, context):
        found = {"id": kid, "count": int(counts[kid])}
        if not examples:
            return found
        start, end = map(int, self.offsets[kid:kid+2])
        hits = self.np.flatnonzero(mask[start:end])[:examples].tolist()
        if pair:
            found["pairs"] = [[16*i, self.text(start+i), 16*(i+1), self.text(start+i+1)] for i in hits]
        elif context:
            shown = sorted({j for i in hits for j in range(max(0, i-context), min(end-start, i+context+1))})
            found["example_ctx"] = [[16*i, self.text(start+i), bool(mask[start+i])] for i in shown]
        else:
            found["examples"] = [self.text(start+i) for i in hits]
            found["example_addrs"] = [16*i for i in hits]
        return found


class GalleryIndex(CorpusIndex):
    gallery = True
    supports_search_page = True

    def _load(self):
        if self.app.cfg.public:
            raise ValueError("the personal search library requires a personal viewer")
        self.meta = json.loads((Path(self.root) / "meta.json").read_bytes())
        if self.meta["format"] != "cudaexplorer/gallery@2":
            raise ValueError("unsupported search example format")
        self._catalog = self._search = None
        self._frames = LRU(12)
        self._sources = LRU(8)
        self.kernels = _Records(self)
        self.example_words = _Words(self)
        self.packed = self._ok = True

    def file(self, name):
        return _unpack(Path(self.root) / name, self.meta["files"][name])

    def catalog(self):
        if self._catalog is None:
            with self._lock:
                if self._catalog is None:
                    table = json.loads(self.file("catalog.json.zst"))
                    records = table["records"]
                    paths, names = {}, {}
                    for row in records:
                        row[0] = paths.setdefault(row[0], row[0])
                        row[1] = names.setdefault(row[1], row[1])
                    table["ids"] = {(r[0], r[1]): i for i, r in enumerate(records)}
                    if len(table["ids"]) != len(records) or len(records) != self.meta["kernels"]:
                        raise InvalidGallery("Unexpected search catalog membership.")
                    self._catalog = table
        return self._catalog

    def frame(self, kind, kid):
        frames = self.catalog()[kind]
        first, offset, size, seal = frames[bisect_right(frames, kid, key=lambda row: row[0])-1]
        key = kind, first
        lines = self._frames.lookup(key)
        if lines is None:
            lines = _unpack(Path(self.root) / (kind + ".jsonl.zst"), seal, offset, size).splitlines()
            self._frames.put(key, lines)
        return json.loads(lines[kid - first])

    def filenames(self, arch):
        """Filter on the compact catalog, without constructing every kernel record."""
        suffix = "/" + arch + "/"
        for kid, row in enumerate(self.catalog()["records"]):
            folder, sep, name = row[0].partition(suffix)
            if sep:
                yield kid, folder, name

    def search(self):
        self._ensure()
        if self._search is None:
            with self._lock:
                if self._search is None:
                    self._search = _Search(self)
        return self._search

    def packed_search_page(self, query, nocase, examples, query_b=None, arch=None, limit=100, offset=0,
                           ptx="either", src="either", joined=None, keep=None, context=0, stall=None, facets=False):
        s = self.search()
        counts, mask = s.find(query, nocase, query_b, arch, ptx, src, keep, stall)
        ids = s.np.flatnonzero(counts)
        order = s.np.argsort(-counts[ids], kind="stable")[offset:offset+limit]
        # The common page adapter slices again at offset, as for the packed helper.
        page = [None] * min(offset, len(ids))
        page.extend(s.row(i, counts, mask, examples, query_b, context) for i in ids[order].tolist())
        tally = {a: n for a, selected in s.arches.items() if (n := int(selected[ids].sum()))}
        out = {"total_kernels": len(ids), "total_matches": int(counts.sum()), "arch_tally": tally, "page": page}
        if facets and len(ids):
            out["facets"] = s.facets(counts, mask)
        return out

    def packed_search(self, query, nocase, examples, query_b=None, arch=None):
        s = self.search()
        counts, mask = s.find(query, nocase, query_b, arch, "either", "either", None, None)
        return {"matches": [s.row(i, counts, mask, examples, query_b, 0)
                            for i in s.np.flatnonzero(counts).tolist()]}

    def read_sass(self, rec):
        s = self.search()
        k = rec["id"]
        start, end = map(int, s.offsets[k:k+2])
        return [[i*16, s.text(start+i)] for i in range(end-start)]

    def _source(self, rec):
        kid = rec["id"]
        found = self._sources.lookup(kid)
        if found is None:
            found = self._sources.put(kid, self.frame("sources", kid))
        return found

    def read_ptx(self, rec):
        return self._source(rec)[0]

    def read_linemap(self, rec):
        return {16*i: n for i, n in self._source(rec)[1]} or None

    def read_srcmap(self, rec):
        _, _, path, _, lines = self._source(rec)
        return {16*i: [path, n] for i, n in lines} or None

    def read_srctext(self, rec):
        _, _, path, text, _ = self._source(rec)
        return {path: dict(enumerate(text.splitlines(), 1))} if path else None
