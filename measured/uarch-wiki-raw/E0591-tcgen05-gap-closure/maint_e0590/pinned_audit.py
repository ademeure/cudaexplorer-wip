"""pinned_audit.py <sealed record dir> <scratch tc5 dir> <out.json>

Item (6) of the E0590 maintenance list: files the sealed record pins only by sha256 (`*/LARGE_ARTIFACTS.sha256`).
For every pinned entry: does the scratch file still exist, do sha256 and size match the pin, what kind of file is it,
how many README lines cite it (by path relative to its topic dir, or by basename), and its xz-compressed size
(lossless; preset 9e) so we can see which could be committed under the 1,000,000-B rule of the record's sync script.
Read-only on both inputs."""
import hashlib, json, lzma, os, re, sys

REC, TC5, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
readme = open(os.path.join(REC, 'README.md'), encoding='utf-8').read().splitlines()


def kind(p):
    b = os.path.basename(p)
    if b.endswith('_cases.pkl'): return 'inputs (case pickle)'
    if '/raw/' in '/' + p or b.startswith('raw_') or b.endswith('_outs.pkl.z') or b.endswith('_outs.pkl') or b.endswith('_hw.pkl') \
            or b.endswith('.npy'): return 'raw GPU output'
    if b.endswith('.cubin') or b.endswith('.b64'): return 'cubin'
    if '/dis/' in '/' + p or b.endswith('_dis.json'): return 'disassembly'
    if b.endswith('.pkl'): return 'raw GPU output (pickle)'
    if b.startswith('res_') or b.startswith('exp') or b.endswith('_result.json'): return 'result JSON (per-cell data)'
    return 'other'


rows = []
for d in sorted(os.listdir(REC)):
    pin = os.path.join(REC, d, 'LARGE_ARTIFACTS.sha256')
    if not os.path.isfile(pin): continue
    for line in open(pin):
        if line.startswith('#') or not line.strip(): continue
        sha, nbytes, rel = line.split(None, 2); rel = rel.strip(); nbytes = int(nbytes)
        rel_n = rel[2:] if rel.startswith('./') else rel
        src = os.path.join(TC5, d, rel_n)
        r = dict(topic=d, path=rel_n, src=src, pinned_sha256=sha, pinned_bytes=nbytes, kind=kind(rel_n))
        if os.path.isfile(src):
            data = open(src, 'rb').read()
            r['exists'] = True
            r['sha_match'] = hashlib.sha256(data).hexdigest() == sha
            r['size_match'] = len(data) == nbytes
            r['xz_bytes'] = len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
        else:
            r['exists'] = False
        full = f'{d}/{rel_n}'; base = os.path.basename(rel_n)
        r['readme_lines_full_path'] = [i + 1 for i, l in enumerate(readme) if full in l]
        r['readme_lines_basename'] = [i + 1 for i, l in enumerate(readme) if re.search(r'(?<![\w.])' + re.escape(base) + r'(?![\w])', l)]
        rows.append(r)

summ = {}
for r in rows:
    k = r['kind']; s = summ.setdefault(k, dict(n=0, bytes=0, exist=0, sha_ok=0, cited=0, xz_bytes=0, xz_le_1MB=0))
    s['n'] += 1; s['bytes'] += r['pinned_bytes']
    if r.get('exists'): s['exist'] += 1; s['xz_bytes'] += r['xz_bytes']; s['xz_le_1MB'] += r['xz_bytes'] <= 1_000_000
    if r.get('sha_match'): s['sha_ok'] += 1
    if r['readme_lines_full_path'] or r['readme_lines_basename']: s['cited'] += 1
tot = dict(n=len(rows), exist=sum(bool(r.get('exists')) for r in rows), sha_ok=sum(bool(r.get('sha_match')) for r in rows),
           bytes=sum(r['pinned_bytes'] for r in rows), xz_bytes=sum(r.get('xz_bytes', 0) for r in rows))
json.dump(dict(record=os.path.abspath(REC), scratch=os.path.abspath(TC5), total=tot, by_kind=summ, entries=rows), open(OUT, 'w'), indent=1)
print(json.dumps(dict(total=tot, by_kind=summ), indent=1))
