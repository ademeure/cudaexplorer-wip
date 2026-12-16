"""sync_record.py : copy scratchpad tc5 work into a record (default E0591). Files > LIMIT bytes (or *.pkl / *.npy) are not copied; their
sha256 + size + scratch path go into <dir>/LARGE_ARTIFACTS.sha256 (protocol rule 4: larger artifacts get a sha256 + path)."""
import os, shutil, hashlib, sys
SP = '<scratch>/tc5'
REC = os.environ.get('REC', '<records>/wiki/experiments/E0591-tcgen05-gap-closure')
LIMIT = 1_000_000
SKIP_DIRS = {'__pycache__'}
SKIP_FILES = {'gpu_budget_s'}
def sync(src, dst):
    large = []
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(root, src)
        for f in files:
            p = os.path.join(root, f); sz = os.path.getsize(p)
            if (sz > LIMIT and not (f.endswith('.compact.json') and sz < 3_000_000)) or f.endswith(('.pkl', '.npy', '.pkl.z')) or (f.endswith(('.cubin', '.b64')) and sz > 100_000):
                large.append((hashlib.sha256(open(p, 'rb').read()).hexdigest(), sz, os.path.join(rel, f)))
                continue
            q = os.path.join(dst, rel, f); os.makedirs(os.path.dirname(q), exist_ok=True)
            if not os.path.exists(q) or os.path.getmtime(q) < os.path.getmtime(p) or os.path.getsize(q) != sz: shutil.copy2(p, q)
    if large:
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(dst, 'LARGE_ARTIFACTS.sha256'), 'w') as fh:
            fh.write(f'# not committed (> {LIMIT} B or pickle/npy); sha256  bytes  path (relative to scratch {src})\n')
            for h, sz, p in sorted(large, key=lambda x: x[2]): fh.write(f'{h}  {sz}  {p}\n')
    return len(large)
for d in sys.argv[1:]:
    n = sync(os.path.join(SP, d), os.path.join(REC, d))
    print(d, 'large-excluded', n)
