"""Bounded CPU benchmarks for source analysis, artifact publication and ktime.

Use the same --inputs directory in baseline/candidate runs, and select their
packages with PYTHONPATH. Use separate NVDISASM_CACHE_DB files to measure fresh
edits fairly; reuse each file for a second run to measure warm oracle caches.
The first sample includes process/worker startup. Output is JSON Lines, with
content fingerprints where exact cross-revision comparison is meaningful.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source(inputs, sample):
    for n in range(12):
        header = inputs / f'helper{n}.cuh'
        text = (
            f'#pragma once\n#define STEP{n}(x) ((x)*1.01f + 0.2f)\n'
            f'__device__ float h{n}(float x) {{ return STEP{n}(x); }}\n')
        if not header.exists() or header.read_text() != text:
            header.write_text(text)
    text = ''.join(f'#include "helper{n}.cuh"\n' for n in range(12))
    text += ('extern "C" __global__ void k(float *p) { '
             f'float x={sample+1}.0f*p[threadIdx.x]; ')
    text += ''.join(f'x=h{n}(x);' for n in range(12)) + 'p[threadIdx.x]=x; }\n'
    path = inputs / 'k.cu'
    path.write_text(text)
    return path


def source_sample(args, sample):
    from lineinfo_split import pipeline, splitter
    path = source(args.inputs, sample)
    started = time.perf_counter()
    if args.mode == 'source':
        prep = splitter.prepare_tree_split(str(path))
        prepared = time.perf_counter()
        result = splitter.emit_tree_split(prep, disable=set())
        done = time.perf_counter()
        return dict(prepare_ms=(prepared-started)*1000,
                    emit_ms=(done-prepared)*1000, targets=prep.num_targets,
                    sha256=digest([dataclasses.asdict(f) for f in result.files]))
    parts = []
    with pipeline.PhasedBuild(str(path), arch='sm_100a',
                              workdir=str(args.workdir), want_ptx=False) as pb:
        pb.no_phase_a()
        pb.on_parts_view = lambda art: parts.append((time.perf_counter()-started)*1000)
        art = pb.phase_b()
        done = time.perf_counter()
        assert art['compiled'] and art['equivalence']['identical'], art.get('equivalence')
        assert len(parts) == 1, 'no unique early artifact was published'
        return dict(parts_ms=parts[0], verified_ms=(done-started)*1000, verified=True)


def instrument_sample(args, sample):
    from lineinfo_split import nvtools, stages
    from lineinfo_split.ktime import driver
    path = args.inputs / 'instrument.cu'
    path.write_text('extern "C" __global__ void k(const float *a,float *b) {'
                    'float x=a[threadIdx.x];\n#pragma unroll 256\n'
                    f'for(int j=0;j<256;j++) x=x*1.00001f+{sample+1}.12f;'
                    'b[threadIdx.x]=x;}\n')
    compile_start = time.perf_counter()
    if args.mode == 'compile-instrument':
        from lineinfo_split import pipeline
        compile_work = args.workdir / f'compile{sample}'
        with pipeline.PhasedBuild(str(path), arch='sm_100a',
                                  workdir=str(compile_work), want_ptx=False) as pb:
            pb.no_phase_a()
            artifact = pb.phase_b()
        assert artifact['compiled'] and artifact['equivalence']['identical']
        cubin = compile_work / path.stem / 'split.cubin'
    else:
        cubin = args.inputs / f'k{sample}.cubin'
        compiled = nvtools.compile_cubin(str(path), str(cubin), arch='sm_100a')
        assert compiled.returncode == 0, compiled.stderr
    compile_ms = (time.perf_counter()-compile_start)*1000
    stages.reset('instrument')
    started = time.perf_counter()
    build = driver.build_instrumented(
        cubin.read_bytes(), 'k', arch='sm_100a', grid=(1, 1, 1), block=(32, 1, 1),
        workdir=str(args.workdir / f'sample{sample}'), keep_work=True, quick=True)
    elapsed = (time.perf_counter()-started)*1000
    return dict(elapsed_ms=elapsed, compile_ms=compile_ms,
                compile_instrument_ms=compile_ms+elapsed, shards=len(build.shards),
                sha256=[hashlib.sha256(s.cubin).hexdigest()
                        for s in [*build.shards, build.duration_shard]],
                stages=stages.compact(stages.collect()))


def merge_sample(args, sample):
    from lineinfo_split.ktime import merge
    warps, anchors, points = args.warps, args.anchors, args.points
    shards = []
    for s in range(3):
        pids = list(range(anchors)) + list(range(1000+s*points, 1000+(s+1)*points))
        shards.append(dict(shard=s, entry_slot=0,
                           slot_of_pid=dict(zip(pids, range(len(pids)))),
                           warps=[dict(smid=w % 80, exit_id=1, flags=0, warp=w,
                                       clocks=[100+int(i*32*(1+s*.01))+w
                                               for i in range(len(pids))])
                                  for w in range(warps)]))
    started = time.perf_counter()
    doc = merge.merge_shards(shards)
    elapsed = (time.perf_counter()-started)*1000
    return dict(elapsed_ms=elapsed, warps=warps, anchors=anchors,
                points_per_shard=points, sha256=digest(doc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['source', 'compile', 'instrument',
                                        'compile-instrument', 'merge'])
    parser.add_argument('--workdir', type=Path, required=True, help='new output directory')
    parser.add_argument('--inputs', type=Path, required=True, help='benchmark-owned input directory')
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--warps', type=int, default=256)
    parser.add_argument('--anchors', type=int, default=32)
    parser.add_argument('--points', type=int, default=128)
    args = parser.parse_args()
    if not all(0 < n <= 4096 for n in (args.repeats, args.warps, args.anchors, args.points)):
        parser.error('benchmark dimensions must be in 1..4096')
    if args.anchors >= 1000:
        parser.error('anchors must be below the synthetic point id range (1000)')
    args.workdir.mkdir(parents=True, exist_ok=False)
    args.inputs.mkdir(parents=True, exist_ok=True)
    run = {'source': source_sample, 'compile': source_sample,
           'instrument': instrument_sample, 'compile-instrument': instrument_sample,
           'merge': merge_sample}[args.mode]
    for sample in range(args.repeats):
        print(json.dumps(dict(mode=args.mode, sample=sample, **run(args, sample))), flush=True)


if __name__ == '__main__':
    main()
