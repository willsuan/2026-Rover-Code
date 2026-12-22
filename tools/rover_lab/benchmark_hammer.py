"""Measure the team ONNX path, checking output equivalence across CPU thread requests.

Isolated process only. Includes resize, padding, color conversion, model,
postprocessing and suppression. Excludes camera, ROS and disk reads.
"""

import argparse
import csv
import json
from pathlib import Path
import platform
import random
import time

import cv2 as cv
import numpy as np

from perception.hammer_onnx import HammerOnnx, MODEL_SHA256
from test_hammer_onnx import MODEL, silhouette


def _validate(key, boxes):
    if key == 'empty':
        if boxes:
            raise ValueError('unexpected proposal on blank frame')
        return
    if not boxes or abs(boxes[0].conf[0]-.851) >= .02:
        raise ValueError('unexpected selected fixture output')
    np.testing.assert_allclose(boxes[0].xyxy[0], [106.4, 73.3, 151.2, 106.1], atol=1.)


def summary(rows):
    wall = np.array([r['wall_ms'] for r in rows])
    cpu = np.array([r['cpu_ms'] for r in rows])
    return dict(count=len(rows), p50_ms=float(np.median(wall)), p95_ms=float(np.quantile(wall, .95)),
                p99_ms=float(np.quantile(wall, .99)), max_ms=float(wall.max()),
                mean_cpu_ms=float(cpu.mean()), cpu_per_wall=float(cpu.sum()/wall.sum()))


def bench(out, blocks=5, per_block=20, seed=4091):
    if blocks < 1 or per_block < 2 or per_block % 2:
        raise ValueError('expected positive blocks and an even block size')
    out.mkdir(exist_ok=False, parents=True)
    data = {'selected': silhouette(), 'empty': np.full((720, 1280, 3), 114, np.uint8)}
    warm = 4
    rng = random.Random(seed)
    rows, setups = [], []
    threads = [1, 2, 4]
    for block in range(blocks):
        order = threads.copy()
        rng.shuffle(order)
        frames = ['selected', 'empty'] * (per_block//2)
        rng.shuffle(frames)
        for n in order:
            cv.setNumThreads(n)
            start = time.perf_counter_ns()
            net = HammerOnnx(MODEL)
            load_ms = (time.perf_counter_ns()-start)/1e6
            for i, key in enumerate(['empty', 'selected']*(warm//2) + frames):
                img = data[key]
                t0 = time.perf_counter_ns()
                cpu = time.process_time_ns()
                boxes = net(img, imgsz=640, conf=.5)[0].boxes
                cpu_ms = (time.process_time_ns()-cpu)/1e6
                wall_ms = (time.perf_counter_ns()-t0)/1e6
                _validate(key, boxes)
                if i == 0:
                    setups.append(dict(block=block, requested=n, reported=cv.getNumThreads(),
                                       load_ms=load_ms, first_ms=wall_ms))
                if i >= warm:
                    rows.append(dict(block=block, index=i-warm, kind=key, threads=n,
                                     wall_ms=wall_ms, cpu_ms=cpu_ms, count=len(boxes)))
    stats = dict(opencv=cv.__version__, numpy=np.__version__, python=platform.python_version(),
                 machine=platform.machine(), os=platform.system(), model=MODEL_SHA256,
                 setup=setups, warmup_per_block=warm, seed=seed, groups={})
    for n in threads:
        subset = [r for r in rows if r['threads'] == n]
        stats['groups'][n] = dict(all=summary(subset), **{
            k: summary([r for r in subset if r['kind'] == k]) for k in data})
    with (out/'timings.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    for n, result in stats['groups'].items():
        print(n, result['all'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--blocks', type=int, default=5)
    p.add_argument('--per-block', type=int, default=20)
    a = p.parse_args()
    bench(a.out, a.blocks, a.per_block)
