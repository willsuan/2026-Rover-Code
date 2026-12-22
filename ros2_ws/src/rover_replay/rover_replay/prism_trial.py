"""Paired, randomized camera trial with projection and failure accounting."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math

import numpy as np
from perception.post_observation import Rejected, observe_post
from perception.post_prism import observe_prism

from .camera import Post, Rig, render
from .clock import Stamp
from .geometry import Pose
from .records import natural


def prism_trial(seed=95331, count=100):
    rng = np.random.default_rng(natural(seed))
    rig = Rig()
    cam = rig.camera
    natural(count, 1, 5000)
    rows = []
    for i in range(count):
        dist = float(rng.uniform(1.5, 3.0))
        offset = float(rng.uniform(-0.21, 0.21))
        yaw = float(rng.uniform(-0.22, 0.22))
        post = Post(
            0.0,
            0.0,
            float(rng.uniform(0.74, 1.04)),
            math.pi + yaw + float(rng.uniform(-math.pi / 3, math.pi / 3)),
            1,
        )
        nominal = Pose(0.0, 0.0, yaw)
        px, py = nominal.point(-dist, offset)
        base = Pose(px, py, yaw).compose(rig.mount.relative(Pose(0.0, 0.0, 0.0)))
        brightness = float(rng.uniform(0.55, 1.15))
        for case in ("clear", "shadow", "occluded", "scale", "wrong_id", "duplicate"):
            objects = (post,)
            if case == "wrong_id":
                objects = (replace(post, marker_id=2),)
            elif case == "duplicate":
                objects = tuple(
                    replace(post, east=x, north=y, yaw=yaw + math.pi)
                    for x, y in (
                        nominal.point(0.0, offset - 0.28),
                        nominal.point(0.0, offset + 0.28),
                    )
                )
            image = render(
                rig,
                base,
                objects,
                Stamp(1, 20),
                i + 1,
                rng,
                brightness=brightness if case != "shadow" else 0.24,
                occluded=case == "occluded",
                range_bias=0.16 if case == "scale" else 0.0,
            )
            row = dict(index=i, case=case, distance_m=dist, offset_m=offset)
            for method in ("board", "prism"):
                try:
                    args = (image.gray, image.depth, cam, 1, 0.15)
                    est = (
                        observe_post(*args)
                        if method == "board"
                        else observe_prism(*args, 0.20)
                    )
                except Rejected as exc:
                    row[method] = dict(eligible=False, reason=str(exc))
                else:
                    x, y, z = est.optical_m
                    # Independent target-axis projection from scenario inputs,
                    # never used in the observation pipeline.
                    projection = math.hypot(
                        cam.fx * (x / z - offset / dist),
                        cam.fy * (y / z - (rig.height_m - post.height_m) / dist),
                    )
                    row[method] = dict(
                        eligible=True,
                        error_m=math.dist(
                            (x, y, z), (offset, rig.height_m - post.height_m, dist)
                        ),
                        error_px=projection,
                    )
            rows.append(row)
    by_case = {}
    for case in sorted({r["case"] for r in rows}):
        by_case[case] = {}
        for method in ("board", "prism"):
            values = [row[method] for row in rows if row["case"] == case]
            ok = [r for r in values if r["eligible"]]
            result = dict(
                total=len(values),
                eligible=len(ok),
                rejected=dict(
                    Counter(r["reason"] for r in values if not r["eligible"])
                ),
            )
            if case in ("clear", "shadow") and ok:
                result.update(
                    p95_m=float(np.percentile([v["error_m"] for v in ok], 95)),
                    p95_px=float(np.percentile([v["error_px"] for v in ok], 95)),
                    within_10cm=sum(v["error_m"] <= 0.10 for v in ok),
                )
            by_case[case][method] = result
    return dict(scope="synthetic", seed=seed, scenes=count, by_case=by_case, rows=rows)
