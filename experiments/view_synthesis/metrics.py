"""Two image comparisons, one tracing source pixels and one on a fixed canvas."""

from __future__ import annotations

import numpy as np

from . import predict, projection, render

ARMS = ("copy", "rotation", *render.FIXED, *predict.KINDS)
RAYS = ("mae", "rmse", "bad_16", "mae_best_half", "laplace_nll", "covered_90")
IMAGES = ("mae", "rmse", "bad_16", "supported_fraction", "carry_mae")


def rotation_only(cam, image, pose, xy, fallback):
    """Undo only the specified rotation. Use a copy at unsupported boundaries."""
    r = projection.rigid(pose)[:3, :3].astype(np.float32)
    centre = np.array([cam.cx_px, cam.cy_px], np.float32)
    f = np.float32(cam.f_px)
    v = ((xy - centre) / f) @ r[:2, :] + r[2, :]
    p = v[:, :2] * (f / np.maximum(1e-3, v[:, 2:])) + centre
    ok = (
        (v[:, 2] > 0.01)
        & (p[:, 0] >= 0)
        & (p[:, 0] < cam.width - 1)
        & (p[:, 1] >= 0)
        & (p[:, 1] < cam.height - 1)
    )
    value = fallback.astype(np.float32, copy=True)
    value[ok] = projection.sample(image, p[ok])
    return value


def error_values(e):
    if not len(e) or not np.isfinite(e).all():
        raise ValueError("unscorable residual")
    return [
        float(e.mean(dtype=float)),
        float(np.sqrt((e * e).mean(dtype=float))),
        float(np.mean(e > 16)),
    ]


def ray_errors(source, query, pose, guesses, past, actual):
    """Evaluate at each method's own predicted coordinates on fixed source IDs."""
    n = len(source)
    if not n or not query.visible.all():
        raise ValueError("empty projection")
    initial = query.at(0)
    last = projection.sample(past, initial)
    turned = rotation_only(source.camera, past, pose, initial, last)
    truth = projection.sample(actual, initial)
    rows = []
    for k in ARMS:
        if k in ("copy", "rotation"):
            residual = abs((last if k == "copy" else turned) - truth)
            # A carried image has no model uncertainty. Use the stereo proxy
            # for a shared ranking of these geometry-only comparisons.
            scale = guesses["stereo"].scale
        else:
            e = guesses[k]
            residual = abs(e.mean - projection.sample(actual, query.at(e.delta)))
            scale = e.scale
        top = np.argsort(scale, kind="stable")[: (n + 1) // 2]
        rows.append(
            [
                *error_values(residual),
                float(residual[top].mean(dtype=float)),
                float((residual / scale + np.log(2 * scale)).mean(dtype=float)),
                float(np.mean(residual <= scale * np.log(10))),
            ]
        )
    return np.asarray(rows)


def canvases(s, q, pose, guesses, past):
    """Render every contender before reading a query image."""
    yy, xx = np.indices(s.camera.shape, dtype=np.float32)
    locations = np.column_stack((xx.ravel(), yy.ravel()))
    turned = rotation_only(s.camera, past, pose, locations, past.ravel()).reshape(
        past.shape
    )
    copy = past.astype(np.float32)
    weight = np.ones_like(turned)
    return dict(
        copy=render.Image(copy, weight),
        rotation=render.Image(turned, weight),
        **{k: render.synthesize(s, q, g) for k, g in guesses.items()},
    )


def image_errors(images, past, actual):
    """Common fixed pixels, then the entire canvas with last-frame fallback."""
    common = np.logical_and.reduce([img.seen for img in images.values()])
    if not common.any():
        return 0, None
    rows = []
    for k in ARMS:
        img = images[k]
        error = abs(img.gray[common] - actual[common])
        mask = img.seen
        filled = np.where(mask, img.gray, past)
        rows.append(
            [
                *error_values(error),
                float(mask.mean()),
                float(abs(filled - actual).mean(dtype=float)),
            ]
        )
    return int(common.sum()), np.asarray(rows)


def paired_interval(a, b, block, *, seed=916, draws=4000):
    """Resample chronological blocks. Keep each pair in the same draw."""
    if (
        a.ndim != 1
        or not len(a)
        or a.shape != b.shape
        or block.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(block < 0)
    ):
        raise ValueError("unpaired exposures")
    ids, codes = np.unique(block, return_inverse=True)
    total = np.bincount(codes, weights=a - b)
    sizes = np.bincount(codes)
    picks = np.random.default_rng(seed).integers(len(ids), size=(draws, len(ids)))
    changes = total[picks].sum(1) / sizes[picks].sum(1)
    return dict(
        mean=float(np.mean(a - b)),
        interval95=np.percentile(changes, [2.5, 97.5]).tolist(),
        blocks=len(ids),
    )


def summarize(values, count, names, *, block=32):
    """Mean of per-exposure metrics. No pixel is an independent replicate."""
    ok = count > 0
    data = values[ok]
    if (
        values.shape != (len(count), len(ARMS), len(names))
        or not np.isfinite(data).all()
    ):
        raise ValueError("exposure dimensions")
    if not len(data):
        return None
    estimates = {
        k: dict(zip(names, row.tolist(), strict=True))
        for k, row in zip(ARMS, data.mean(0), strict=True)
    }
    by_block = np.flatnonzero(ok) // block

    def compare(field):
        loss = data[:, :, names.index(field)]
        return {
            k: paired_interval(loss[:, ARMS.index("full")], loss[:, i], by_block)
            for i, k in enumerate(ARMS)
            if k != "full"
        }

    return dict(
        exposures=len(data),
        measurements=int(count.sum()),
        methods=estimates,
        full_minus_other_mae=compare("mae"),
        secondary_differences=compare(
            "carry_mae" if "carry_mae" in names else "laplace_nll"
        ),
    )
