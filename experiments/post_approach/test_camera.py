"""The independent image screen must fail previously discovered collisions."""

from __future__ import annotations

import math
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from perception import post_check, post_fit
from perception.post_observation import Rejected
from . import camera_trial as c, guard_trial as g, optics


@pytest.mark.parametrize(
    "case,index",
    [("repeat", i) for i in [97, 185, 349, 744, 834, 862]]
    + [("other", i) for i in [65, 477, 748]]
    + [("long", 862)],
)
def test_missed_or_biased_readings_are_vetoed(case, index):
    pair = c.pair(c.SEED, index, optics.lens("crop"), case)
    result = g.outcomes(pair)
    assert "reject" in result["checked"]
    # A different release can reject the frame earlier in the pipeline.
    if "reject" not in result["rigid"]:
        assert result["checked"]["reject"] == (
            "edge_scale" if case == "long" else "unexplained_square"
        )


@pytest.mark.parametrize("lens", ["wide", "crop"])
def test_single_post_passes_both_fits(lens):
    device = optics.lens(lens)
    p, v = c.pair(217913, 3, device, "ordinary")
    image = v.image
    r = post_check.observe(image.gray, image.depth, image.camera, p.marker_id)
    assert r == post_fit.observe(image.gray, image.depth, image.camera, p.marker_id)
    assert g.outcomes((p, v))["checked"]["error_m"] < 0.035
    assert 0.0 < r.sigma_axis_m < 0.02
    assert not post_check.unexplained(image.gray, image.camera, r.optical_m, 0.2)
    with pytest.raises(Rejected, match="prism_depth"):
        post_check.unexplained(image.gray, image.camera, (0.0, 0.0, 0.1), 0.2)


def test_projection_round_trip_and_stereo_occlusion():
    k = optics.lens("wide")
    # Prism yaws include a seam with unequal numbers of left and right rays.
    q = np.array([0.0, 0.0, optics.BASE_HEIGHT, 1.0, 0.0, 0.0, 0.0])
    hidden = []
    for phi in np.linspace(0, math.pi * 2 / 3, 36):
        p = optics.Post(1.22, 0.02, 1.04, float(phi), 7)
        gray, z, shared = optics.raster(k, q, (p,))
        assert np.isfinite(z).sum() > 1000 and not (shared & ~np.isfinite(z)).any()
        hidden.append(int((np.isfinite(z) & ~shared).sum()))
        assert gray.max() > 200 and gray.min() < 10
    assert max(hidden) > 20
    with pytest.raises(ValueError):
        optics.chassis(q * 0.5)


def test_glare_and_clipped_edge_do_not_generate_a_confirmation():
    m = optics.lens("wide")
    p, x = c.pair(217913, 3, m, "ordinary")
    frame = x.image
    r = post_fit.observe(frame.gray, frame.depth, frame.camera, p.marker_id)
    with pytest.raises(Rejected, match="edge_contrast"):
        post_check.screen(r, np.full_like(frame.gray, 127), frame.camera, 0.15, 0.20)
    with pytest.raises(Rejected, match="edge_support"):
        post_check.edge_offsets(frame.gray, np.zeros((4, 2), dtype="f4"))
