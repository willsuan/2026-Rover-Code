"""Separately exercise survey search, sensor review and evaluator seals."""

from copy import deepcopy
import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, parse
from table_witness import fixture as base, measure as M, plane
from release_reference import fixture as F, observer as A
from . import trial as T, observer as H, placement as P, fixture, visibility as V


@pytest.fixture(scope="module")
def sample():
    cv.setNumThreads(1)
    profile = A.Profile.issued()
    b = T.O.E.Readers.load()
    layout, _ = T.layouts()
    for i in range(12):
        row, payload = T.evaluate(
            "matched", i, b, True, profile, layout, collect=F.CASES
        )
        if payload:
            return row, payload, profile, layout
    pytest.fail("all software pilot requests withheld")


def test_left_and_right_candidates_avoid_plate_and_lens_edges():
    cameras = base.surveyed()
    layout, key = T.layouts()
    assert len(key) == 64 and layout["native"] == P.NATIVE
    assert P.dist(*layout["relocated"]) >= P.SEPARATION
    points = P.grid()
    assert (180, 180) not in points and (160, 160) not in points
    for center in (*layout["native"], *layout["relocated"]):
        assert center in points and P.eligible(center)
        for c in cameras:
            pixels = P.polygon(c, center)
            assert pixels.size > 200
            assert np.min(np.unravel_index(pixels, (M.SIZE, M.SIZE))) >= P.MARGIN


def test_only_binary_visibility_can_change_pilot_pair():
    cameras = base.surveyed()
    points = [*P.NATIVE, (-160, 80), (160, -80)]
    full = np.ones((M.SIZE, M.SIZE), dtype=bool)
    covered = full.copy()
    covered.ravel()[P.polygon(cameras[1], P.NATIVE[1])] = False
    scores = P.score(points, cameras, [(full, full), (full, covered)])
    best, native, n = P.best(scores)
    assert n >= 2 and best["unobstructed"] == 2 and native["unobstructed"] == 1
    assert best["centers_mm"][1] == [160, -80]
    with pytest.raises(ValueError, match="binary"):
        P.score(points, cameras, [(full, full.astype(float))])


def test_joint_start_coverage_before_individual_scores_or_baseline():
    a, b = P.NATIVE
    scores = [
        P.Candidate(a, 0b1100, 1, 0),
        P.Candidate(b, 0b0011, 1, 0),
        P.Candidate((160, -80), 0b1100, 2, 0),
        P.Candidate((180, -100), 0b1011, 0.1, 0),
    ]
    best, native, _ = P.best(scores)
    assert best["centers_mm"][1] == [160, -80] and native["unobstructed"] == 0


def test_shared_and_coupled_faults_rotate_the_relocated_marks_about_the_same_pivot():
    layout, _ = T.layouts()
    centers = layout["relocated"]
    nominal = fixture.locations(69044, "nominal", centers)
    shared = fixture.locations(69044, "shared", centers)
    coupled = fixture.locations(69044, "coupled", centers)
    plate = fixture.locations(69044, "plate", centers)
    assert M.WITNESS[0] not in fixture.locations(69044, "missing", centers)
    for code in M.WITNESS:
        np.testing.assert_array_equal(plate[code], nominal[code])
        np.testing.assert_allclose(
            shared[code][:, :2], base.change(69044).apply(nominal[code][:, :2])
        )
        predicted = (
            M.Change(yaw_rad=-F.BIAS_RAD).apply(
                nominal[code][:, :2] + F.B.ORIGIN_MM[:2]
            )
            - F.B.ORIGIN_MM[:2]
        )
        np.testing.assert_allclose(coupled[code][:, :2], predicted)
    for key in F.CASES:
        for code, xyz in fixture.locations(69044, key, centers).items():
            if code in M.PLATE:
                np.testing.assert_array_equal(xyz, F.corners(69044, key)[code])


def test_every_visible_witness_must_agree_even_if_not_common():
    def eye(k, missing=(), off=0.0):
        return M.View(
            str(k),
            "c" + str(k),
            tuple(
                M.Mark(c, [], (x + (off if c == 48 else 0), y))
                for c, (x, y) in M.SURVEY.items()
                if c not in missing
            ),
        )

    for views in ((eye(0, (48,)), eye(1)), (eye(0), eye(1, (48,)))):
        plate = M.assess(views, witnesses=False)
        assert H.evidence(views, plate, P.NATIVE) == M.assess(views)
        assert H.evidence(views, plate, P.NATIVE, partial=True).decision == "consistent"
    views = eye(0, (48,)), eye(1, off=2)
    plate = M.assess(views, witnesses=False)
    assert H.evidence(views, plate, P.NATIVE, partial=True).reason == "witness_mismatch"
    assert (
        H.evidence((eye(0, (48,)), eye(1, (49,))), plate, P.NATIVE, partial=True).reason
        == "missing_witness"
    )


def test_support_requires_connected_measured_foreground_and_valid_ranges():
    eye = base.surveyed()[0]
    height, xy, projection = plane.geometry_grid(eye)
    center = P.NATIVE[0]
    patch = (np.abs(xy - center) <= 18).all(axis=2)
    flat = (-height / projection).astype(np.float32)
    depth = np.tile(flat, (5, 1, 1))
    assert H.support(eye, depth, center)["reason"] == "unexplained"
    depth[:, patch] -= 0.010
    assert H.support(eye, depth, center)["reason"] == "obstructed"
    depth[:3, patch] = np.nan
    depth[:, ~patch] = np.nan
    assert H.support(eye, depth, center)["reason"] == "sparse"


def test_additional_request_obeys_visibility_and_travel_without_truth():
    cameras = base.surveyed()
    depth = np.full((2, 5, 160, 160), np.nan, np.float32)
    assert V.request(cameras, depth, [M.WITNESS, M.WITNESS]) is None
    request = V.request(cameras, depth, [(), (48,)])
    assert (request["eye"], request["code"], request["observed_foreground"]) == (
        0,
        49,
        0,
    )
    assert np.linalg.norm(request["shift_mm"]) == pytest.approx(V.TRAVEL_MM)
    moved = base.shift(cameras[0], M.Change(request["shift_mm"]))

    def center(c):
        return -np.array(c["rotation"]).T @ c["translation_m"]

    np.testing.assert_allclose(
        1000 * (center(moved) - center(cameras[0])),
        [*request["shift_mm"], 0],
        atol=1e-10,
    )


def inputs(row, payload, name, key, profile):
    _, _, _, _, eyes, z, images, q = payload[name, key]
    return (
        eyes,
        z,
        row["measurements"][T.RAW]["slides"],
        images,
        q,
        row["plan"]["marker_mm"],
        profile,
    )


def test_same_physical_window_and_native_reproduction(sample):
    row, payload, profile, _ = sample
    for key in F.CASES:
        a = payload["native", key]
        b = payload["relocated", key]
        assert a[2] is b[2] and a[3] is b[3] and a[5] is b[5]
        assert a[4] == b[4] and a[7] == b[7]
    old = A.Review(*inputs(row, payload, "native", "both", profile)).result()
    current = row["observed"]["native"]["both"]["review"]
    assert all(old["methods"][k] == current["methods"][k] for k in A.METHODS)
    assert old["frames"] == current["frames"]


def test_review_cache_is_limited_to_the_same_pair_and_target(sample):
    row, payload, profile, layout = sample
    ref = H.Review(*inputs(row, payload, "native", "nominal", profile))
    ref.result()
    args = list(inputs(row, payload, "relocated", "nominal", profile))
    v = H.Review(*args, centers=layout["relocated"])
    v.reuse(ref)
    assert v.result() == row["observed"]["relocated"]["nominal"]["review"]
    for j, replacement in ((1, args[1].copy()), (5, [0, 0]), (4, None)):
        changed = args.copy()
        changed[j] = replacement
        with pytest.raises(ValueError, match="shared depth"):
            H.Review(*changed).reuse(ref)


def test_no_plate_no_calibration_no_independent_confirmation(sample):
    row, payload, profile, _ = sample
    args = list(inputs(row, payload, "native", "nominal", profile))
    for field in (3, 4, 6):
        invalid = args.copy()
        invalid[field] = None
        result = H.Review(*invalid)
        for method in H.EXTRA:
            assert result.decide(method)["state"] == "withheld"


def test_ledger_checks_both_layouts_and_preserves_missing_requests(sample):
    row, _, profile, _ = sample
    T.vector(parse(canonical(row)), "matched", True, profile)
    tampered = deepcopy(row)
    tampered["observed"]["relocated"]["nominal"]["review"]["methods"]["partial"][
        "frame"
    ] = 123
    with pytest.raises(ValueError, match="placement trial"):
        T.vector(tampered, "matched", True, profile)
    tampered = deepcopy(row)
    tampered["residual_mm"]["native"]["both"][0] = 0
    with pytest.raises(ValueError, match="paired measurements"):
        T.vector(tampered, "matched", True, profile)


def test_disjoint_frozen_starts():
    seeds = {
        T.scene(k, i, pilot).seed
        for pilot in (True, False)
        for k, n in T.SIZES.items()
        for i in range(12 if pilot else n)
    }
    assert len(seeds) == 348 and min(seeds) > T.prior.PILOT + 3000
    assert min(seeds) > 1295123000


@pytest.fixture
def recording(sample, tmp_path):
    from . import demo

    row, payload, _, _ = sample
    demo.write(
        tmp_path,
        "survey",
        "relocated",
        payload["relocated", "both"],
        row["measurements"][T.RAW]["slides"],
        False,
    )
    return tmp_path


def test_issued_reader_reproduces_an_independent_review(recording, sample):
    from . import reader, demo

    row = sample[0]
    measured = reader.review(recording, row["plan"]["marker_mm"])
    assert measured["approval"] is False
    assert canonical(demo.resolved(measured["review"])) == canonical(
        demo.resolved(row["observed"]["relocated"]["both"]["review"])
    )


@pytest.mark.parametrize(
    "what", ("layout", "image", "joint", "sensor", "recorded", "timing", "geometry")
)
def test_refuse_unknown_or_unsynchronized_inputs(recording, sample, what):
    from . import reader

    path = recording / "witness.json"
    h = parse(path.read_bytes())
    if what == "layout":
        h["layout"] = "native"
    elif what == "image":
        (recording / "eye1.gray").write_bytes((recording / "eye0.gray").read_bytes())
    elif what == "joint":
        h["arm"]["provenance"] = "commanded"
    elif what == "sensor":
        h["frames"].reverse()
    elif what == "recorded":
        h["source"] = "recorded"
    elif what == "timing":
        h["frames"][0]["image_ms"] -= 1
    else:
        h["layout_sha256"] = "0" * 64
    path.write_bytes(canonical(h))
    with pytest.raises(ValueError):
        reader.review(recording, sample[0]["plan"]["marker_mm"])


def test_holds_and_missing_observation_counts_remain_in_score():
    from . import score

    row, _ = T.evaluate(
        "negative", 0, T.O.E.Readers.load(), True, A.Profile.issued(), T.layouts()[0]
    )
    result = score.group([row])
    assert result["starts"] == result["transfer"]["holds"] == 1
    for case in result["conditions"].values():
        for layout in case["layouts"].values():
            for method in layout["methods"].values():
                assert method["withheld"] == 1 and method["accepted"] == 0
                assert method["reasons"] == {"grip_hold": 1}
    assert result["additional"]["requested"] == 0


def test_software_pilot_has_an_entirely_occluded_eye_and_no_hand_intersection():
    profile = A.Profile.issued()
    row, _ = T.evaluate(
        "matched", 3, T.O.E.Readers.load(), True, profile, T.layouts()[0]
    )
    blocked = row["hidden"]["native"]
    assert any(v["solids"].get("head", 0) == v["ink"] > 0 for v in blocked)
    assert all(v["nearest_pivot_mm"] > V.ENVELOPE_MM for v in blocked)
    assert row["hidden"]["relocated"] == []
    assert (
        T.verdict(row, "native", "both", "independent")["reason"] == "missing_witness"
    )
    assert T.verdict(row, "relocated", "both", "independent")["state"] == "outside"
    assert not row["measurements"][T.RAW]["truth"]["hit"]


def test_single_pose_agrees_even_when_reference_must_refuse(sample):
    from . import single

    row, payload, profile, layout = sample
    bank = single.U.Bank.build(cache=False)
    for key in (
        "nominal",
        "both",
        "shared",
        "coupled",
        "encoder",
        "missing",
        "one",
        "tilt",
    ):
        name = "relocated"
        observation = inputs(row, payload, name, key, profile)
        for method in ("independent", "adaptive"):
            result = single.observe(observation, layout[name], method, bank)
            single.verify(result, row["observed"][name][key]["review"])
            assert result["solves"] <= 1
            if key in ("tilt", "one", "encoder"):
                assert result["solves"] == 0


def test_single_context_cannot_run_a_second_diagnostic(sample):
    from . import single

    row, payload, profile, layout = sample
    observation = inputs(row, payload, "native", "nominal", profile)
    review = single.Single(
        *observation, centers=layout["native"], bank=single.U.Bank.build(False)
    )
    review.decide("independent")
    with pytest.raises(ValueError):
        review.decide("occlusion")
    with pytest.raises(ValueError):
        review.result()
