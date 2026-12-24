"""Independent reception, registration and decision checks."""

from __future__ import annotations

from dataclasses import asdict
import math
import numpy as np

from camera_tracking import audit as actions, score as tracking
from corridor_study.choice import Settings
from rover_replay.records import digest, canonical
from stereo_height import driving_score as stereo
from trajectory_study.route import Route
from visual_motion import scene
from . import prefix, observer, drive as D


def rerender(recipe, row, x, start, end):
    """Recreate both physical exposures using the recorded drive up to receipt."""
    course, opt = D.S.course(recipe["seed"], recipe["part"], row["index"])
    rig = D.S.Rig(course.ground, D.S.Motor(**course.motor))
    for _ in range(D.S.HISTORY):
        rig.tick(0.0, 0.0)
    render = D.S.R.Renderer(opt.seed, opt.exposure)
    for n, u in enumerate(x["commands"][: end * 5], 1):
        rig.tick(*map(float, u))
        if n in (start * 5, end * 5):
            sample = render.capture(rig, n // 5)
            if not np.array_equal(
                np.stack([sample.left, sample.right]), x["endpoints"][int(n == end * 5)]
            ):
                raise ValueError("unmatched camera endpoint")


def correction(recipe, row, x, reader):
    event = row["event"]
    lost = row["lost"]
    held = row["arms"][D.METHOD]["summary"]["declined"]
    if held or not lost:
        if event is not None or x["endpoints"].any():
            raise ValueError("unexpected return event")
        return None, np.zeros(3), None
    i = lost[0] - 1
    j = i + 9
    if i < 0 or lost != list(range(i + 1, j)) or j > D.S.route.MOVING or event is None:
        raise ValueError("different interrupted exposures")
    if recipe["arm"] == "prior":
        rerender(recipe, row, x, i, j)
    e = prefix.query(
        np.array([i, j]),
        x["commands"][: j * 5],
        x["up"],
        x["gyro"][: j * 5 + 1],
        x["endpoints"],
    )
    adj = observer.estimate(e, recipe["method"], reader)
    release = j + recipe["lag"]
    expected = dict(anchor=i, received=j, release=release, **asdict(adj))
    if canonical(expected) != canonical(event):
        raise ValueError("different recovery decision")
    # Use exactly the same 100 ms yaw increments as the optical reader.
    yaw = 0.0
    for rate in x["motion"][:i, 2]:
        yaw += 0.1 * float(rate)
    yaw += x["origin"][2]
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = adj.correction
    shift = np.array([c * a - s * b, s * a + c * b, 0.0])
    # A second, vectorized integration checks that the query and online
    # scratch accumulator referred to the same displacement, independent
    # of the (inaccurate) physical poses used only for this diagnostic.
    raw = tracking.recover(x, x["origin"])
    gap = raw[j, :2] - raw[i, :2]
    if not np.allclose(gap, np.array([[c, -s], [s, c]]) @ e.prior, atol=1e-7, rtol=0.0):
        raise ValueError("different blind displacement")
    truth = x["poses"][j * 5, :2] - x["poses"][i * 5, :2]
    # Truth and the estimate are in different startup headings. Compare
    # both in axes tied to the physical heading at startup.
    r = x["poses"][0, 2] - x["origin"][2]
    q = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    return (
        release,
        shift,
        dict(
            prior_m=float(np.linalg.norm(q @ gap - truth)),
            corrected_m=float(np.linalg.norm(q @ (gap + shift[:2]) - truth)),
            adjustment_m=float(np.linalg.norm(shift[:2])),
            returned=j,
            release=release,
            applied=bool(adj.weight),
            projection=adj.projection,
            reason=adj.reason,
        ),
    )


class TimedGoal:
    """Replay corrections only when they were available at a real decision."""

    def __init__(self, path, release, shift):
        self.path = path
        self.release = release
        self.shift = shift
        self.used = np.zeros((D.S.COUNT, 3))

    def target(self, at, pose):
        measured = (
            pose + self.shift
            if self.release is not None and at >= self.release
            else pose
        )
        self.used[at // D.S.route.INTERVALS] = measured
        return self.path.target(at, measured)


def check(recipe, row, x, suite):
    cfg = Settings(**recipe["settings"])
    summary = row["arms"][D.METHOD]["summary"]
    values, _, start = tracking.arrival(recipe, D.METHOD, row, x, cfg)
    stereo.check_input(recipe, row, x)
    route = Route(**row["reference"])
    plan, inputs = suite.survey.plan(D.RULE, route, x["origin"], x["pair"], cfg)
    if (
        row["first"] != digest(x["pair"].tobytes())
        or any(not np.array_equal(x[k], z) for k, z in inputs.items())
        or (not plan.held and not np.array_equal(x["feedback"][0], x["origin"]))
    ):
        raise ValueError("different parked observation")
    want = dict(
        declined=plan.held,
        rerouted=plan.changed,
        knots_m=list(plan.knots) if plan.knots is not None else None,
        raised_cells=plan.raised,
        clearance_m=plan.chosen_gap,
        nominal_m=plan.original_gap,
        eligible=plan.eligible,
        candidates=plan.candidates,
        coverage=plan.support,
        demand_m=plan.demand,
    )
    if any(summary[k] != v for k, v in want.items()) or (
        plan.held and summary["hold_reason"] != plan.reason
    ):
        raise ValueError("different initial plan")

    release, shift, diagnostic = correction(recipe, row, x, suite.reader)
    goal = TimedGoal(actions.reference(route, summary, cfg.taper), release, shift)
    feedback, plans, forecasts = actions.replay(
        D.METHOD,
        None if plan.held else goal,
        x["origin"],
        gyro=x["gyro"],
        up=x["up"],
        commands=x["commands"],
        images=x["images"],
        quality=x["quality"],
        observed=x["motion"],
        external=None,
        held=summary["first_hold"],
    )
    if (
        not np.array_equal(feedback, x["feedback"])
        or not np.array_equal(goal.used, x["applied"])
        or len(plans) != summary["original"]["decisions"]
        or len(plans) != len(forecasts)
        or scene.identify(plans) != x["offers"].tobytes().hex()
        or scene.identify(forecasts) != x["predictions"].tobytes().hex()
    ):
        raise ValueError("different controller replay")
    if diagnostic is not None:
        diagnostic["used"] = bool(
            diagnostic["applied"] and len(plans) * D.S.route.INTERVALS > release
        )
    return values, diagnostic, start, len(plans)
