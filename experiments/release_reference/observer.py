"""Compare the released tool, surveyed marks and joint-predicted gripper face."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
import numpy as np

from optical_release import reader as R, detector as D, calibrate as C, pose as P
from table_witness import fixture as F, measure as M, calibrate as K, plane
from rover_replay.records import digest
from . import bridge as B

TABLE_PROFILE = "f79b4a0b0cea40d1b9109033e38c96d6faadeed90b1d727fa961a4f516b12665"
METHODS = (
    "raw",
    "plate",
    "witness",
    "checked",
    "margin",
    "arm_only",
    "independent",
    "independent_margin",
    "fallback",
)


@dataclass(frozen=True)
class Profile:
    optical: dict
    table: K.Limits
    arm: B.Model

    @classmethod
    def issued(cls):
        path = Path(K.__file__).with_name("limits.json")
        if digest(path.read_bytes()) != TABLE_PROFILE:
            raise ValueError("unexpected registration profile")
        return cls(R.issued(), K.Limits.read(path), B.issued())


def withheld(reason, index=None):
    return dict(state="withheld", reason=reason, frame=index, radius_mm=None)


class Review:
    """Local memoization of repeated requests for the same hypothetical frame."""

    def __init__(self, cameras, depth, slides, images, q, goal, profile):
        D.validate(cameras, depth)
        self.cameras = cameras
        self.depth = depth
        self.jaw = D.jaws(**slides) if slides is not None else None
        self.images = images
        self.q = q
        self.goal = D.marker(goal)
        self.profile = profile
        self.index = {}
        self.frames = []

    @cached_property
    def marks(self):
        if self.images is None:
            return (), M.Evidence("hold", "missing_images")
        return M.inspect(self.cameras, self.images)

    @cached_property
    def plate(self):
        views, survey = self.marks
        return M.assess(views, witnesses=False) if views else survey

    @cached_property
    def planes(self):
        return plane.check(self.cameras, self.depth)

    def frame(self, change, arm=False):
        if change not in self.index:
            eyes = [F.shift(c, change) for c in self.cameras]
            self.index[change] = len(self.frames)
            view = D.measure(eyes, self.depth)
            estimate = view["estimates"]["paired"]
            self.frames.append(
                dict(
                    change=asdict(change),
                    status=view["status"],
                    pose=estimate,
                    distance_mm=D.distance(estimate, self.goal)
                    if estimate is not None
                    else None,
                    optical_radius_mm=C.radius(
                        view, self.profile.optical if self.profile else None
                    ),
                    spread_mm=view["spread_mm"],
                    spread_yaw_rad=view["spread_yaw_rad"],
                    arm=None,
                )
            )
        j = self.index[change]
        frame = self.frames[j]
        if arm and frame["arm"] is None:
            eyes = [F.shift(c, change) for c in self.cameras]
            frame["arm"] = B.check(
                eyes, self.depth, self.profile.arm if self.profile else None, self.q
            )
        return j, frame

    def accept(self, j, margin=None):
        frame = self.frames[j]
        radius = frame["optical_radius_mm"]
        pose = frame["pose"]
        if margin is not None and pose is not None and radius is not None:
            radius += margin
            center = P.TABLE_TO_RECEIVER_MM + pose["xy_mm"]
            if np.linalg.norm(center) + radius > M.DISK_MM:
                return withheld("survey_limit", j)
        state = D.classify(pose, self.goal, radius)
        if self.jaw is None:
            state = "unavailable"
        elif not self.jaw:
            state = "jaw_unconfirmed"
        return dict(state=state, reason="accepted", frame=j, radius_mm=radius)

    def decide(self, method):
        if method not in METHODS:
            raise ValueError("unknown reviewer")
        if method in ("raw", "arm_only", "fallback"):
            j, frame = self.frame(M.Change(), arm=method != "raw")
            if method == "raw" or frame["arm"]["reason"] == "consistent":
                return self.accept(j)
            if method == "arm_only":
                return withheld("arm_" + frame["arm"]["reason"], j)
            # Only gripper consistency selects this branch. The observed tool,
            # relative target distance and resulting verdict play no role.
            method = "independent"
        evidence = self.plate if method == "plate" else self.marks[1]
        change = evidence.candidate
        if change is None:
            return withheld(evidence.reason)
        if method in ("plate", "witness"):
            return self.accept(self.frame(change)[0])
        if not self.profile:
            return withheld("uncalibrated")
        if not plane.passed(self.planes):
            return withheld("plane")
        if not self.profile.table.strict(evidence):
            return withheld("registration_radius")
        arm = method in ("independent", "independent_margin")
        j, frame = self.frame(change, arm=arm)
        if arm and frame["arm"]["reason"] != "consistent":
            return withheld("arm_" + frame["arm"]["reason"], j)
        margin = (
            self.profile.table.radius(evidence)
            if method in ("margin", "independent_margin")
            else None
        )
        return self.accept(j, margin)

    def result(self, *, detailed=False):
        answers = {k: self.decide(k) for k in METHODS}
        views, checked = self.marks
        return dict(
            jaw=self.jaw,
            methods=answers,
            frames=self.frames,
            visible=[list(v.centers()) for v in views],
            views=[asdict(v) for v in views] if detailed else None,
            plate=asdict(self.plate),
            witness=asdict(checked),
            planes=[asdict(v) for v in self.planes],
            registration_radius_mm=self.profile.table.radius(checked)
            if self.profile
            else None,
        )
