"""Transport empirical optical errors to a new offline receiving-depth window."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release import reader as R, detector as D, pose as P
from rover_replay.records import canonical, digest, parse

RESIDUALS = "c5fea0daf96b08eaf42b38ea92c4e833a5c36b36166d62b2eddfdd4d29581733"
AXES = ("table", "shaft")
COSTS = (1, 5, 20)
METHODS = tuple(f"{frame}_{c}" for frame in AXES for c in COSTS)


@dataclass(frozen=True)
class Empirical:
    table: np.ndarray
    shaft: np.ndarray
    mass: np.ndarray

    @classmethod
    def issued(cls):
        raw = Path(__file__).with_name("residuals.json").read_bytes()
        data = parse(raw)
        if (
            digest(raw) != RESIDUALS
            or data["source"] != "synthetic"
            or data["calibration"] != R.issued()["calibration"]
        ):
            raise ValueError("expected the issued synthetic residuals")
        a = np.array(data["samples"], dtype=float)
        if (
            a.ndim != 2
            or a.shape[1] != 4
            or not np.isfinite(a).all()
            or np.any(a[:, 3] <= 0)
            or abs(a[:, 3].sum() - 1.0) > 1e-10
        ):
            raise ValueError("invalid residual distribution")
        shaft = np.array([v[:2] @ P.rotate(v[2]) for v in a])
        return cls(a[:, :2].copy(), shaft, a[:, 3].copy())

    def positions(self, view):
        """Rows in each cloud share an identity and mass. Units are mm."""
        if not view or view["status"] != "available":
            return None
        estimate = view["estimates"]["paired"]
        xy = np.array(estimate["xy_mm"], float)
        scale = view["scale_mm"]
        yaw = estimate["yaw_rad"]
        if (
            not np.isfinite(scale)
            or scale <= 0
            or xy.shape != (2,)
            or not np.isfinite(xy).all()
            or not np.isfinite(yaw)
        ):
            raise ValueError("invalid measured pose")
        return dict(
            table=xy + scale * self.table,
            shaft=xy + scale * (self.shaft @ P.rotate(yaw).T),
        )

    def predict(self, point, view, jaw):
        point = D.marker(point)
        clouds = self.positions(view)
        rates = dict.fromkeys(AXES)
        choices = dict.fromkeys(METHODS, "unavailable")
        if clouds is not None:
            for frame, cloud in clouds.items():
                near = np.square(cloud - point).sum(axis=1) <= 25.0
                rate = rates[frame] = float(self.mass[near].sum().clip(0, 1))
                for c in COSTS:
                    choices[f"{frame}_{c}"] = (
                        "unavailable"
                        if jaw is None
                        else "jaw_unconfirmed"
                        if not jaw
                        else "confirmed"
                        if rate >= c / (1 + c)
                        else "withheld"
                    )
        return dict(position_score=rates, decisions=choices)


def inspect(cameras, depth, jaw, goal, profile, empirical):
    view = D.measure(cameras, depth)
    opened = D.jaws(**jaw) if jaw is not None else None
    return dict(
        optical=R.diagnose(goal, view, opened, profile),
        empirical=empirical.predict(goal, view, opened) if empirical else None,
    )


def review(folder, goal, *, uncalibrated=False):
    key, spec, depth = R.load(folder)
    fitted = spec["source"] == "synthetic" and not uncalibrated
    return dict(
        format="receiving-mixture-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=key,
        profile=R.PROFILE if fitted else None,
        residuals=RESIDUALS if fitted else None,
        **inspect(
            spec["cameras"],
            depth,
            spec["jaw"],
            goal,
            R.issued() if fitted else None,
            Empirical.issued() if fitted else None,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--uncalibrated", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    row = review(a.capture, a.marker_mm, uncalibrated=a.uncalibrated)
    print(
        row["optical"]["view"]["status"],
        row["empirical"],
        R.save(a.output, canonical(row) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
