"""Offline, sensor-only numerical preview of two historical development inputs."""

from __future__ import annotations

import argparse
import io
import numpy as np

from rover_replay.records import canonical, digest
from . import portable

SOURCE = "c2379e71fbb35acc1686584f98e29ec59e2fab31ce398e1833f2eb91b4626353"
EXAMPLES = {
    0: "3e5713941434e338f940d84635299698c2feec0eda651718091d3b7d583c72c8",
    15: "7e0f7b93722372229f522753df4d36c03aa54152ee3cdb4cdf83b6479830f2fd",
}


def load(index):
    if type(index) is not int or index not in EXAMPLES:
        raise ValueError("unknown sample")
    raw = (portable.ROOT / "examples" / f"dev-{index}.npz").read_bytes()
    if digest(raw) != EXAMPLES[index]:
        raise ValueError("changed observation")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return dict(z)


def sample(index, *, native=False):
    x = load(index)
    review = portable.Replay.load(native=native).inspect(x, portable.STAMP)
    out = review.forecast
    return dict(
        origin="synthetic",
        part="dev",
        index=index,
        source=SOURCE,
        history=EXAMPLES[index],
        model=portable.source_id("student"),
        approval=False,
        backend="native" if native else "reference",
        goals=portable.GOALS.tolist(),
        state_fields=["x_m", "y_m", "yaw_rad", "rolling_error_m", "peak_tilt_rad"],
        times_ms=[500, 1000, 1500, 2000],
        state=out.state[0].tolist(),
        observed_support=review.supported.tolist(),
        strip_score=review.strip.tolist(),
        strike_probability=out.probability[0].tolist(),
        direct_vote=out.policy[0].tolist(),
        latent_cost=out.search[0].tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", nargs="?", type=int, default=15, choices=tuple(EXAMPLES))
    p.add_argument("--native", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    doc = sample(args.index, native=args.native)
    if args.json:
        print(canonical(doc).decode())
        return
    print(
        "Simulation   /   development",
        args.index,
        "  /   2.0 seconds   /   forecasts only",
    )
    print("Plan  Support     X (m)     Y (m)   Yaw (rad)   Slip proxy (m)   P(strike)")
    for i, states in enumerate(doc["state"]):
        x, y, yaw, err, _ = states[-1]
        ok = "yes" if doc["observed_support"][i] else "no"
        print(
            f"{i:4}  {ok:>7} {x:9.3f} {y:9.3f} {yaw:11.3f} {err:16.3f} {doc['strike_probability'][i]:11.5f}"
        )
    print("No calibrated decision requested. No actuation.")


if __name__ == "__main__":
    main()
