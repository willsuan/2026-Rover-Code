"""Select a balanced simulation input from the frozen response distribution."""

from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from rover_replay.records import digest, canonical, parse
from .. import portable, corpus
from ..missing_rates import archive, response

NAMES = ("straight", "turn", "entropy", "task")
FIT = "359a33ac626f3a639e7a9d1982a7f0dd40b500b5e373e287742fc18170a579d7"
RATE_SELECTION = "ccb7c4a28ad4475a8214afd45a937d960964f70c02a369eed98e0826e900989a"
AMPLITUDE = 0.18
ZERO_SD = 0.020
WHITE_SD = 0.003
NOISE = ZERO_SD**2 + np.eye(20) * WHITE_SD**2
NOISE.flags.writeable = False


def menus():
    """Lexical order for left pulses, then right pulses."""
    values = np.array(list(product((-1, 0, 1), repeat=8)), dtype=np.int8)
    valid = (
        (values.sum(1) == 0)
        & (abs(values).sum(1) == 6)
        & (abs(values.cumsum(1)).max(1) <= 1)
    )
    sequences = values[valid]
    positions = np.stack(np.mgrid[: len(sequences), : len(sequences)], axis=-1).reshape(
        -1, 2
    )
    return sequences[positions].transpose(0, 2, 1)


def demands(menu):
    if (
        not isinstance(menu, np.ndarray)
        or menu.ndim != 3
        or menu.shape[1:] != (8, 2)
        or not len(menu)
        or menu.dtype.kind != "i"
        or not np.isin(menu, [-1, 0, 1]).all()
        or np.any(menu.sum(1) != 0)
        or np.any(abs(menu).sum(1) != 6)
        or abs(menu.cumsum(1)).max() > 1
    ):
        raise ValueError("invalid balanced simulation profile")
    return np.pad(AMPLITUDE * menu.repeat(2, axis=1), ((0, 0), (0, 4), (0, 0)))


def task_basis(model):
    # The task query is fixed before studying the calibration profiles. It is
    # never the proposed menu or trajectory of a particular calibration case.
    speed = np.repeat([0.60, 0.75, 0.55, 0.72], 5)
    turns = portable.TURNS
    plan = np.stack([speed - turns, speed + turns], -1)
    plan /= np.maximum(1.0, np.max(abs(plan), axis=2, keepdims=True) / 0.95)
    portable.check_menu(plan)
    K = np.einsum("ntp,pcd->ntcd", response.lags(plan), model.modes)
    state = np.stack([K[:, :, 1:].mean(2), 0.4 * K[:, :, 0]], axis=2)
    return (0.1 * state.cumsum(1)[:, 4::5]).reshape(-1, response.RANK)


def observation(model, inputs):
    return response.lags(inputs) @ model.modes[:, 0]


def criteria(model, inputs):
    """Log information and output variance ratio via two 20-sample systems."""
    target = task_basis(model)
    weight = target.T @ target
    h = observation(model, inputs)
    c = h @ h.transpose(0, 2, 1) + NOISE
    info = 0.5 * (np.linalg.slogdet(c)[1] - np.linalg.slogdet(NOISE)[1])
    gain = np.linalg.solve(c, h)
    removed = np.einsum("ntk,ntk->n", h @ weight, gain)
    remaining = 1.0 - removed / np.trace(weight)
    if (
        not np.isfinite(info + remaining).all()
        or np.min(remaining) < 0
        or np.min(info) < -1.0e-8
    ):
        raise ValueError("inconsistent information")
    return info, remaining


def search(model):
    trials = menus()
    if trials.shape != (50176, 8, 2):
        raise ValueError("profile population changed")
    values = np.concatenate(
        [
            np.column_stack(criteria(model, demands(trials[i : i + 512])))
            for i in range(0, len(trials), 512)
        ]
    )
    baseline = np.array([-1, 1, 0, 1, -1, 0, -1, 1])

    def locate(sign):
        k = np.flatnonzero(
            (trials == np.stack([baseline, sign * baseline], -1)).all((1, 2))
        )
        return int(k.item())

    picked = [
        locate(1),
        locate(-1),
        int(np.argmax(values[:, 0].round(10))),
        int(np.argmin(values[:, 1].round(12))),
    ]
    return dict(
        version="calibration-input-1",
        fit=FIT,
        selection=RATE_SELECTION,
        count=len(trials),
        amplitude=AMPLITUDE,
        white_sd=WHITE_SD,
        zero_sd=ZERO_SD,
        menu=digest(trials.tobytes()),
        design=digest(Path(__file__).read_bytes()),
        profiles={
            k: dict(
                index=i,
                pulses=trials[i].tolist(),
                nats=float(values[i, 0]),
                variance_ratio=float(values[i, 1]),
            )
            for k, i in zip(NAMES, picked, strict=True)
        },
    )


def frozen():
    path = Path(__file__).with_name("profiles.json")
    data = path.read_bytes()
    record = parse(data)
    menu = menus()
    if (
        digest((portable.ROOT / "locks/rates.json").read_bytes()) != RATE_SELECTION
        or data != canonical(record)
        or record["fit"] != FIT
        or record["selection"] != RATE_SELECTION
        or record["design"] != digest(Path(__file__).read_bytes())
        or record["menu"] != digest(menu.tobytes())
        or set(record["profiles"]) != set(NAMES)
    ):
        raise ValueError("calibration profile changed")
    records = [record["profiles"][k] for k in NAMES]
    for r in records:
        i = r["index"]
        if (
            type(i) is not int
            or not 0 <= i < len(menu)
            or r["pulses"] != menu[i].tolist()
        ):
            raise ValueError("unknown simulation profile")
    return demands(np.array([z["pulses"] for z in records])), digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fitted = archive.Reader.load(args.weights, FIT)
    data = canonical(search(fitted.family))
    corpus.write_once(args.destination, data, args.verify)
    print(digest(data))


if __name__ == "__main__":
    main()
