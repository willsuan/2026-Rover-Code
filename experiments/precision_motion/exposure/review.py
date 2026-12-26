"""Build a self-contained, read-only comparison of selected synthetic replays."""

from __future__ import annotations

import argparse
from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from keyframe_motion import cohort
from rover_replay.records import canonical

from . import example, optics, replay, scenes, score, table, tracker

HERE = Path(__file__).parent
DISPLAY = {
    "clean": "Unchanged images",
    "glare": "Moving glare",
    "sweep": "Uneven saturation",
    "veil": "Veiling light",
    "obstruction": "Moving obstruction",
    "blank": "White frames",
    "gap": "Missing frames",
}
STRATA = {
    "hard": "Low progress",
    "random": "Uniform draw",
    "ordinary": "Ordinary drive",
}


@dataclass(frozen=True)
class Choice:
    tab: str
    index: int
    view: str
    description: str


def choose(groups, errors, closure):
    """Retrospective selection. Each card names the specific ranking used."""
    groups = np.asarray(groups)
    n = len(groups)
    if (
        n != len(scenes.TEST) * scenes.TAKE * len(scenes.GROUPS)
        or any(np.sum(groups == g) != n // 3 for g in scenes.GROUPS)
        or errors.shape != (n, len(scenes.VIEWS), len(replay.METHODS), scenes.STEPS)
        or closure.shape != (n, len(scenes.VIEWS), scenes.STEPS)
        or not np.isfinite(errors).all()
        or not np.isfinite(closure).all()
        or errors.min() < 0
    ):
        raise ValueError("incomplete display panel")
    hard = np.flatnonzero(groups == "hard")
    gain = errors[:, :, 0, -1] - errors[:, :, -1, -1]

    def sample(view, typical=False):
        v = gain[hard, scenes.VIEWS.index(view)]
        j = np.argmin(abs(v - np.median(v))) if typical else np.argmax(v)
        return int(hard[j])

    hero = sample("glare")
    blank = sample("blank")
    sweep = closure[:, scenes.VIEWS.index("sweep")].max(-1)
    # An adverse example is more useful than selecting a second success.
    cols = [scenes.VIEWS.index(v) for v in scenes.DAMAGE]
    i, j = np.unravel_index(np.argmin(gain[:, cols]), (n, len(cols)))
    adverse = "Regression" if gain[i, cols[j]] < 0 else "Smallest gain"
    return (
        Choice(
            "Glare",
            hero,
            "glare",
            "Largest reduction in endpoint error under moving glare among 96 low-progress drives.",
        ),
        Choice(
            "Typical",
            sample("glare", True),
            "glare",
            "Closest to the median change in endpoint error on the same 96 glare drives.",
        ),
        Choice(
            "Sweep",
            int(np.argmax(sweep)),
            "sweep",
            "Largest measured disagreement between a one-second match and the short path across all 288 light sweeps."
            if sweep.max() >= 0
            else "First light sweep. No complete loop was checked.",
        ),
        Choice(
            "Veil",
            sample("veil", True),
            "veil",
            "Median-change example among low-progress drives. This light changes contrast without clipping the images.",
        ),
        Choice(
            "Obstruction",
            sample("obstruction", True),
            "obstruction",
            "Median-change example among low-progress drives. The dark patch moves independently of the rover.",
        ),
        Choice(
            "Blank",
            blank,
            "blank",
            "Largest reduction on low-progress drives with four delivered white pairs. Compare Missing on the same drive.",
        ),
        Choice(
            "Missing",
            blank,
            "gap",
            "Same drive and times as Blank. Four stereo pairs were absent. The adapted pose trace is identical.",
        ),
        Choice(
            "Clean",
            hero,
            "clean",
            "Original exposures from the Glare example, with the identical vehicle motion, commands and gyro.",
        ),
        Choice(
            adverse,
            int(i),
            scenes.DAMAGE[j],
            "Largest increase in endpoint error versus the released reader across the four disturbances and 288 drives."
            if gain[i, cols[j]] < 0
            else "Smallest reduction in endpoint error across all four image disturbances and 288 drives.",
        ),
    )


def sprite(frames):
    """Lossless two-row atlas. The viewer crops one of 26 scheduled slots."""
    if frames.dtype != np.uint8 or frames.shape != (26, scenes.H, scenes.W):
        raise ValueError("wrong exposure display pixels")
    tile = (
        frames.reshape(2, 13, scenes.H, scenes.W)
        .transpose(0, 2, 1, 3)
        .reshape(2 * scenes.H, 13 * scenes.W)
    )
    ok, png = cv2.imencode(".png", tile, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("failed lossless export")
    return "data:image/png;base64," + b64encode(png.tobytes()).decode("ascii")


def focus(view, images, quality, closure, error):
    if view == "gap":
        i = int(np.flatnonzero(~images["present"])[1])
    elif view == "blank":
        i = int(np.flatnonzero((images["received"] == 255).all(axis=(1, 2, 3)))[1])
    elif view == "sweep" and closure.max() > tracker.MAX_CLOSURE_M:
        i = (int(closure.argmax()) + 1) // 2
    elif view == "clean":
        i = 13
    elif view in ("veil", "obstruction"):
        i = int(np.argmax(quality[::2, 1]))
    elif view in ("glare", "sweep"):
        i = int(np.argmax(quality[::2, 0]))
    else:
        i = (int(np.argmax(error)) + 1) // 2
    roi = images["received"][i, :, 16:80, :]
    return 2 * i, int(np.argmax(((roi <= 3) | (roi >= 252)).sum(axis=(1, 2))))


def panel(choice, held, errors, clean, factor, summaries):
    i = choice.index
    v = scenes.VIEWS.index(choice.view)
    row = held.rows[i]
    sample = scenes.intervene(clean, choice.view, row["seed"], row["draw"])
    if scenes.stamp(sample.frames) != row["views"][choice.view]:
        raise ValueError("different review pictures")
    img = example.images(sample)
    state = held.arrays["state"][i, v]
    quality = held.arrays["quality"][i, v]
    closure = held.arrays["closure_m"][i, v]
    current, eye = focus(
        "adverse" if choice.tab == "Regression" else choice.view,
        img,
        quality,
        closure,
        errors[i, v, -1],
    )
    section = summaries[row["group"]][choice.view]
    return dict(
        tab=choice.tab,
        name=DISPLAY[choice.view],
        view=choice.view,
        caption=choice.description,
        part=row["part"].upper(),
        index=row["index"],
        group=STRATA[row["group"]],
        motions=section["motions"],
        eye=eye,
        focus=current,
        present=img["present"].tolist(),
        usable=img["usable"].tolist(),
        **{
            k: [sprite(img[k][:, lens]) for lens in range(2)]
            for k in ("received", "processed")
        },
        state=[optics.State(int(s)).name.lower() for s in state],
        reason=[replay.REASONS[r] for r in held.arrays["reason"][i, v, 1]],
        clip=np.round(100 * quality[::2, 0], 3).tolist(),
        closure=[None if d < 0 else round(float(d) * 1000, 3) for d in closure],
        veto=(closure > tracker.MAX_CLOSURE_M).tolist(),
        radius=np.round(held.arrays["scale"][i, v, 1] * factor * 1000, 3).tolist(),
        error={
            name: np.round(1000 * errors[i, v, j], 3).tolist()
            for j, name in enumerate(replay.METHODS)
        },
        summary={
            name: {k: s[k] for k in ("mean_m", "p95_m", "over80")}
            for name, s in section["scores"].items()
        },
    )


def payload(root):
    report, cal, comparison = table.verified(root)
    held = score.read(root, *scenes.TEST)
    errors = held.errors()
    selected = choose([r["group"] for r in held.rows], errors, held.arrays["closure_m"])
    cases = {part: replay.store(root, part)[1] for part in scenes.TEST}
    cards = []
    for choice in selected:
        row = held.rows[choice.index]
        info, clean, truth = scenes.acquire(cases[row["part"]][row["index"]])
        if any(row[k] != v for k, v in info.items()) or not np.array_equal(
            held.arrays["truth"][choice.index], truth
        ):
            raise ValueError("different motion for review")
        cards.append(
            panel(choice, held, errors, clean, cal["multiplier"], report["groups"])
        )
    return dict(
        format="exposure-review-1",
        scope="synthetic",
        comparison=comparison,
        cards=cards,
        threshold=1000 * tracker.MAX_CLOSURE_M,
    )


def render(data):
    if data["scope"] != "synthetic" or data["format"] != "exposure-review-1":
        raise ValueError("only the synthetic review schema is supported")
    html = (HERE / "review.html").read_bytes()
    content = {
        b"/* STYLES */": (HERE / "review.css").read_bytes(),
        b"/* SCRIPT */": (HERE / "review.js").read_bytes(),
        b"__CASES__": canonical(data).replace(b"<", b"\\u003c"),
    }
    for key, value in content.items():
        if html.count(key) != 1:
            raise ValueError("changed review template")
        html = html.replace(key, value)
    return html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(cohort.save(a.out, render(payload(a.root)), a.verify))


if __name__ == "__main__":
    main()
