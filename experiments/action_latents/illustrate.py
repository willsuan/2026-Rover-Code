"""Bind 35 restored development drives to the exact trained forecasts.

These starts were chosen for illustration after inspecting development data.
The support-only and guarded modes must stay visually separate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from . import assessment as a, corpus, forecast, portable, scene_record as rec
from .efficient import decision

GENERATOR_FILE = "e69d8861a6a14b5386774030ed00bbf297d5d03d1c9abd0e8f730cca2dbcd3c1"
DISPLAY = ("sadl", "ensemble", "paired", "student")
GEOMETRY_FILE = "093bc9b4d029d162b978835a96da08a24b4fb959d62a4460684ddbb2a5802641"


def seal(folder: Path, *, verify=False):
    """Record identities only for the original five regenerated simulations."""
    records = {
        f"start-{i}.json": digest((folder / "scenes" / f"start-{i}.json").read_bytes())
        for i in rec.SCENES
    }
    raw = canonical(records) + b"\n"
    if digest(raw) != GEOMETRY_FILE:
        raise ValueError("the regenerated drives differ from the pinned examples")
    corpus.write_once(folder / "scenes.json", raw, verify)


def scenes(folder):
    data = (folder / "scenes.json").read_bytes()
    if digest(data) != GEOMETRY_FILE:
        raise ValueError("unknown drive manifest")
    ids = parse(data)
    for i in rec.SCENES:
        key = f"start-{i}.json"
        raw = (folder / "scenes" / key).read_bytes()
        if digest(raw) != ids[key]:
            raise ValueError("changed articulated scene")
        item = parse(raw)
        if (
            item["simulation"] is not True
            or item["index"] != i
            or item["part"] != "dev"
            or item["format"] != "restored-drives-1"
            or len(item["options"]) != 7
        ):
            raise ValueError("wrong scene identity")
        yield item


def load_forecasts(directory):
    lock = (portable.ROOT / "locks" / "primary.json").read_bytes()
    if digest(lock) != portable.PRIMARY:
        raise ValueError("changed forecast selection")
    data = (directory / "dev.json").read_bytes()
    if digest(data) != parse(lock)["dev"]["sadl"]:
        raise ValueError("changed development report")
    meta = parse(data)
    raw = (directory / "dev.npz").read_bytes()
    if (
        digest(raw) != meta["forecasts"]
        or meta["fault"] != "clean"
        or meta["groups"] != 1024
    ):
        raise ValueError("changed development forecasts")
    rows, models = forecast.unpack(raw)
    return rows, models, meta


def confirm(record, root, rows, source):
    i = record["index"]
    h, block, sensor = rec.source_row(root, i)
    if (
        h != source
        or h != record["source"]
        or block != record["shard"]
        or rec.pixels(sensor["video"]) != record["camera"]
    ):
        raise ValueError("wrong sensor exposure")
    initial = record["options"][0]["poses"][0]
    for j, b in enumerate(record["options"]):
        event = b["contact"]
        t = 65535 if event is None else event["ms"]
        if (
            b["slot"] != j
            or b["poses"][0] != initial
            or len(b["poses"]) != 101
            or b["measured"] != rec.pixels(sensor["future"][j])
            or t != sensor["first_ms"][j]
            or t != rows["stamp"][i, j]
            or (event is not None) != rows["contact"][i, j]
            or b["commands"] != sensor["plans"][j].tolist()
            or b["path"] != sensor["path"][j].tolist()
            or b["path"][4::5] != rows["physical"][i, j, :, :3].tolist()
        ):
            raise ValueError("unaligned branch")


def forecast_card(model, row, support, strip, index, gate):
    prediction = a.Forecast(
        **{k: v[index : index + 1] for k, v in vars(row).items() if v is not None}
    )
    raw = {
        key: a.decide(score, support[None])[0].tolist()
        for key, score in prediction.ranks().items()
    }
    card = dict(
        score=prediction.probability[0].tolist(),
        states=prediction.state[0].tolist(),
        raw=raw,
    )
    if gate is not None:
        if gate.name != model:
            raise ValueError("wrong model threshold")
        result = gate.apply(portable.Review(prediction, support, strip))
        card["guard"] = dict(
            options=result.admitted.tolist(),
            status=result.disposition,
            geometry=result.geometry.tolist(),
            individual=result.risk.tolist(),
            height=gate.height.value,
            threshold=gate.strike.value,
            radius=result.radii_m.tolist(),
            selected={k: v.tolist() for k, v in result.selected.items()},
        )
    return card


def variability(models, i):
    """Radial disagreement among the three model means. No calibration here."""
    ensemble = models["ensemble"]
    mu = ensemble.state[i, ..., :2].astype(float)
    members = np.stack(
        [models[k].state[i, ..., :2] for k in ("sadl", "second", "third")]
    )
    check = np.sqrt(np.square(members - mu).sum(-1).mean(0))
    if not np.allclose(ensemble.scale[i], check + 0.02, rtol=1.0e-5, atol=1.0e-7):
        raise ValueError("wrong ensemble scale")
    return check.tolist()


def generated(root, model_dir):
    from .imagine import learn, sample, study, views

    raw = (portable.ROOT / "locks" / "views.json").read_bytes()
    if digest(raw) != GENERATOR_FILE:
        raise ValueError("different image model selection")
    selection = parse(raw)
    learn.setup()
    model, manifest = learn.read(model_dir, selection["model"])
    study.validate_choice(selection, selection["model"])
    data = views.load(root, "dev")
    if data.hashes != manifest["development"]:
        raise ValueError("development features")
    out = {}
    for i in rec.SCENES:
        d, _ = data.batch(slice(i, i + 1))
        # The model has no target argument. The first noise draw is fixed in advance.
        z = sample.predict(
            model, d, sample.shared(i, 1), steps=(selection["steps"],), controls=False
        )

        def encode(k):
            return rec.pixels(z[k][0, 0].round().byte().numpy())

        out[i] = dict(
            flow=encode("flow_" + str(selection["steps"])), mean=encode("mean"), draw=0
        )
    return digest(raw), out


def assemble(
    root,
    recorded,
    development,
    *,
    calibration=None,
    identity=None,
    video=None,
    generator=None,
):
    truth, models, meta = load_forecasts(development)
    if (calibration is None, identity is None, video is None) not in (
        (False,) * 3,
        (True,) * 3,
    ):
        raise ValueError("provide all calibration identities together")
    gates = {}
    if calibration is not None:
        gates = {
            model: decision.Gate.load(calibration, identity, video, model)
            for model in DISPLAY
        }
    image_id, pictures = generated(root, generator) if generator else (None, {})
    cards = []
    for record in scenes(recorded):
        confirm(record, root / "source", truth, meta["source"]["source"])
        i = record["index"]
        support = truth["support"][i]
        strip = np.clip(0.5 * truth["link"][i], 0.0, 1.0)
        predictions = {
            k: forecast_card(k, models[k], support, strip, i, gates.get(k))
            for k in DISPLAY
        }
        cards.append(
            dict(
                **record,
                support=support.tolist(),
                strip=strip.tolist(),
                predictions=predictions,
                disagreement=variability(models, i),
                generated=pictures.get(i),
            )
        )
    return dict(
        format="drive-choices-1",
        scope="simulation-development",
        goals=a.GOALS.tolist(),
        evidence=dict(
            source=meta["source"]["source"],
            models=portable.PRIMARY,
            restored=GEOMETRY_FILE,
            forecasts=meta["forecasts"],
            calibration=identity,
            video=video,
            generator=image_id,
        ),
        cards=cards,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "recorded", "development", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--identity")
    p.add_argument("--video")
    p.add_argument("--generator", type=Path)
    p.add_argument("--seal-scenes", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.seal_scenes:
        seal(args.recorded, verify=args.verify)
    book = assemble(
        args.root,
        args.recorded,
        args.development,
        calibration=args.calibration,
        identity=args.identity,
        video=args.video,
        generator=args.generator,
    )
    raw = canonical(book)
    corpus.write_once(args.out, raw, args.verify)
    print(digest(raw))


if __name__ == "__main__":
    main()
