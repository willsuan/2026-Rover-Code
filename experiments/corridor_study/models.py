"""Pin the motion, vision and geometry controls for a matched route experiment."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse

from hazard_map import analytic, dataset, predict
from response_study.predict import Model as Rolling
from rover_replay.records import digest, canonical, parse, seal
from terrain_forecast.observer import Linear
from trajectory_study.planner import Predictors

from .choice import Settings
from .preflight import Mapper


def freeze(cache, out, *, verify=False):
    dev = dataset.read(cache, "dev")
    selection = analytic.fit(dev)
    raw = (
        canonical(
            dict(
                format="geometric-survey-1",
                scope="synthetic",
                dev=dev.identity,
                transform=digest(Path(analytic.__file__).read_bytes()),
                **selection,
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed geometric survey")
    else:
        seal(out, raw)
    return digest(raw)


def rule(path, dev):
    raw = path.read_bytes()
    info = parse(raw)
    cfg = info["rule"]
    if (
        canonical(info) + b"\n" != raw
        or info["format"] != "geometric-survey-1"
        or info["scope"] != "synthetic"
        or info["dev"] != dev
        or info["transform"] != digest(Path(analytic.__file__).read_bytes())
        or set(cfg) != {"method", "mm", "minimum", "grow"}
        or cfg["method"] not in ("median", "upper", "smooth3", "smooth5")
        or cfg["mm"] not in (55, 65, 75, 82, 90, 100)
        or cfg["minimum"] not in (2, 4, 6)
        or cfg["grow"] not in ("weak", "holes", "full")
    ):
        raise ValueError("unknown geometric setting or selection data")
    return cfg, digest(raw)


@dataclass(frozen=True)
class Arm:
    policy: str
    motion: str
    controller: str
    mapper: str | None


ARMS = {
    "previous": Arm("original", "previous", "height", None),
    "rolling": Arm("original", "rolling", "adaptive", None),
    "rolling_height": Arm("original", "rolling", "height", None),
    "hold": Arm("veto", "rolling", "adaptive", "learned"),
    "single": Arm("detour", "rolling", "adaptive", None),
    "burst": Arm("detour", "rolling", "adaptive", "fused"),
    "geometric": Arm("detour", "rolling", "adaptive", "tuned"),
    "learned": Arm("detour", "rolling", "adaptive", "learned"),
    "learned_height": Arm("detour", "rolling", "height", "learned"),
}


@dataclass(frozen=True)
class Suite:
    controls: dict
    maps: dict
    identities: dict
    settings: Settings

    @classmethod
    def load(cls, prior, wheels, response, surfaces, *, native=True):
        old = Predictors.load(("height",), prior, wheels, native=native)
        motion = Rolling.load(response / "hybrid")
        if motion.kind != "hybrid":
            raise ValueError("expected the residual motion predictor")
        correction = Linear.load(response / "height", base_model=motion.identity)
        if not correction.rule.vision:
            raise ValueError("missing height residual")
        current = Predictors(
            motion=motion, corrections={"height": correction}, backend=old.backend
        )
        network = predict.Model.load(surfaces / "context")
        cfg, key = rule(surfaces / "geometry.json", network.meta["dev"])
        maps = {
            "learned": Mapper("context", network, threshold=0.45, elevation=0.091),
            "fused": Mapper("fused"),
            "tuned": Mapper("tuned", rule=cfg),
        }
        identities = dict(
            prior=old.motion.identity,
            wheels=old.corrections["height"].identity,
            rolling=motion.identity,
            rolling_height=correction.identity,
            contour=network.identity,
            geometry=key,
        )
        settings = Settings(
            reserve=0.05,
            speed=0.915,
            levels=2,
            reward=9.0,
            check_first=True,
            native=native,
        )
        return cls(dict(previous=old, rolling=current), maps, identities, settings)

    def trial(self, course, arm, session, *, retain=False):
        from .experiment import attempt

        spec = ARMS[arm]
        mapper = self.maps[spec.mapper] if spec.mapper else None
        return attempt(
            course,
            spec.policy,
            self.controls[spec.motion],
            controller=spec.controller,
            cfg=self.settings,
            mapper=mapper,
            retain=retain,
            session=session,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    print(freeze(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
