"""Convert the selected stereo checks to fixed-size CPU graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, seal
from single_survey import export as survey

from . import select


def export(folder, out, *, pilot=False, verify=False):
    import onnx

    def publish(name, raw):
        if verify:
            if (out / name).read_bytes() != raw:
                raise ValueError("different stereo graph")
        else:
            seal(out / name, raw)

    _, models, key = select.load(folder, pilot)
    graphs = {}
    for name, m in models.items():
        blob = survey.graph(m.net)
        publish(name + ".onnx", blob)
        graphs[name] = dict(model=m.net.identity, graph=digest(blob))
    data = (
        canonical(
            dict(
                format="stereo-height-onnx-1",
                scope="synthetic",
                selection=key,
                pilot=pilot,
                graphs=graphs,
                onnx=onnx.__version__,
                generator=digest(Path(survey.__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    publish("graphs.json", data)
    return digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
