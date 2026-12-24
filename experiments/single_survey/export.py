"""Convert the frozen numeric estimators to small, fixed-shape ONNX graphs."""

from __future__ import annotations
import argparse
from pathlib import Path

from hazard_map import features, predict
from rover_replay.records import canonical, digest, seal
from . import select


def graph(net):
    import onnx
    from onnx import helper as g, TensorProto as T, numpy_helper

    def tensor(name, shape):
        return g.make_tensor_value_info(name, T.FLOAT, [1, *shape])

    weights = [
        numpy_helper.from_array(net.params[k], name=k) for k in sorted(net.params)
    ]
    nodes = []
    _, rates = predict.ARCH[net.kind]
    x = "evidence"
    for j, d in enumerate(rates):
        if j % 2 == 1:
            skip = x
        layer = "blocks." + str(j)
        args = [x, layer + ".weight", layer + ".bias"]
        z = "conv" + str(j)
        nodes.append(
            g.make_node(
                "Conv", args, [z], kernel_shape=[3, 3], dilations=[d, d], pads=[d] * 4
            )
        )
        if j > 0 and j % 2 == 0:
            add = "add" + str(j)
            nodes.append(g.make_node("Add", [z, skip], [add]))
            z = add
        x = "activation" + str(j)
        nodes.append(g.make_node("Relu", [z], [x]))
    nodes.append(
        g.make_node(
            "Conv", [x, "head.weight", "head.bias"], ["surface"], kernel_shape=[1, 1]
        )
    )
    definition = g.make_graph(
        nodes,
        "terrain_contour",
        [tensor("evidence", features.SHAPE)],
        [tensor("surface", (2, *features.PLAN))],
        weights,
    )
    result = g.make_model(
        definition,
        producer_name="rover-lab",
        opset_imports=[g.make_opsetid("", 13)],
        ir_version=8,
    )
    g.set_model_props(
        result, {"arm": net.meta["arm"], "model": net.identity, "scope": "synthetic"}
    )
    onnx.checker.check_model(result, full_check=True)
    return result.SerializeToString(deterministic=True)


def export(folder, out, *, pilot=False, verify=False):
    import onnx

    def publish(name, raw):
        if verify:
            if (out / name).read_bytes() != raw:
                raise ValueError("changed graph " + name)
        else:
            seal(out / name, raw)

    selection, models, key = select.load(folder, pilot)
    artifacts = {}
    for arm, net in models.items():
        blob = graph(net)
        publish(arm + ".onnx", blob)
        artifacts[arm] = dict(
            model=net.identity, graph=digest(blob), threshold=net.threshold
        )
    doc = dict(
        format="one-depth-onnx-1",
        scope="synthetic",
        pilot=pilot,
        selection=key,
        selected=selection["selected"],
        artifacts=artifacts,
        onnx=onnx.__version__,
        generator=digest(Path(__file__).read_bytes()),
    )
    raw = canonical(doc) + b"\n"
    publish("graphs.json", raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
