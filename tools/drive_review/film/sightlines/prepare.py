"""Pack pinned, synthetic witness exposures and geometry for a read-only review."""

from __future__ import annotations

import argparse
from base64 import b64encode
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zlib

import cv2 as cv
import numpy as np

from release_reference import fixture as reference
from sightlines.decode import LIMIT
from table_witness import fixture as plate, measure as marks
from witness_layout import fixture as layout, occlusion

REPORT = "03f28962f17fe2910fe136ec626e8db428c62ae3f0a50c97bf6b35073935a880"
SERVO = "2a81a4df1dfa360b0098c38fab31727d24deb103e4f83906f1a9061d49ed5a4e"
BOUND = "f2d59717b5f97a59a0d649d1e14a3f402e0a92d1f018a51f8540b672517d98b3"
LAYOUT_SET = "fd58c6b84625486309e05e05f03014284ee0f705d383fd9a8f5e3a83b0d2b8b4"
SIDE_SET = "93d888b39bdfb2b7e8fce88a9f723549e9fafcae36b8166315d7c6a3bd6bd568"
SERVO_SET = "396ea17e6f6df0d132d2b06b330c73fa2ecd758b78f20083b6ca10c8569a0078"


def checked(parent, name, code):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("unsafe evidence name")
    path = parent / name
    if path.is_symlink():
        raise ValueError("expected a regular evidence file")
    data = path.read_bytes()
    if sha256(data).hexdigest() != code:
        raise ValueError(f"changed evidence {name}")
    return data


def read(parent, name, code):
    return json.loads(checked(parent, name, code))


def synthetic(row):
    if (
        row["scope"] != "synthetic"
        or row["approval"] is not False
        or row["pilot"] is not False
    ):
        raise ValueError("expected synthetic non-pilot evidence")
    return row


def vector(values):
    return np.asarray(values, dtype=float).round(10).tolist()


def solid(name, value, origin):
    return dict(
        name=name,
        center=vector((value["center_m"] - origin) * 1000),
        axes=vector(value["rotation"]),
        size=vector(np.array(value["size_m"]) * 1000),
    )


class Album:
    """Keep every 8-bit sample, with lossless delta compression within an eye."""

    def __init__(self):
        self.images = {}
        self.bases = {}

    def add(self, path, name, code, group, raw=None):
        png = checked(path, name, code)
        view = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_UNCHANGED)
        if view.dtype != np.uint8 or view.shape != (640, 640):
            raise ValueError("expected a monochrome 640 px exposure")
        if raw is not None and view.tobytes() != raw:
            raise ValueError("preview differs from the exposure")
        key = sha256(view.tobytes()).hexdigest()
        if key not in self.images:
            parent = None
            data = zlib.compress(view.tobytes(), 9)
            if group in self.bases:
                prev, base = self.bases[group]
                delta = zlib.compress((view ^ base).tobytes(), 9)
                if len(delta) < len(data):
                    parent, data = prev, delta
            else:
                self.bases[group] = (key, view)
            self.images[key] = dict(
                parent=parent, bytes=b64encode(data).decode("ascii")
            )
        return key


def optics(camera):
    axes = np.array(camera["rotation"])
    eye = -axes.T @ np.array(camera["translation_m"]) * 1000
    if camera["principal_px"] != [79.5, 79.5] or camera["focal_px"] != 178:
        raise ValueError("changed optical model")
    return dict(origin=vector(eye), axes=vector(axes), focal=4 * camera["focal_px"])


def real_geometry(row, name):
    seed = row["scene"]["seed"]
    centers = row["layout_mm"]
    kind = row.get("condition", "nominal")
    if isinstance(centers, dict):
        centers = centers[name]
    elif name in ("coupled", "common"):
        kind = "coupled"
    centers = tuple(tuple(v) for v in centers)
    if kind not in ("nominal", "shared", "both", "coupled"):
        raise ValueError("unknown physical intervention")
    corners = layout.locations(seed, "nominal" if kind == "both" else kind, centers)
    cameras = plate.surveyed()
    if name == "moved":
        angle = row["yaw_intervention_rad"]
        center = reference.B.ORIGIN_MM[:2]
        change = marks.Change(
            tuple(marks.Change(yaw_rad=angle).apply(center) - center), angle
        )
        cameras = [plate.shift(cam, change) for cam in cameras]
    return cameras, corners


def capture(path, row, name, album):
    src = row["observations"][name]
    servo = "result" in src
    folder = src["capture_folder"]
    if folder != row["id"] + "-" + name or (path / folder).is_symlink():
        raise ValueError("changed exposure folder")
    root = path / folder
    packet = read(root, "capture.json", src["capture_sha256"])
    field = "tracking" if servo else "reference"
    instrument = read(
        root, "tracking.json" if servo else "witness.json", src[field + "_sha256"]
    )
    report = read(root, "review.json", src["review_sha256"])
    which = "result" if servo else "review"
    # The compact episode omits the per-lens detections from the hashed report.
    original = report[which]
    detected = None
    if not servo:
        detected = [
            [dict(code=m["code"], pixels=m["pixels"]) for m in view["marks"]]
            for view in original["views"]
        ]
        original = dict(original, views=None)
    if (
        packet["source"] != "synthetic"
        or instrument["source"] != "synthetic"
        or report["approval"] is not False
        or original != src[which]
        or report["marker_mm"] != row["marker_world_mm"]
        or report[field + "_sha256"] != src[field + "_sha256"]
        or report["capture_sha256"] != src["capture_sha256"]
        or instrument["capture_sha256"] != src["capture_sha256"]
        or packet["now_ms"] != row["followup"][-1]["ms"]
    ):
        raise ValueError("capture, instrument and decision disagree")
    checked(root, "depth.f32", packet["sha256"])
    if name != "moved" and packet["sha256"] != row["measured"]["depth"]:
        raise ValueError("unexpected depth change")
    cameras, corners = real_geometry(row, name)
    expected = reference.reported(
        plate.surveyed(), None, row["scene"]["seed"], row.get("condition", "nominal")
    )
    images = []
    for i, (camera, ref, frame) in enumerate(
        zip(packet["cameras"], expected, instrument["frames"], strict=True)
    ):
        if (
            any(
                camera[k] != ref[k]
                for k in (
                    "rotation",
                    "translation_m",
                    "focal_px",
                    "principal_px",
                    "sensor_id",
                )
            )
            or camera["calibration_id"] != frame["calibration_id"]
            or frame["image_ms"] != packet["now_ms"]
        ):
            raise ValueError("unmatched calibration or time")
        raw = checked(root, f"eye{i}.gray", frame["sha256"])
        fname = f"eye{i}.png"
        images.append(
            album.add(root, fname, src["previews"][fname], (row["id"], i), raw)
        )
    review = src[which]
    frames = review["original"]["frames"] if servo else review["frames"]
    policies = (
        ("independent", "history") if servo else ("raw", "witness", "independent")
    )
    tracking = None
    if servo:
        if instrument["feedback"] != review["feedback"]:
            raise ValueError("servo log changed")
        history = review["diagnostics"]["history"]
        samples = instrument["feedback"]["samples"]
        tracking = dict(
            discrepancy=history["discrepancies_mm"],
            votes=history["votes"],
            time=[sample["ms"] - packet["now_ms"] for sample in samples],
            measured=[sample["q_rad"][0] for sample in samples],
            requested=instrument["feedback"]["request"]["yaw_rad"],
        )
    return dict(
        name=name,
        cameras=[optics(c) for c in cameras],
        corners=[vector(corners[k]) for k in range(40, 50)],
        images=images,
        detected=detected,
        tracking=tracking,
        depth=packet["sha256"],
        poses=[
            dict(
                xy=frame["pose"]["xy_mm"],
                distance=frame["distance_mm"],
                arm=frame["arm"]["reason"],
                radius=frame["optical_radius_mm"],
            )
            for frame in frames
        ],
        methods={k: review["methods"][k] for k in policies},
    )


def extra(path, row, album):
    trials = row.get("additional")
    if not trials:
        return None
    probe = trials["request"]
    items = []
    for k in ("repeat", "translated"):
        src = trials["images"][k]
        image = album.add(path, src["file"], src["sha256"], (row["id"], probe["eye"]))
        items.append(
            dict(
                image=image,
                camera=optics(src["camera"]),
                read=trials[k]["readable"],
                error=trials[k]["error_mm"],
            )
        )
    return dict(
        eye=probe["eye"], tag=probe["code"], shift=probe["shift_mm"], views=items
    )


def episode(path, item, album, bound):
    row = synthetic(read(path, item["file"], item["sha256"]))
    if item["id"] != row["id"] or row["radius_m"] != 0.005:
        raise ValueError("different task or radius")
    truth = row["measured"]["truth"]
    origin = np.asarray(row["table_origin_m"])
    last = row["followup"][-1]
    if not truth["settled"] or not truth["supported"] or row["impact"] is not None:
        raise ValueError("expected a settled release")
    solids = [solid(k, v, origin) for k, v in last["boxes"].items()]
    solids.extend(solid(f"block{i}", v, origin) for i, v in enumerate(row["obstacles"]))
    names = (
        ("native", "relocated")
        if "layout_mm" in row and "native" in row["layout_mm"]
        else ("nominal", "moved", "coupled", "common")
    )
    views = [capture(path, row, k, album) for k in names]
    records = (
        []
        if len(names) == 4
        else [
            dict(
                eye=v["eye"],
                tag=v["code"],
                cells=v["cells"],
                bounds=[
                    [r["radius_mm"], r["certified"], r["whole"]] for r in v["bounds"]
                ],
            )
            for case in bound[row["part"]]["records"]
            if case["index"] == row["index"]
            for v in case["measurements"]
        ]
    )
    # The earlier certificate concerns the nominal ink only.
    if row.get("condition") not in ("nominal", "both"):
        records = []
    return dict(
        index=row["index"],
        part=row["part"],
        digest=item["sha256"],
        at=last["ms"],
        goal=vector((row["marker_m"] - origin) * 1000),
        links=vector((np.asarray(row["trace"][-1]["joints_m"]) - origin) * 1000),
        link_time=row["trace"][-1]["ms"],
        marker=row["marker_world_mm"],
        truth=dict(xy=truth["xy_mm"], distance=truth["distance_mm"], hit=truth["hit"]),
        solids=solids,
        views=views,
        bounds=records,
        extra=extra(path, row, album),
        ink=[
            dict(
                tag=v["code"],
                eye=v["eye"],
                total=v["ink"],
                head=v["solids"].get("head", 0),
            )
            for v in row.get("nominal_hidden_ink", {}).get("native", [])
        ]
        if row.get("condition") in ("both", "nominal")
        else [],
    )


def totals(report, servo):
    result = {}
    for part in ("matched", "appearance"):
        g = report["groups"][part]
        table = {}
        for name in (
            ("moved", "coupled", "common") if servo else ("both", "shared", "coupled")
        ):
            t = g["conditions"][name]
            controls = (
                [t["methods"][k] for k in ("independent", "history")]
                if servo
                else [
                    t["layouts"][k]["methods"]["independent"]
                    for k in ("native", "relocated")
                ]
            )
            table[name] = [
                {key: v[key] for key in ("true", "false", "accepted")} for v in controls
            ]
        result[part] = dict(starts=g["starts"], table=table)
    return result


def pack(first, second):
    album = Album()
    report = synthetic(read(first, "report.json", REPORT))
    servo = synthetic(read(second, "report.json", SERVO))
    bound = synthetic(read(first, "occlusion.json", BOUND))
    records = []
    for path, code in (
        (first / "demo", LAYOUT_SET),
        (first / "side", SIDE_SET),
        (second / "demo", SERVO_SET),
    ):
        source = synthetic(read(path, "index.json", code))
        records.extend(
            episode(path, it, album, bound["groups"]) for it in source["episodes"]
        )
    if [r["index"] for r in records] != [122, 118, 70, 127, 83, 143]:
        raise ValueError("changed example order")
    data = Path(__file__).resolve().parents[4] / "experiments/sightlines/data"
    counterfactual = "97033bd4482c93526141d478e7fc9df4ede33b83c3cb7b902abc953b4c2aac2f"
    limits = read(data, "limits.json", LIMIT)
    decoded = read(data, "decode.json", counterfactual)
    if decoded["limits"] != LIMIT:
        raise ValueError("different decoding experiment")
    for episode_row in records:
        for bound_row in episode_row["bounds"]:
            (match,) = [
                row
                for row in limits["items"]
                if row["index"] == episode_row["index"]
                and row["part"] == episode_row["part"]
                and row["eye"] == bound_row["eye"]
                and row["code"] == bound_row["tag"]
            ]
            bound_row["disk"] = match["options"]
        if episode_row["extra"]:
            (ref,) = [
                row
                for row in decoded["items"]
                if row["index"] == episode_row["index"]
                and row["part"] == episode_row["part"]
            ]
            if [ref["digests"][k] for k in ("repeat", "translated")] != [
                view["image"] for view in episode_row["extra"]["views"]
            ]:
                raise ValueError("different extra frames")
    cells = []
    for k in range(40, 50):
        grid = plate.marker(k).reshape(6, 20, 6, 20)[:, 0, :, 0]
        cells.append("".join(str(int(x == 0)) for x in grid.ravel()))
        if cells[-1].count("1") != len(occlusion.black_cells(k, np.eye(4, 3))):
            raise ValueError("unexpected code")
    return dict(
        version=1,
        scope="synthetic",
        approval=False,
        reports=[REPORT, SERVO, BOUND, LIMIT, counterfactual],
        travel=limits["summary"],
        decode=decoded["summary"],
        indices=[LAYOUT_SET, SIDE_SET, SERVO_SET],
        episodes=records,
        cells=cells,
        album=album.images,
        placement=totals(report, False),
        servo=totals(servo, True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layout", type=Path)
    p.add_argument("servo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = pack(args.layout, args.servo)
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(raw) > 12_000_000 or not args.output.name.endswith(".json.gz"):
        raise ValueError("expected a compact .json.gz destination")
    if args.verify:
        if gzip.decompress(args.output.read_bytes()) != raw:
            raise ValueError("changed review")
    else:
        with args.output.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=9, mtime=0))
    print(len(data["episodes"]), len(data["album"]), len(raw), sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
