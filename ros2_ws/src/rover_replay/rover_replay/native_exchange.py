"""Read a trusted local SQLite recording using installed ROS type support.

No ROS context, middleware discovery, node, publisher, action client or playback.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from .exchange import TOPICS, PREFIX
from .exchange_check import Audit, require
from .records import Profile, digest, parse


def roundtrip(msg):
    from rclpy.serialization import deserialize_message, serialize_message

    buf = serialize_message(msg)
    require(deserialize_message(buf, type(msg)) == msg, "native CDR round trip")
    return len(buf)


def check_action(cls, transcript):
    from builtin_interfaces.msg import Duration

    goal = dict(transcript["goal"])
    goal["timeout"] = Duration(**goal["timeout"])
    parts = [cls.Goal(**goal)]
    parts.extend(cls.Feedback(**item["fields"]) for item in transcript["feedback"])
    if transcript["result"] is not None:
        parts.append(cls.Result(**transcript["result"]))
    return dict(parts=len(parts), cdr_bytes=sum(roundtrip(part) for part in parts))


def native_check(folder: Path, profile: Profile):
    from geometry_msgs.msg import PoseStamped
    from rover_interfaces.action import ExecuteTask
    from rover_interfaces.msg import (
        Intent,
        Decision,
        TaskEvidence,
        MissionState,
        Feedback,
        Observation,
    )
    from rclpy.serialization import deserialize_message

    types = dict(
        intent=Intent,
        decision=Decision,
        evidence=TaskEvidence,
        mission=MissionState,
        feedback=Feedback,
        observation=Observation,
        local=PoseStamped,
        **{"global": PoseStamped},
    )
    receipt = parse((folder / "receipt.json").read_bytes())
    files = {"review/review.db3", "review/metadata.yaml", "journal.jsonl", "task.json"}
    require(
        receipt["schema"] == "rover-exchange-v1"
        and receipt["storage"] == "sqlite3"
        and receipt["scope"] == "synthetic"
        and receipt["profile"] == profile.sha256
        and set(receipt["files"]) == files,
        "unexpected recording",
    )
    for key in files:
        path = folder / key
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size <= 256_000_000
            and digest(path.read_bytes()) == receipt["files"][key],
            "exchange artifact",
        )
    task = parse((folder / "task.json").read_bytes())
    audit = Audit(profile, (folder / "journal.jsonl").read_bytes())
    require(receipt["run_id"] == audit.run.run_id, "receipt binding")
    uri = (folder / "review/review.db3").resolve().as_uri() + "?mode=ro&immutable=1"
    seen = set()
    with closing(sqlite3.connect(uri, uri=True)) as db:
        channels = {}
        for key, name, typename, codec in db.execute(
            "SELECT id,name,type,serialization_format FROM topics"
        ):
            tag = name.removeprefix(PREFIX)
            require(
                name.startswith(PREFIX)
                and tag in types
                and name not in seen
                and codec == "cdr"
                and TOPICS[tag] == typename,
                "channel contract",
            )
            channels[key] = (name, typename, types[tag])
            seen.add(name)
        size = 0
        for key, t, buf in db.execute(
            "SELECT topic_id,timestamp,data FROM messages ORDER BY timestamp,id"
        ):
            require(key in channels and 0 < len(buf) <= 65536, "unexpected message")
            name, typename, kind = channels[key]
            message = deserialize_message(buf, kind)
            audit.accept(name, typename, t, message)
            size += len(buf)
    metrics = audit.finish(task)
    require(
        all(receipt[key] == value for key, value in metrics.items())
        and seen == {PREFIX + k for k in metrics["counts"]},
        "receipt mismatch",
    )
    return dict(
        scope="offline-cdr",
        run_id=audit.run.run_id,
        action=check_action(ExecuteTask, task),
        cdr_bytes=size,
        **metrics,
    )
