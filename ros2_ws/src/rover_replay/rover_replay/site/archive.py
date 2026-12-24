"""Immutable offline site evidence with digest-checked, resumable writes."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import re

from ..records import canonical, digest, finite, identifier, natural, parse, seal
from . import ambient
from .quality import AZIMUTHS, ROLES, VIEWS, encode, panorama, photo, valid_camera

SCHEMA = "landscape-v1"


def _fields(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys.split()):
        raise ValueError("unexpected_fields")


def _name(x):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,62}", identifier(x)) or x.endswith("."):
        raise ValueError("portable_name")
    return x


def _core(obj):
    _fields(
        obj, "schema run site epoch revision subject operator profile camera captures"
    )
    if (
        obj["schema"] != SCHEMA
        or not isinstance(obj["captures"], list)
        or len(obj["captures"]) > len(ROLES)
    ):
        raise ValueError("source_schema")
    for key in ("run", "site", "subject"):
        _name(obj[key])
    for key in ("operator", "profile"):
        identifier(obj[key])
    natural(obj["epoch"], 1)
    natural(obj["revision"], 1)
    valid_camera(obj["camera"])


def _read(path):
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(path)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 32 * 1024 * 1024
    ):
        raise ValueError("invalid_attachment")
    return path.read_bytes()


def _raw(data, capture, role):
    obj = parse(data)
    if (
        role == "ambient"
        and isinstance(obj, dict)
        and obj.get("format") == ambient.FORMAT
    ):
        return ambient.evaluate(obj, capture)
    _fields(obj, "run site subject epoch capture ms values")
    if any(
        type(obj[k]) is not type(capture[k]) or obj[k] != capture[k]
        for k in obj
        if k != "values"
    ):
        raise ValueError("cross_site_reading")
    raw = obj["values"]
    if not isinstance(raw, dict):
        raise ValueError("values_object")
    needed = (
        "latitude_deg longitude_deg elevation_m datum horizontal_accuracy_m vertical_accuracy_m"
        if role == "fix"
        else "sensor calibration quantity value unit uncertainty quality"
    ).split()
    if set(raw) - set(needed):
        raise ValueError("unexpected_quantity")
    values = {k: raw.get(k) for k in needed}
    flags = [f"missing_{k}" for k in needed if k not in raw]
    if role == "fix":
        lat, lon, z, datum, h, v = (
            values[k]
            for k in (
                "latitude_deg",
                "longitude_deg",
                "elevation_m",
                "datum",
                "horizontal_accuracy_m",
                "vertical_accuracy_m",
            )
        )
        if not finite(lat, lon, z) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            flags.append("coordinates")
        if not isinstance(datum, str) or not datum.strip():
            flags.append("datum")
        if not finite(h, v) or min(h, v) <= 0:
            flags.append("accuracy")
    else:
        if (
            values["quantity"] != "ambient_temperature"
            or values["unit"] != "degC"
            or not finite(values["value"], values["uncertainty"])
            or values["uncertainty"] <= 0
            or values["quality"] != "measured"
        ):
            flags.append("ambient_reading")
        if values["sensor"] != capture["source"]:
            flags.append("source_mismatch")
        for key in ("sensor", "calibration"):
            try:
                identifier(values[key])
            except ValueError:
                flags.append(key)
    return dict(values=values, flags=flags)


@dataclass(frozen=True)
class Record:
    manifest: dict
    assets: dict[str, bytes]
    fingerprint: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "fingerprint", digest(canonical(self.manifest)))


def prepare(path):
    """Inspect a single directory. Each source file stays byte-for-byte intact."""
    if not path.is_dir() or path.is_symlink():
        raise ValueError("visit_directory")
    metadata = _read(path / "site.json")
    obj = parse(metadata)
    _core(obj)
    scoped = {k: obj[k] for k in ("run", "site", "subject", "epoch")}
    quality = {}
    frames = {}
    captures = {}
    attachments = {"metadata": metadata}
    seen_identity = set()
    seen_paths = {"site.json"}
    times = []
    for c in obj["captures"]:
        _fields(
            c,
            "run site subject epoch capture role ms source file sha256 heading_deg reference_deg",
        )
        if any(type(c[k]) is not type(v) or c[k] != v for k, v in scoped.items()):
            raise ValueError("cross_site_capture")
        code = _name(c["capture"])
        role = c["role"]
        file = _name(c["file"])
        if (
            role not in ROLES
            or role in captures
            or code in seen_identity
            or file in seen_paths
        ):
            raise ValueError("duplicate_or_unknown_capture")
        seen_identity.add(code)
        seen_paths.add(file)
        times.append(natural(c["ms"]))
        identifier(c["source"])
        raw = _read(path / file)
        if digest(raw) != c["sha256"] or not raw:
            raise ValueError("source_digest")
        if role in VIEWS:
            if c["source"] != obj["camera"]["camera"]:
                raise ValueError("wrong_camera")
            image, quality[role] = photo(
                raw, role, obj["camera"], c["heading_deg"], c["reference_deg"]
            )
            if role in AZIMUTHS and not quality[role]["flags"]:
                frames[role] = (image, c["heading_deg"])
        else:
            quality[role] = _raw(raw, c, role)
        captures[role] = c
        attachments[role] = raw
    flags = [f"{role}.{f}" for role in sorted(quality) for f in quality[role]["flags"]]
    flags.extend(f"{role}.missing" for role in ROLES if role not in quality)
    if times and max(times) - min(times) > 1800000:
        flags.append("capture_span")
    if "fix" in captures and any(
        abs(captures[role]["ms"] - captures["fix"]["ms"]) > 120000 for role in captures
    ):
        flags.append("fix_age")
    pano = panorama(frames, obj["camera"])
    if pano is not None:
        attachments["panorama"] = encode(pano)
    else:
        flags.append("panorama.incomplete")
    manifest = dict(
        **{k: v for k, v in obj.items() if k != "captures"},
        captures=captures,
        quality=quality,
        flags=sorted(flags),
        complete=not flags,
        assets={
            k: dict(sha256=digest(v), bytes=len(v)) for k, v in attachments.items()
        },
    )
    return Record(manifest, attachments)


def _directory(root, *parts):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("root_alias")
    for part in parts:
        root = root / part
        if root.is_symlink():
            raise ValueError("directory_alias")
    return root


def _manifest(root, m):
    return (
        _directory(
            root,
            "runs",
            _name(m["run"]),
            "visits",
            _name(m["site"]),
            str(natural(m["revision"], 1)),
        )
        / "manifest.json"
    )


def _asset(root, h):
    if not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h):
        raise ValueError("object_digest")
    return _directory(root, "assets", h[:2]) / h


def _plan(root, record):
    m = record.manifest
    if digest(canonical(m)) != record.fingerprint or set(m["assets"]) != set(
        record.assets
    ):
        raise ValueError("attachment_set")
    claims = _directory(root, "runs", _name(m["run"]), "claims")
    # The run cannot quietly change clocks or ownership.
    header = {k: m[k] for k in ("schema", "run", "epoch", "operator", "profile")}
    yield claims / "run.json", canonical(header)
    card = digest(canonical([m["camera"]["camera"], m["camera"]["version"]]))
    yield claims / ("camera-" + card + ".json"), canonical(m["camera"])
    key = digest(canonical([m["site"], m["revision"]]))
    yield (
        claims / ("revision-" + key + ".json"),
        canonical(dict(sha256=record.fingerprint)),
    )
    yield (
        claims / ("subject-" + _name(m["subject"]) + ".json"),
        canonical(dict(site=m["site"])),
    )
    for role, c in sorted(m["captures"].items()):
        data = record.assets[role]
        if digest(data) != c["sha256"]:
            raise ValueError("attachment_conflict")
        if role == "ambient":
            packet = parse(data)
            quality = m["quality"][role]
            if not isinstance(packet, dict):
                raise ValueError("ambient packet")
            if packet.get("format") == ambient.FORMAT:
                for name, payload in ambient.claims(packet, c, quality):
                    yield claims / (name + ".json"), payload
                issues = {"ambient." + flag for flag in quality["flags"]}
                recorded = {k for k in m["flags"] if k.startswith("ambient.")}
                if issues != recorded or m["complete"] is not (not m["flags"]):
                    raise ValueError("inconsistent ambient status")
            elif "instrument" in quality:
                raise ValueError("missing ambient sources")
        yield claims / ("capture-" + _name(c["capture"]) + ".json"), canonical(c)
        # A second local name cannot turn a prior site's frame into a new view.
        yield (
            claims / ("bytes-" + digest(data) + ".json"),
            canonical(dict(site=m["site"], role=role, subject=m["subject"])),
        )
    for role, data in sorted(record.assets.items()):
        ref = m["assets"][role]
        if ref != {"sha256": digest(data), "bytes": len(data)}:
            raise ValueError("broken_reference")
        yield _asset(root, ref["sha256"]), data
    # Readers use this single atomic publication as the commit point.
    yield _manifest(root, m), canonical(m)


def publish(root, record, *, interrupt_after=None):
    steps = list(_plan(root, record))
    for i, (path, data) in enumerate(steps):
        if interrupt_after is not None and i == natural(interrupt_after):
            raise InterruptedError("injected_interruption")
        created = seal(path, data)
    return created


def read(root, run, site, revision=1):
    expected = dict(run=_name(run), site=_name(site), revision=natural(revision, 1))
    m = parse(_read(_manifest(root, expected)))
    if not all(m[k] == v for k, v in expected.items()) or m["schema"] != SCHEMA:
        raise ValueError("wrong_visit")
    if set(m["assets"]) - set((*ROLES, "panorama", "metadata")):
        raise ValueError("unknown_asset")
    assets = {
        role: _read(_asset(root, ref["sha256"])) for role, ref in m["assets"].items()
    }
    record = Record(m, assets)
    for path, data in _plan(root, record):
        if _read(path) != data:
            raise ValueError("archive_conflict")
    obj = parse(assets["metadata"])
    _core(obj)
    if {k: m[k] for k in obj if k != "captures"} != {
        k: v for k, v in obj.items() if k != "captures"
    } or {c["role"]: c for c in obj["captures"]} != m["captures"]:
        raise ValueError("metadata_mismatch")
    return record
