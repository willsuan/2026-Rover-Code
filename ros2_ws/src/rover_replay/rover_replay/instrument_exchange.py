"""Read the immutable visit, verify its raw telemetry, optionally test ROS CDR.

One record covers an ambient temperature reading. GNSS accuracy and the raw
fix stay with the visit. They do not become a second independent instrument.
"""

from __future__ import annotations

from .exchange_check import require
from .records import canonical, digest, natural
from .site.archive import read, _raw


def native(fields):
    """Use installed message types, without a ROS context or a graph."""
    from builtin_interfaces.msg import Time
    from rover_interfaces.msg import SiteReading
    from std_msgs.msg import Header
    from .native_exchange import roundtrip

    args = dict(fields)
    header = args.pop("header")
    args["header"] = Header(stamp=Time(**header["stamp"]), frame_id=header["frame_id"])
    return roundtrip(SiteReading(**args))


def inspect(root, run, site, revision=1, *, cdr=False):
    record = read(root, run, site, revision)
    m = record.manifest
    flags = list(m["flags"])
    require(type(m["complete"]) is bool and m["complete"] == (not flags), "site status")
    keys = {}
    checked = {}
    for role in ("ambient", "fix"):
        if role not in m["captures"]:
            require(
                role + ".missing" in flags and role not in record.assets, "missing flag"
            )
            continue
        cap = m["captures"][role]
        data = record.assets[role]
        result = _raw(data, cap, role)
        require(
            canonical(result) == canonical(m["quality"][role]), "instrument manifest"
        )
        require(
            all(role + "." + f in flags for f in result["flags"]),
            "missing telemetry flag",
        )
        checked[role] = result["values"]
        keys[role] = digest(data)
    if "fix" in checked and "ambient" in checked:
        delta = abs(m["captures"]["ambient"]["ms"] - m["captures"]["fix"]["ms"])
        require(delta <= 120000 or "fix_age" in flags, "fix age")
    receipt = dict(
        schema="site-exchange-v1",
        scope="offline-visit",
        run_id=run,
        site_id=site,
        revision=revision,
        manifest_sha256=record.fingerprint,
        raw=keys,
        flags=flags,
        reading=None,
        native_bytes=None,
    )
    # Preserve every missing/invalid record explicitly, never fill values.
    if flags:
        return receipt
    c = m["captures"]["ambient"]
    v = checked["ambient"]
    seconds, remainder = divmod(natural(c["ms"], 0, 2**31 * 1000 - 1), 1000)
    fields = dict(
        header=dict(
            stamp=dict(sec=seconds, nanosec=remainder * 1_000_000),
            frame_id="",
        ),
        run_id=run,
        clock_epoch=m["epoch"],
        site_id=site,
        sample_id=m["subject"],
        instrument_id=v["sensor"],
        calibration_id=v["calibration"],
        observation_id=c["capture"],
        raw_artifact_key=keys["ambient"],
        quantity=v["quantity"],
        unit=v["unit"],
        value=float(v["value"]),
        standard_uncertainty=float(v["uncertainty"]),
        valid=True,
        flags=[],
    )
    receipt["reading"] = fields
    if cdr:
        receipt["native_bytes"] = native(fields)
    return receipt
