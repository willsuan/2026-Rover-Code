"""Raw logger lineage, inverse fit, incomplete visits and immutable bench revisions."""

from copy import deepcopy
from math import sqrt, fsum

import pytest

from rover_replay.instrument_exchange import inspect
from rover_replay.records import parse, canonical, digest
from rover_replay.site import (
    archive,
    ambient as A,
    ambient_fixture as F,
    calibration as C,
    fixture,
    report,
)


def example(fault="none", number=1):
    ref, data, _ = F.exercise(511, number, fault=fault)
    return parse(ref), parse(data), dict(F.scope(511, number), source="bench-probe")


def check(ref, data, cap):
    raw = canonical(ref)
    data["reference_sha256"] = digest(raw)
    return A.evaluate(parse(A.package(raw, canonical(data))), cap)


def test_exact_line_and_common_reference():
    ref, data, cap = example()
    for p in ref["fit"] + ref["before"] + ref["after"]:
        p["counts"] = [round(1000 + 40 * p["reference_c"])] * 9
    for s in data["samples"]:
        s["count"] = 1600
    q = check(ref, data, cap)
    assert not q["flags"] and q["values"]["value"] == 15
    meta = q["instrument"]
    fit = meta["fit"]
    assert fit["counts_per_c"] == 40 and fit["offset_count"] == 1000
    assert fit["fit_residuals_c"] == [0.0] * 5
    assert fit["covariance_center_gain"][1][0] == 0
    v = q["values"]["uncertainty"]
    assert v == pytest.approx(
        sqrt(fsum(u * u for u in meta["derived"]["components_c"].values()))
    )
    assert v > ref["common_u_c"]
    ref["common_u_c"] *= 2
    changed = check(ref, data, cap)
    assert changed["values"]["uncertainty"] ** 2 - v**2 == pytest.approx(3 * 0.045**2)
    assert (
        changed["instrument"]["fit"]["covariance_center_gain"]
        == fit["covariance_center_gain"]
    )
    ref["common_u_c"] = 0.25
    assert "uncertainty" in check(ref, data, cap)["flags"]


def test_future_checks_cannot_refit_line():
    ref, data, cap = example()
    a = check(ref, data, cap)
    ref["after"][1]["counts"] = [v + 37 for v in ref["after"][1]["counts"]]
    b = check(ref, data, cap)
    for k in (
        "fit_counts",
        "center_c",
        "center_count",
        "counts_per_c",
        "covariance_center_gain",
    ):
        assert a["instrument"]["fit"][k] == b["instrument"]["fit"][k]
    assert b["values"]["value"] is None and "drift" in b["flags"]


@pytest.mark.parametrize(
    "fault,flag",
    [
        ("gap", "sample_count"),
        ("duplicate", "sequence"),
        ("delay", "latency"),
        ("period", "period"),
        ("saturation", "saturation"),
        ("error", "status"),
        ("missing", "missing_count"),
        ("range", "range"),
        ("unstable", "unsettled"),
        ("drift", "drift"),
        ("nonlinear", "linearity"),
    ],
)
def test_withhold(fault, flag):
    q = check(*example(fault))
    assert flag in q["flags"] and q["values"]["quality"] == "withheld"
    assert q["values"]["value"] is None and q["values"]["uncertainty"] is None


@pytest.mark.parametrize(
    "k", ["boot", "source", "calibration", "run", "site", "capture", "subject", "epoch"]
)
def test_identity(k):
    ref, data, cap = example()
    data[k] = 88 if k == "epoch" else "other"
    with pytest.raises(ValueError, match="cross_site"):
        check(ref, data, cap)


def test_end_time_and_integer_boundaries():
    ref, data, cap = example()
    cap["ms"] += 1
    assert "capture_time" in check(ref, data, cap)["flags"]
    r = data["samples"][0]
    for k in ("count", "sequence", "ms", "received_ms"):
        with pytest.raises(ValueError):
            check(ref, dict(data, samples=[dict(r, **{k: True})]), cap)
    ref["fit"][0]["counts"][1] = 4096
    with pytest.raises(ValueError):
        C.fit(ref)


def test_malformed_or_changed_calibration():
    ref, data, cap = example()
    with pytest.raises(ValueError, match="changed reference"):
        A.evaluate(parse(A.package(canonical(ref), canonical(data))), cap)
    ref["fit"][2]["reference_c"] = ref["fit"][3]["reference_c"]
    assert "reference_span" in check(ref, data, cap)["flags"]
    ref["fit"][1]["id"] = ref["fit"][0]["id"]
    with pytest.raises(ValueError, match="reused"):
        C.fit(ref)


def test_estimators_causal_lag():
    z = list(A.filters([0.0] * 8 + [1.0] * 10))
    assert all(a["median5"] is None for a in z[:4])
    assert z[8] == dict(raw=1.0, median5=0.0, ema=0.25)
    assert z[9]["median5"] == 0 and z[10]["median5"] == 1
    assert z[8]["ema"] < z[9]["ema"] < z[-1]["ema"] < 1
    assert list(A.filters([0.0] * 8 + [5.0] * 5))[:8] == z[:8]


def test_byte_identity_and_archive_recovery(tmp_path):
    ref, raw, _ = F.exercise(511, 1)
    packet = A.package(ref + b"\r\n", raw)
    assert A.unpack(parse(packet)) == (ref + b"\r\n", raw)
    folder = tmp_path / "visits"
    for i in (1, 2):
        src = tmp_path / f"src-{i}"
        fixture.visit(src, 511, i, ambient_packet=F.packet(511, i))
        r = archive.prepare(src)
        with pytest.raises(InterruptedError):
            archive.publish(folder, r, interrupt_after=16)
        with pytest.raises(FileNotFoundError):
            archive.read(folder, "virtual-511", f"station-{i}")
        assert archive.publish(folder, r)
        assert not archive.publish(folder, r)
        a = archive.read(folder, "virtual-511", f"station-{i}")
        assert a == r
        result = inspect(folder, "virtual-511", f"station-{i}")["reading"]
        assert result["value"] == a.manifest["quality"]["ambient"]["values"]["value"]
        assert result["raw_artifact_key"] == digest(a.assets["ambient"])
        assert b"combined standard uncertainty" in report.html([a])


@pytest.mark.parametrize("change", ["sequence", "reference"])
def test_cannot_relabel_a_trace_or_mutate_certificate(tmp_path, change):
    folder = tmp_path / "archive"
    fixture.visit(tmp_path / "a", 511, 1, ambient_packet=F.packet(511, 1))
    archive.publish(folder, archive.prepare(tmp_path / "a"))

    def forged(key):
        ref, raw, _ = F.exercise(511, 2, key)
        data = parse(raw)
        if change == "sequence":
            for s in data["samples"]:
                s["sequence"] -= 100
        else:
            ref += b"\n"
            data["reference_sha256"] = digest(ref)
        return A.package(ref, canonical(data))

    fixture.visit(tmp_path / "b", 511, 2, ambient_packet=forged)
    with pytest.raises(ValueError, match="immutable artifact"):
        archive.publish(folder, archive.prepare(tmp_path / "b"))
    with pytest.raises(FileNotFoundError):
        archive.read(folder, "virtual-511", "station-2")


def test_rehashed_value_and_software_flags(tmp_path):
    fixture.visit(
        tmp_path / "src", 511, 1, ambient_packet=F.packet(511, 1, fault="gap")
    )
    a = archive.prepare(tmp_path / "src")
    assert not a.manifest["complete"]
    archive.publish(tmp_path / "archive", a)
    assert inspect(tmp_path / "archive", "virtual-511", "station-1")["reading"] is None
    assert b"Value withheld" in report.html([a])
    forged = deepcopy(a.manifest)
    forged["quality"]["ambient"]["values"]["value"] = 15.0
    with pytest.raises(ValueError, match="calculation"):
        archive.publish(tmp_path / "other", archive.Record(forged, a.assets))
    forged = deepcopy(a.manifest)
    forged.update(complete=True, flags=[])
    with pytest.raises(ValueError, match="inconsistent ambient"):
        archive.publish(tmp_path / "another", archive.Record(forged, a.assets))


def test_cli_originals_and_supplied_value_opt_out(tmp_path, capsys):
    from rover_replay.cli import main

    def cli(*args):
        return main(["site", *map(str, args)])

    visit = tmp_path / "from-counts"
    assert cli("demo", visit, "--calibrated") == 0
    capsys.readouterr()
    src = visit / "sources" / "station-1" / "ambient.json"
    raw = tmp_path / "originals"
    assert cli("unpack", src, raw) == 0
    assert (
        cli(
            "ambient",
            raw / "reference.json",
            raw / "acquisition.json",
            tmp_path / "ambient.json",
        )
        == 0
    )
    assert src.read_bytes() == (tmp_path / "ambient.json").read_bytes()
    assert parse(capsys.readouterr().out)["capture"]["sha256"] == digest(
        src.read_bytes()
    )
    other = tmp_path / "legacy"
    assert cli("demo", other) == 0
    capsys.readouterr()
    assert (
        cli("check", other / "archive", "virtual-789", "station-1", "--calibrated") == 2
    )
    assert parse(capsys.readouterr().out)[0]["flags"] == [
        "ambient.calibration_unavailable"
    ]
    assert b"No original logger counts" in (other / "index.html").read_bytes()
