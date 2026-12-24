from pathlib import Path

import pytest
import pipe_compare as bench


def test_disconnected_handoff_loss_and_held_receiver(tmp_path):
    pulse = pytest.importorskip("_rover_pulse")
    exe = Path(pulse.__file__).with_name("pipe_capture")
    if not exe.exists():
        pytest.skip("requires the POSIX pipe capture executable")
    for fault in ("drop", "stall"):
        folder = tmp_path / fault
        record = bench.capture(exe, folder, 1, fault)
        assert bench.verify(folder) == record
        for report in record["reports"].values():
            assert not report["complete_and_within_bounds"]
            if fault == "drop":
                assert report["lost"] == 1
            else:
                assert report["lost"] == 0
                assert report["issues"]["miss"] >= 1
                assert report["admitted_before_inhibit"] <= 5
                assert report["delivery_upper_ns"]["max"] >= 65_000_000

    path = tmp_path / "drop" / "staged50.txt"
    path.write_bytes(
        path.read_bytes().replace(b"pipe-staged-drop", b"pipe-staged-clean")
    )
    with pytest.raises(ValueError, match="wrong handoff run"):
        bench.verify(tmp_path / "drop")
