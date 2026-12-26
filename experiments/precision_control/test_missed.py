"""A missed pulse is valid only when every sampled endpoint stays below threshold."""

from xml.etree import ElementTree
import pytest
from . import missed as M


def test_fine_clock_and_an_extra_endpoint_cannot_be_interchanged():
    target = {("combined", 5, "precision"): dict(first_ms=1036, peak_n=7.0)}

    def event(k=8, endpoint=0):
        forces = ["0"] * 10
        forces[k] = "7"
        header = ",".join(M.HEADER)
        return f"{header}\ncombined,5,precision,1020,{','.join(forces)},{endpoint}\n".encode()

    data = M.read(event(), target)
    assert len(data) == 1
    svg = ElementTree.fromstring(M.plot(data))
    assert svg.tag.endswith("svg")
    assert "1.020 s" in "".join(svg.itertext())
    with pytest.raises(ValueError, match="window"):
        M.read(event(endpoint=2), target)
    with pytest.raises(ValueError, match="timing"):
        M.read(event(k=9), target)


def test_unsampled_windows_cover_every_missed_strike():
    M.release(M.L.HERE, verify=True)
