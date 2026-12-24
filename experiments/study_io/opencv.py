"""Select and attest the OpenCV parallel setting before measuring any frames."""

from __future__ import annotations

import cv2


def framework():
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("Parallel framework:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def serial():
    """In a dedicated benchmark process, disable OpenCV parallel regions."""
    cv2.setNumThreads(0)
    return verify()


def verify():
    if cv2.getNumThreads() != 1:
        raise RuntimeError("OpenCV did not report serial operation")
    return dict(opencv=cv2.__version__, framework=framework(), requested=0, reported=1)
