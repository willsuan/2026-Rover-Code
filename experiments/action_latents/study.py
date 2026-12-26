"""Freeze a complete set of development runs. No held-out readers here."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import fit, forecast

CORE = (
    "sadl",
    "second",
    "third",
    "supervised",
    "plain",
    "variance",
    "sig",
    "pooled",
    "absolute",
    "no_rgb",
    "small",
    "student",
)
GROUPS = {"core": CORE, "blind": ("no_wheels",), "video": ("frozen", "hybrid")}
SUITES = {"primary": ("core", "blind"), "video": ("video",)}


def run(root, folder, output, suite, *, verify=False, pilot=False, precision="fp32"):
    """The two source sets can be locked separately, never re-fit after scoring."""
    if not pilot and precision != "fp32":
        raise ValueError("only full-precision pretraining features for the main lock")
    paths = []
    for group in SUITES[suite]:
        folder_out = output / group
        paths.append(folder_out)
        name = forecast.develop(
            root,
            folder,
            folder_out,
            GROUPS[group],
            video=precision if group == "video" else None,
            verify=verify,
        )
        print(group, name, flush=True)
    return forecast.freeze(
        paths,
        folder,
        output / "selection" / (suite + ".json"),
        verify=verify,
        full=not pilot,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("suite", choices=tuple(SUITES))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    fit.configure("cpu")
    h = run(
        a.root,
        a.models,
        a.out,
        a.suite,
        pilot=a.pilot,
        precision=a.precision,
        verify=a.verify,
    )
    print(a.suite, h, flush=True)


if __name__ == "__main__":
    main()
