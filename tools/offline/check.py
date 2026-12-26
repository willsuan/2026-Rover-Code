"""Run and audit local rover tests without ROS, field devices or a running simulator."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
MODULES = {
    "completion_cpu": "_completion_cpu",
    "contact_sampling": "_contact_sampling",
    "corridor_sweep": "_corridor_sweep",
    "future_inputs": "_future_inputs",
    "ground_alignment": "_ground_alignment",
    "lease_v3": "_rover_pulse",
    "rate_sampler": "_rate_sampler",
    "ray_visibility": "_ray_visibility",
    "recorded_motion": "_recorded_motion",
    "response_native": "_camera_response",
    "stereo_bearing": "_stereo_bearing",
    "stereo_native": "_stereo_mlp",
    "stereo_preview": "_stereo_preview",
    "stereo_window": "_stereo_window",
    "stereo_mapping": "_mapping_cpu",
    "stereo_patch": "_stereo_patch",
    "surface_checks": "_surface_checks",
    "swept_clearance": "_swept_clearance",
    "survey_native": "_survey_native",
    "terrain_native": "_rover_astar",
    "world_native": "_rover_motion",
}
PATHS = (
    "experiments",
    "ros2_ws/src/rover_replay",
    "ros2_ws/src/perception",
    "tools/rover_lab",
    "tools",
)
SMOKE = (
    "tools/offline/test_check.py",
    "ros2_ws/src/rover_replay/test/test_core.py",
    "ros2_ws/src/rover_replay/test/test_lease.py",
    "ros2_ws/src/rover_replay/test/test_site.py",
    "ros2_ws/src/rover_replay/test/test_direction_check.py",
    "ros2_ws/src/rover_replay/test/test_rate_stream.py",
    "tools/rover_lab/test_post_replay.py",
    "tools/rover_lab/test_extract_post_bag.py",
    "tools/rover_lab/test_receipt_timing.py",
    "experiments/single_survey/test_projection.py",
    "experiments/study_io/test_blocks.py",
)
FULL = (
    "tools/offline",
    "ros2_ws/src/rover_replay/test",
    "tools/rover_lab",
    "tools/drive_review",
    "experiments",
)
BASE = ("pytest", "numpy", "opencv-python-headless", "rosbags")
EXTRA = ("pybind11", "mujoco", "torch", "onnx", "protobuf")
THREADS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)
NATIVE_TESTS = {
    "sampling",
    "footprint",
    "registration",
    "elimination",
    "lease_boundaries",
    "cadence_boundaries",
    "lease_parity",
    "device_boundaries",
    "device_parity",
    "cadence_oversize",
    "pipe_capture_oversize",
    "recurrent",
    "projection",
    "survey_geometry",
    "motion",
    "recorded_motion",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version():
    if not (ROOT / ".git").exists():
        return None

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return dict(
        revision=git("rev-parse", "HEAD"), changed=bool(git("status", "--porcelain"))
    )


def setup(out, full, tables=None):
    env = os.environ.copy()
    for name in (
        "PYTHONHOME",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "DRIVE_TABLES",
        "CMAKE_PREFIX_PATH",
    ):
        env.pop(name, None)
    if tables is not None:
        if not full or not tables.is_dir():
            raise ValueError("supply a DRIVE table folder only with full")
        env["DRIVE_TABLES"] = str(tables.resolve())
    dirs = [out / "build" / k for k in MODULES] if full else []
    dirs.extend(ROOT / p for p in PATHS)
    env.update({k: "1" for k in THREADS})
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, dirs)),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return env


def stage(out, env, name, cmd):
    print(name, flush=True)
    start = time.perf_counter()
    path = out / (name + ".log")
    with path.open("xb") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    if p.returncode:
        print(
            "\n".join(path.read_text(errors="replace").splitlines()[-25:]),
            file=sys.stderr,
        )
        raise RuntimeError(f"{name} failed, see {path}")
    return dict(seconds=round(time.perf_counter() - start, 3), log=sha(path))


def compile_native(out, env, jobs):
    # Use the executing interpreter for both bindings and embedded CTest scripts.
    import pybind11

    mj = importlib.util.find_spec("mujoco")
    if mj is None or not mj.origin:
        raise ValueError("missing MuJoCo installation")
    build = out / "build"
    config = [
        "cmake",
        "-S",
        str(ROOT / "tools/offline"),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
        "-DPython_EXECUTABLE=" + sys.executable,
        "-DPython3_EXECUTABLE=" + sys.executable,
        "-Dpybind11_DIR=" + pybind11.get_cmake_dir(),
        "-DMUJOCO_DIR=" + str(Path(mj.origin).parent),
    ]
    tasks = [
        ("configure", config),
        ("build", ["cmake", "--build", str(build), "--parallel", str(jobs)]),
        (
            "native",
            [
                "ctest",
                "--test-dir",
                str(build),
                "--output-on-failure",
                "--output-junit",
                str(out / "native.xml"),
            ],
        ),
    ]
    log = {k: stage(out, env, k, cmd) for k, cmd in tasks}
    paths = {v: str(build / k) for k, v in MODULES.items()}
    probe = """import sys, importlib, json
from pathlib import Path
for k,directory in json.loads(sys.argv[1]).items():
    module = importlib.import_module(k)
    if Path(module.__file__).resolve().parent != Path(directory).resolve():
        raise RuntimeError("extension outside build "+k)
    print(k)
"""
    log["bindings"] = stage(
        out, env, "bindings", [sys.executable, "-c", probe, json.dumps(paths)]
    )
    return log


def junit(path, *, full=False, native=False, tables=False):
    raw = ET.parse(path)
    cases = list(raw.iter("testcase"))
    if not cases or any(list(raw.iter(tag)) for tag in ("error", "failure")):
        raise ValueError("empty or failing JUnit report")
    skipped = []
    for case in cases:
        note = case.find("skipped")
        if note is None:
            continue
        name = case.attrib["name"]
        message = note.get("message", "")
        # Pytest writes a collection skip in the XML body. Its message
        # attribute alone cannot distinguish a missing ROS install.
        navigation = name == "ros2_ws.src.rover_replay.test.test_nav_codec"
        reason = "requires ROS 2 navigation types"
        if (
            navigation
            and message == "collection skipped"
            and reason in (note.text or "")
        ):
            message = reason
        known = (
            name == "test_generated_action"
            and "rclpy" in message
            or name == "test_codec"
            and "rover_interfaces.msg" in message
            or navigation
            and reason in message
            or not tables
            and name.startswith("test_public_tables_when_supplied[")
            and "optional DRIVE logs" in message
        )
        if native or not full or not known:
            raise ValueError("unexpected skipped test " + name + " " + message)
        skipped.append(dict(name=name, reason=message))
    if native and (
        len(cases) != len(NATIVE_TESTS)
        or {q.attrib["name"] for q in cases} != NATIVE_TESTS
    ):
        raise ValueError("incomplete C++ test inventory")
    return dict(passed=len(cases) - len(skipped), skipped=skipped, sha256=sha(path))


def audit(out):
    record = json.loads((out / "report.json").read_bytes())
    if record["format"] != "offline-check-1" or record["profile"] not in (
        "full",
        "smoke",
    ):
        raise ValueError("invalid check report")
    full = record["profile"] == "full"
    names = (
        {"python", "build", "native", "configure", "bindings"} if full else {"python"}
    )
    if set(record["stages"]) != names:
        raise ValueError("missing check stage")
    for name in names:
        if sha(out / (name + ".log")) != record["stages"][name]["log"]:
            raise ValueError("changed stage log " + name)
    if record["python"] != junit(
        out / "python.xml", full=full, tables=record["tables"]
    ):
        raise ValueError("Python test summary differs")
    native = junit(out / "native.xml", native=True) if full else None
    if record["native"] != native:
        raise ValueError("C++ test summary differs")
    return record


def run(args):
    full = args.profile == "full"
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("choose a fresh results directory outside the repository")
    if not 1 <= args.jobs <= 32:
        raise ValueError("choose between 1 and 32 build jobs")
    env = setup(out, full, args.tables)
    versions = {
        k: importlib.metadata.version(k) for k in BASE + (EXTRA if full else ())
    }
    source = version()
    out.mkdir(parents=True, exist_ok=False)
    log = compile_native(out, env, args.jobs) if full else {}
    native = junit(out / "native.xml", native=True) if full else None
    tests = FULL if full else SMOKE
    log["python"] = stage(
        out,
        env,
        "python",
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "--junitxml",
            str(out / "python.xml"),
            *tests,
        ],
    )
    report = junit(out / "python.xml", full=full, tables=args.tables is not None)
    if version() != source:
        raise ValueError("source changed during checks")
    doc = dict(
        format="offline-check-1",
        profile=args.profile,
        source=source,
        tables=args.tables is not None,
        versions=versions,
        host=platform.system(),
        architecture=platform.machine(),
        interpreter=platform.python_version(),
        stages=log,
        native=native,
        python=report,
    )
    with (out / "report.json").open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return audit(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("smoke", "full", "audit"))
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument(
        "--tables",
        type=Path,
        help="Optional directory containing the six public DRIVE logs",
    )
    a = p.parse_args()
    if a.profile == "audit" and a.tables is not None:
        p.error("audit reads only existing logs")
    try:
        report = audit(a.out) if a.profile == "audit" else run(a)
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        importlib.metadata.PackageNotFoundError,
    ) as err:
        p.exit(1, str(err) + "\n")
    for k in ("native", "python"):
        if report[k]:
            n = report[k]
            print(k, n["passed"], "passed,", len(n["skipped"]), "skipped")
    print(a.out / "report.json")


if __name__ == "__main__":
    main()
