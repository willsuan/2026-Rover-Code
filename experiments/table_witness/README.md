# Check the camera reference before a grasp

If both camera transforms are offset by the same centimetre, they may agree on the wrong location. A detected grip can still appear to sit at the expected height above the table. This offline reader checks the reported table frame against independently surveyed references. A second check uses the actual axial depth window to look for a tilted table or incompatible depth.

[Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Paired grasp reader](../active_grasp/) · [Camera-only release planner](../arm_direct/)

The reader inspects files. It cannot update calibration, approve motion or command the arm. All evaluated images and physical trials are synthetic. The board layout, two supports, camera mounts and available streams are experimental assumptions.

## Review an example

Run from the repository root in a CPython 3.11 environment. The simulation and measurement dependencies match the [grasp experiment](../active_grasp/requirements.txt). This reader uses no neural network.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m pytest -q experiments/table_witness
python -m table_witness.capture fixture "$r/capture" --case common
python -m table_witness.capture review "$r/capture" "$r/review.json"
python -m table_witness.capture review "$r/capture" "$r/review.json" --verify
```

The default example requires a calibration review. Inspect `planar.support` for the IDs used in the fit, `planar.estimate` for the observed change of coordinates, and `depth_planes` for independent evidence from the first five exposure pairs. Repeat the commands in fresh folders with `--case nominal`, `--case moved_plate`, `--case moved_all`, `--case tilt`, `--case missing` or `--case one_eye`.

- **consistent** keeps the reported frame in the simulation. This describes the observed references only.
- **review** indicates a measurable change of frame with sufficient reference agreement. Inspect the mounting, survey and time alignment before interpreting the change. Only the synthetic experiment evaluates revised transforms.
- **hold** indicates insufficient or inconsistent support. Check both the marker and range diagnostics. A missing or malformed file fails the read entirely. An earlier result cannot stand in for a failed read.

The estimated transform maps local reported coordinates to the independent survey. For a column vector of two coordinates in millimetres, apply a counterclockwise rotation by `yaw_rad` and add `xy_mm`. Positions in the original camera metadata are in metres. The supplied `scale_mm` measures sensitivity to the fitted observations. Synthetic coverage radii are never applied to physical recordings.

## Recording requirements

Start with the [stationary nine-frame record](../grasp_revisit/recording.py) and the [paired camera schema](../grip_depth/pair_review.py). The two camera records have separate sensor and calibration IDs. Their exposures are 160 × 160 RGB8 images with registered float32 axial depth in metres and NaN for missing rays. Range measured along a slanted ray must first be converted to axial depth. Both extrinsics map the same local level table into their respective optical frames. The usual frame integrity, time, settlement and depth checks still run.

Add `markers.json`, `eye0.gray` and `eye1.gray` alongside `capture.json` and `frames.npz`. Use the generated example as a schema reference. Each auxiliary file is exactly 409,600 bytes, row-major unsigned grayscale. It must be a native calibrated 640 × 640 exposure from the same optical frame and field of view, with four times the focal length in pixels and a principal point at (319.5, 319.5). Upscaling a low-resolution image creates no additional measurements.

| Field | Required content |
| --- | --- |
| `schema` | `table-marker-pair-v1` |
| `source`, `run_id`, `epoch` | Same source, identifier and positive integer as the RGB-D record. Use `recorded` for actual captures. |
| `capture_sha256` | Hash of the exact bytes of `capture.json` |
| `layout_sha256` | Issued [fixture definition](measure.py) digest |
| `plate_id`, `witness_id` | Distinct surveyed fixture identifiers |
| `frames` | Two entries, ordered like the paired capture, with `sensor_id`, `calibration_id`, `image_ms`, `error_ms`, `settled` and `sha256` of the grayscale bytes |

Use the same clock epoch throughout. The auxiliary pair must precede the earliest tool exposure even after timestamp uncertainty, be at most 10 seconds old at decision time and have worst-case skew at most 10 ms. Each exposure requires a settled mount and at most 2 ms timestamp error. A time check cannot prove that a camera, surveyed support or arm base stayed still. The synthetic example shows the reference plate before the tool and keeps the cameras and table locked. A recorded pair must use the same fixed geometry throughout the capture.

The hypothetical plate uses 36 mm ArUco markers from `DICT_4X4_50`. IDs 40–47 are plate marks and 48–49 are independently mounted witnesses. The exact centers are in [SURVEY](measure.py), in local table millimetres at z = 0. These IDs are local experiment choices. They do not change the [team's marker configuration](../../ros2_ws/src/perception/config/aruco_config.yaml). Use of different sizes, offsets, camera crops or supports would require new measurements, calibration and validation. Distinct IDs and hashes do not authenticate a sensor or establish mechanical independence.

The range check expects visible table surface between 160 and 250 mm from the local origin. It fits heights using four rounds of robust regression per eye. It cannot infer a common horizontal shift of the entire scene. The marks and ranges supply different information. Neither can prove that the tool or gripper is safe to move.

## Reproduce the comparisons

```sh
g="$PWD/experiments/table_witness"
python -m table_witness.calibrate "$r/limits.json"
python -m table_witness.stress "$r/limits.json" "$r/stress.json"
python -m table_witness.trial "$r/limits.json" "$r" target negative
python -m table_witness.score "$r/limits.json" "$r" "$r/report.json"
python -m table_witness.demo "$r/limits.json" "$r/demo" --archive "$r"
python -m table_witness.bench "$r/limits.json" "$r" "$r/timing.json"
```

Append `--pilot` throughout for a smaller separate check in a fresh directory. The first command calibrates uncertainty on new synthetic marker pairs only. To use the supplied full experiment limits, skip this step and substitute `"$g/limits.json"`. Add `--verify` to recompute earlier outputs and compare exact bytes, except timing. Results and fitted limits may differ across numerical libraries and hosts.

Regenerate an individual physical example with `python -m table_witness.demo "$g/limits.json" "$r/one" --index 0 --condition common`. The index is the original held target index. Use `moved_plate` or `tilt` for the separate interventions. The command always recreates that start, including a held grip.

## Replay fields

`demo/index.json` lists synthetic episodes selected after scoring. The two `views` entries contain grayscale reference images, the first observed RGB and depth images, the reported cameras, and every retained marker's corner pixels and measured table center. A depth pixel is unsigned axial distance with scale 0.000025 m per count. Zero denotes no sample. The registration images precede the tool images. They show separate exposures.

`survey_mm` and marker centers are table-local. Divide by 1,000 and add the horizontal components of `table_origin_m` to display them in the simulator's world. `reference_error_mm` uses the hidden perturbation only after prediction. Each entry under `branches` has its own calibration, measured grip where available, independent outcome, and the [physical trace](../active_grasp/README.md#reading-a-replay). A rejection may have no calibration or trace. A contact between recorded samples can have a separate `impact`. The rendered camera views cannot show the moving arm because they precede all motion.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/table_witness/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
