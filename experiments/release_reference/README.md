# Ask whether the bench and the gripper agree

A receiving camera can report a precise position in the wrong coordinate frame. This offline study compares a plate survey, two physically separate reference marks, a depth plane and the measured silhouette of the raised gripper. The gripper check uses the existing paired depth and one independent joint reading. It needs no marker on the arm. The simulation assumes known bridge geometry and a stationary calibrated base.

[Registered protocol and pilot amendment](PROTOCOL.md) · [Held results](RESULTS.md) · [Renderer sensitivity](../release_render/PROTOCOL.md)

## Try a small recording

Use CPython 3.11 from the repository root.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m release_reference.example "$r/example"
python -m release_reference.capture "$r/example" "$r/review.json" --marker-mm -5.001094536595039 -0.646158858348231
python -m release_reference.portable "$r/example" "$r/fallback.json" --marker-mm -5.001094536595039 -0.646158858348231
```

The example is a development recording with an 8 mm error in both camera transforms. The final command chooses a candidate frame by gripper evidence before spending time on a tool pose. It reproduces the fallback diagnostic and solves at most one optical pose. The complete comparison includes several controls with deliberately fewer checks. No tool command is issued. A hypothetical correction never overwrites a camera calibration.

Use `--condition shared` or `--condition coupled` on the example command with a new directory to inspect the limits of cross-checking. Use `--without-joints` on the capture command to see which conclusions require the measured arm. All outputs set `approval=false`. A confirmed geometric claim is neither verified custody nor hardware authorization.

## Read the observation

The original [paired receiving-depth format](../optical_release/README.md) supplies `capture.json`, `depth.f32`, measured slides and camera transforms. The goal is the requested handle center in table-aligned millimetres relative to the destination center. The new [reader](capture.py) accepts a separate `references.json`. The example writes all files. The reference header has these fields.

| Fields | Required information |
| --- | --- |
| `schema`, `source`, `run_id`, `epoch` | `receiving-reference-pair-v1` and the corresponding depth capture identity |
| `capture_sha256` | SHA-256 over the original complete capture JSON bytes |
| `layout_sha256`, `plate_id`, `witness_id` | Registered [layout digest](../table_witness/measure.py) and distinct identifiers. All three null if there are no survey images |
| `frames` | Two entries in depth-camera order or null for no survey images |
| `arm` | An independent joint sample or null |

A frame binds `sensor_id` and `calibration_id` to one depth lens. Include integer `image_ms`, bounded `error_ms` and `sha256` of its `eye0.gray` or `eye1.gray` file. Each file contains exactly 640 × 640 row-major unsigned 8-bit pixels. These auxiliary exposures use the same rectified rays at four times the resolution, with principal point (319.5, 319.5). A physical survey would require separate, rigid witnesses. A unique identifier alone cannot establish that they are independent.

Arm data includes `epoch`, `seq`, `ms`, `error_ms`, `provenance` equal to `measured`, ordered [joint names](../../ros2_ws/src/rover_replay/rover_replay/manip/arm.py) in `names`, five true `referenced` flags and five values each for `q_rad` and `sigma_rad`. Each declared standard deviation must be positive and at most 0.005 rad. Bind the measurement to `survey_sha256`. The synthetic example uses the digest of [survey.json](survey.json). All final depth, auxiliary and joint stamps must agree to within 8 ms including their declared errors. No timestamp uncertainty may exceed 2 ms. Finger slides and measured arm joints are separate inputs.

Recorded inputs never receive the synthetic position or registration limits. If an independent local survey is supplied with `--survey FILE.csv`, the arm field must instead reference the SHA-256 of that file. The reader fits the [existing survey format](../../ros2_ws/src/rover_replay/rover_replay/manip/calibration.py) and returns a separate raw geometric diagnostic. Without a measured survey, recorded inputs get no kinematic interpretation. A matching arm and table geometry, physically valid survey and independently checked sensor timing remain essential. The exercise gives no evidence that the rover satisfies these assumptions.

## Follow one decision

* `review.frames` lists the uncorrected and hypothesized frames. Each `change` operates on table coordinates in millimetres and radians. Camera calculations use the same unchanged depth bytes. A frame can include a fitted handle pose, observed disagreement and an independently predicted bridge face.
* `review.views` lists decoded squares and observed centers. `plate` and `witness` give the fit without and with the separate base check, respectively. `planes` tests the original depth for a bench tilt or height error.
* `review.methods` maps each [registered reviewer](PROTOCOL.md#fixed-reviewers) to a frame index, a reference decision, the optical radius when available and the combined state. An accepted reference can still yield an ambiguous tool position. A withheld reference gives no positive transfer evidence.
* The gripper diagnostic intersects camera rays with its predicted top plane and projects through a short visible side band. It counts the translated rectangles containing each ray by updating four corners in a difference array. Two cumulative sums recover the whole 97 × 97 translation score surface. `minimum_mm` and `maximum_mm` are distances to plausible offsets in this **gripper** fit. They are unrelated to the requested tool goal.
* Plate motion with both witnesses defeats the independent marks. Consistent encoder error can defeat the gripper check too. A tilted plane can slip past the fallback when the nominal silhouette happens to agree. Keep these failure cases visible.

## Reproduce the study

```sh
python -m release_reference.survey experiments/release_reference/survey.json --verify
python -m pytest -q experiments/release_reference
python -m release_reference.trial "$r" matched appearance negative
python -m release_reference.score "$r" "$r/report.json"
python -m release_reference.demo "$r" "$r/demo"
python -m release_reference.bench "$r" "$r/timing.json"
```

Use `--pilot` on the last four commands in a new directory for a 36-start software check. The reference trial uses the [per-ray renderer](rays.py) throughout. The physical hold, slide evidence and late depth window are fixed within each start. The ten reference challenges repeat the observation under changed assumptions. They are dependent views of one outcome.

The demo index points to selected simulated traces and exact synchronized recordings. Each example contains the earlier physical trace and follow-up geometry, the measured window and the surveyed residuals reserved for scoring. The correction example also includes earlier paired grayscale images aligned to the closing, lift and arrival timestamps. These early supplemental views were rendered only for inspection. The final PNGs in each capture directory reproduce the auxiliary image bytes. The original captures keep actual depth in metres and the optical previews follow the [prior conventions](../optical_release/README.md).

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/release_reference/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
