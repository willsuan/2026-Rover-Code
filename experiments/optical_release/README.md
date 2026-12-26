# Check the tool after the gripper opens

A pair of calibrated cameras can look at the receiving area after the planned motion ends. The diagnostic localizes one known tool in two depth windows, estimates its distance from the requested marker and reports when the views disagree or fail to locate it. It never commands the arm.

[Measurement protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Release predictor](../arm_direct/) · [Independent reference checks](../table_witness/)

The three inputs to the study have different meanings. The pre-grip forecast predicts where the tool might land. A gripper slide measurement can show that the fingers opened. The optical estimate locates a matching silhouette near the receiving point. None alone establishes custody, surface contact or successful release. The independent mechanical witness and the actual simulator state remain separate scoring references.

## Try a paired example

From the repository root, use CPython 3.11.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m optical_release.fixture "$r/example"
python -m optical_release.reader "$r/example/settled" "$r/settled.json" --marker-mm 5 -3
python -m optical_release.reader "$r/example/pulse" "$r/pulse.json" --marker-mm 5 -3
```

Both examples come from an earlier development start. They share the same gripper history and release. A short external force moves the second load after the original verified hold. Compare `closed_then_open`, `distance_mm` and `optical_interval`. The independent truth is in `example/reference.json`. The reader opens only the two files in the specified capture folder and, on a calibrated synthetic run, the issued [limits](limits.json).

A marker is a requested x,y displacement in millimetres from the nominal receiving point, within a 12 mm disk. The observer localizes before reading the marker. Changing a marker in a review recomputes distance against the same observed position. It does not resimulate a command for the new goal.

## Interpret a review

- `view.status` can be `available`, `disagreement`, `missing_eye_support` or a specific fit failure. `view.estimates.paired` gives x,y in marker coordinates and yaw in radians from table +x toward +y. A null means no two-camera estimate. The independent per-eye fits and joint search diagnostics are under `view.observations`.
- `optical_point` compares the estimated distance with 5 mm. `optical_interval` calls the **position** confirmed only when distance plus radius fits inside that circle. It reports outside when distance minus radius exceeds 5 mm, ambiguous when the circle overlaps the threshold, and unavailable when the observer or calibration is missing.
- The two-camera fit must have an interior peak, score ≥0.12, a gap ≥0.006 to a coarse competitor at least 8 mm away, at least 22% support inside and beside the handle, and foreground and background contrasts ≥0.45 and ≥0.40. Apply the same checks to each independently initialized eye. Their fitted centers must agree within 3.5 mm and yaw within 3°. The edge solve also checks ray support and correction size.
- The variable radius multiplies the [scale in the detector](detector.py) by a calibration quantile. The scale combines local sensitivity of the edge fit, eye disagreement and the search gap. The issued margin applies only to this synthetic experiment. `source=recorded` and `--uncalibrated` always leave the radius absent. An optical point estimate is still possible.
- `closed_then_open` uses only an earlier closure flag and the last five slide positions. The optical fit never reads that field. The paired study also reports decisions that require both the jaw and optical signals. The two channels need separate interpretation if the gripper, tool, reference plane or goal changes.

Every report has `approval=false`. Reject malformed evidence and keep outputs from different requests separate. A common reference error can produce two agreeing but incorrect positions. A moving item during the burst can smear or alias the median depth. This observer has no identity matcher for distractor tools, no general pose estimator and no independent indication of contact under the object.

## Capture contract

See `example/settled/capture.json` for a complete example. Use a stationary rig with known metric transforms relative to the table, registered to the receiving point. The receiving center is at table x = −10 mm, y = −209 mm. The three known solids and the 14 mm crossing are encoded in [pose.py](pose.py) and [refine.py](refine.py). These assumptions belong to the fixture.

| File or field | Contents |
| --- | --- |
| `depth.f32` | Exactly 1,024,000 bytes of little-endian float32 axial depth in metres. C order with shape [2 cameras, 5 times, 160 rows, 160 columns]. Missing pixels are NaN. An entirely missing eye is represented by all NaNs. |
| `capture.json` | Format `receiving-depth-pair-v1`, source `synthetic` or `recorded`, channel `axial_depth_f32le_m`, transform `table_to_optical_m`, short run ID, positive clock epoch, current time in ms, camera records, frame stamps, optional jaw values and SHA-256 of the exact raw file. |
| `cameras` | Two distinct sensor and calibration IDs, focal length in pixels, principal point [79.5, 79.5], proper rotation and translation in metres. Optical x right, y down, z forward. For column vectors use optical = rotation × table + translation. The camera centers must be at least 50 mm apart. |
| `frames` | Each sensor has five stamps with its calibration, same epoch, consecutive sequence numbers, increasing milliseconds and error bounds ≤2 ms. Adjacent frames must be 8–40 ms apart. Require simultaneous observations within 8 ms and latest age ≤80 ms including uncertainty. Reused valid exposures are rejected. |
| `jaw` | Null or an object with `closed` and `slides_m`. Closure means both slides previously exceeded 12 mm together. The five [left, right] positions in metres correspond to the exposure times. Both magnitudes must stay under 1 mm to count as open. |

No particular physical camera interface is assumed. Recorded files would need their own intrinsics, independent table survey, marker survey, actual tool model, clock and noise characterization. Re-render and calibrate against independent measured positions before attaching any uncertainty claim to a new setup.

## Recreate the experiment

```sh
python -m pytest -q experiments/optical_release
python -m optical_release.trial "$r" calibration
python -m optical_release.calibrate "$r"
python -m optical_release.trial "$r" matched appearance negative
python -m optical_release.score "$r" "$r/report.json"
python -m optical_release.demo "$r" "$r/demo"
python -m optical_release.bench "$r" "$r/timing.json"
```

For the small software pilot use a fresh directory and append `--pilot` to the six commands following pytest. The pilot uses its available maximum error rather than a 95% quantile. Its margins are explicitly marked as development values. Keep them separate from the issued limits. For pilot examples use the saved decisions in the demo or run the file reader with `--uncalibrated`.

The full archive stores indexed measurement summaries, sensor hashes and a separately checked event matrix. `report.json` compares all starts for each eligible condition, including earlier holds. `methods` gives genuine confirmations, false confirmations, missed hits and review categories. `paired_pp` gives jaw plus two-eye interval minus each named control in percentage points. `joint_coverage` counts coverage on available starts using the worse of their two available observations. Do not sum settled and pulse counts to claim independent starts.

## Replay measured examples

Open `demo/index.json` and follow the listed filenames. Each file contains the original plan, actual world marker in metres, scores, measured observations and a geometry trace. The examples were chosen after scoring for illustration.

- Use `traces.settled.trace` through the original terminal observation. After the existing 300 ms static hold, `observations.settled.followup` and `observations.pulse.followup` begin at the same measured state. Keep that clock gap visible. The pulse vector in newtons applies to the load from 40 through 64 ms after the **start of the follow-up**, with the upper endpoint excluded.
- In the shift comparisons, reuse the settled physical trace. The original `true_cameras` and the reported transforms in each capture can differ. No physical movement distinguishes these views. For stopped slip and stuck branches use their own traces. They have no added pulse or resumed motion.
- Each `capture_folder` contains exact arrays and previews. The 16-bit depth PNGs store median axial depth in 0.1 mm units with zero for missing observations. The 301 × 301 grayscale maps store receiving evidence at a 2 mm pitch. Pixel [150,150] is the nominal receiving point. Columns increase toward table +x and rows toward +y. Values near 128 mean little net evidence, white indicates foreground and black indicates measured background. Use `record.view` for the camera estimate and `record.truth` only for the separately labeled scoring reference.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/optical_release/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
