# Swept suspension clearance

[Fixed comparisons](PROTOCOL.md) · [Development](DEVELOPMENT.md) · [Route gate protocol](GATE_PROTOCOL.md) · [Earlier arrival study](../visual_motion/reacquire/ARRIVALS.md) · [First-contact geometry](../single_survey/IMPACT.md)

This experiment chooses a route in a disconnected simulator. A parked stereo pair, a measured startup pose and the requested route are its only inputs. The viewer shows physical outcomes after the choice. There is no actuator, radio or ROS interface.

## What changes

1. Run the frozen [image agreement network](../stereo_height/RESULTS.md). Form connected regions at a segmentation score of 0.35, keeping at least five cells. Estimate four edges and a top height per region. A robust ridge fit refines the edges using region shape, score moments and range. Add 6 mm to the fitted height for near blocks and 10 mm for blocks starting at least 1.65 m away. Extend the near face of a close block by 100 mm when measured support just in front of it falls below half.
2. Generate the same family of clamped cubic detours as the earlier corridor search. Refine the most promising shifts three times, down to 11.25 mm. Keep the requested endpoint and duration. A second fitted model predicts lateral and heading errors at 97 forward stations. It can shift the swept vehicle by at most 90 mm and 0.16 rad.
3. Evaluate both the nominal path and the predicted tracking path. A C++ kernel measures the minimum distance from each complete suspension axis to every box, subtracting a 25 mm radius. It also tests the four separating axes of each oriented tire rectangle against each block. A negative tire margin indicates overlap in plan view. Its magnitude is not a measured impact depth.
4. Penalize high wheel demand, sharp turns, terminal correction, detour size and shortfalls from a preferred 65–95 mm margin. Add a steeper penalty below 35 mm. Keep up to 24 candidates from low-cost and high-clearance groups. Subdivide each shortlisted path segment four times. Check the timed reference too. Require at least 12 mm sampled clearance, more than the nearest-sample travel allowance, with at least 48 percent observed support. A target that already fails the clearance check triggers a hold before search.
5. Feed the selected path to the unchanged identified-response controller with the published camera-return correction. The mechanical simulator is invoked only after route selection. The independent scorer rebuilds the decision history, held commands and fine-contact arrival label.

The old reserve was 50 mm on distances from twelve points to a raised-cell raster. The new reserve uses calibrated block faces, whole capsules, tire rectangles and two trajectory estimates. Comparing the two numbers alone says little about physical clearance.

## Scope of the geometric check

For linearly interpolated position and yaw, a point at radius R travels at most the translation plus R times absolute heading change. Half the largest such bound covers the distance to the nearer sample. A positive separating-axis margin lower-bounds planar separation. We require both sampled margins to exceed this travel allowance. This covers only interpolation of the three estimated paths. The fitted second path is a mean prediction and cannot bound tracking error.

The nominal rocker and bogie offsets come from the [placeholder mechanism](../rover_dynamics/snapshot.py). All wheel centers are set 5 mm below nominal tire radius on level ground. Actual suspension articulation, pose error, uncertain height, occlusion and missed components can invalidate a clear plan. The rectangular blocks are a strong assumption about this simulation family. Unobserved cells stay unobserved. A segmentation score is not a contact probability. The finite path search can decline even when some other route exists.

## Reproduce

Use the [full offline environment](../../tools/offline/README.md) and matching native extension folders. Keep the model folders and selected drive archives from the [camera-return study](../visual_motion/reacquire/README.md), including the original stereo and single-survey models. Use a working directory outside Git. The following commands run from the repository root in a shell with arrays.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/tools:$PWD/tools/rover_lab:$PWD/ros2_ws/src/perception:$PWD/ros2_ws/src/rover_replay:$PYTHONPATH"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# R contains the prior archives. D is the new output directory.
cmake -S experiments/swept_clearance -B "$D/build" -G Ninja \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build"
export PYTHONPATH="$D/build:$PYTHONPATH"
python -m pytest -q experiments/swept_clearance
models=("$R/height-models" "$R/survey-models" "$R/reacquire-models")
training=("${models[@]}" "$R/reacquire-drives" "$D/residuals.json")
panel=("${models[@]}" "$D/residuals.json" "$D/drives")
python -m swept_clearance.train "${training[@]}"
python -m swept_clearance.train "${training[@]}" --verify
python -m swept_clearance.drive "${panel[@]}" smoke blind
python -m swept_clearance.score "${panel[@]}" "$D/smoke.json" --smoke
blocks=(A B C D changed test bands soft)
python -m swept_clearance.drive "${panel[@]}" "${blocks[@]}"
python -m swept_clearance.drive "${panel[@]}" "${blocks[@]}" --verify
python -m swept_clearance.score "${panel[@]}" "$D/results.json"
python -m swept_clearance.score "${panel[@]}" "$D/results.json" --verify
python -m swept_clearance.diagnostics "${panel[@]}" "$D/results.json" "$D/prediction.json"
python -m swept_clearance.diagnostics "${panel[@]}" "$D/results.json" "$D/prediction.json" --verify
python -m swept_clearance.timing "${panel[@]}" "$D/timing.json"
examples=(devA/17 devA/225 devB/165)
python -m swept_clearance.replay "${panel[@]}" "$D/dev.json" "${examples[@]}"
python -m swept_clearance.replay "${panel[@]}" "$D/dev.json" "${examples[@]}" --verify
python -m swept_clearance.witness "$D/dev.json" "$D/dev-witness.json"
python -m swept_clearance.witness "$D/dev.json" "$D/dev-witness.json" --verify
python -m swept_clearance.crossing "${panel[@]}" "$D/dev.json" "$D/dev-axes.json"
python -m swept_clearance.crossing "${panel[@]}" "$D/dev.json" "$D/dev-axes.json" --verify
```

Each block can run separately. The first execution shares a simulation only for identical timed references, correction methods and hold reasons on one road. Verification regenerates each policy independently and checks exact archive bytes. Timing warms both methods, alternates order and summarizes per-road medians across three passes. It excludes simulated sensing, logging and extra verification work. A planning call starts with the parked rectified pair.

## Review one saved measurement

The standalone reader loads the frozen stereo network and fitted residuals. It requires neither MuJoCo nor a live camera. Use the same calibrated synthetic optics as the study. Use `capture` in the full simulation environment to reproduce a synthetic measurement. It regenerates the parked pair and saves just three arrays for review. The reader also accepts local `.npz` files with these exact names.

| Name | Shape | Meaning |
| --- | --- | --- |
| `pair` | 2 × 120 × 192 | Rectified grayscale uint8 images, left eye first |
| `measured` | 3 | Measured x, y and yaw at rest in metres and radians |
| `route` | 3 | Requested length, offset and bow in metres |

```sh
# In the full environment, before copying the .npz to a review machine.
python -m swept_clearance.capture devA/225 "$D/input.npz"
python -m swept_clearance.capture devA/225 "$D/input.npz" --verify
# On the review machine, with both native sweep modules.
python -m swept_clearance.camera "$R/height-models" "$D/residuals.json" \
  "$D/input.npz" "$D/review.json"
python -m swept_clearance.camera "$R/height-models" "$D/residuals.json" \
  "$D/input.npz" "$D/review.json" --verify
```

The JSON contains inferred geometry, route offsets, the sampled gap, a travel allowance, support and the reason for any refusal. A null gap means no block was inferred or no path was selected. Output offsets describe the requested curve for inspection. There are no wheel commands.

## Inspect a decision

Pass one or more block/index pairs to `swept_clearance.replay`. The output extends the [drive review data](../../tools/drive_review/README.md). A course contains the requested 83 poses, both selected and candidate runs, the physical fixture and a survey. The survey stores two lossless 192 × 120 grayscale PNGs and 52 × 48 map PNGs as base64. The map runs forward along increasing column and left along increasing row. Cell centers are at x = 0.525 + 0.05 column and y = −1.175 + 0.05 row in metres. The estimated blocks use xmin, ymin, xmax, ymax and height in the parked body frame. `start` gives its physical transform and `origin` the measured transform used for planning.

The `survey.pool` field samples up to 48 actually evaluated proposals, preserving the winner when present. Each curve includes 49 poses in the parked frame, a heuristic cost and coarse minimum gap. The coarse rank alone does not decide eligibility. Some curves fail a subsequent finer check. If the endpoint was already blocked there is no search fan to show. The `nominal` section records the shaft endpoints, radius, hubs and tire half-dimensions used by the planner.

For struck runs, `probe` reconstructs the first non-tire event using the true simulated box and suspension pose. It compares the parked and striking link geometries along both the intended and executed trajectories. These are post-drive diagnostics.

A replay contains 411 state rows from 0 through 8,200 ms. Each body occupies seven entries in fixture order, with world x, y, z and quaternion x, y, z, w. Commands occupy 410 intervals. Each strike marker comes from the 2 ms solves. Replaying the exported cases requires exact agreement on the pose, terminal velocity and contact traces before rounding for display. A hold at time zero is a declined request. Do not represent it as a successful detour.

## Check the requested endpoint after replay

The separate `witness` reader moves the parked joints rigidly to the requested world pose. It checks the actual rectangular blocks in a completed replay. It samples spheres wholly contained inside the cylindrical wheels and suspension capsules. If a sphere's center is closer to a solid block than the radius, those two parts overlap.

For the pose tolerance test, bound yaw displacement separately in x and y about the requested center. For a relative offset (u, v), the x bound is |u| (1 − cos 0.08) + |v| sin 0.08. Swap u and v for y. Evaluate the signed planar distance at the farthest corner of this interval box. Its increase under translation is at most the 80 mm position tolerance. Clamp the resulting planar distance at zero, combine it with the unchanged vertical separation and leave a further 0.020 mm reserve on the rounded display geometry.

A positive slack is a conservative overlap witness for this rigid pose model. An empty list is inconclusive. A tire can climb a block, suspension joints move and the arrival score permits tire contact. Do not infer that a pose is physically unreachable from this diagnostic. Both the witness and the first-contact probe use privileged fixture geometry only after the drive.

## Inspect a pass over an obstacle

The `crossing` command replays the original unrounded commands and verifies the pose and contact fingerprint against the corresponding display run. It reads the actual articulated suspension at each 2 ms solve, including the extra solves on 20 ms boundaries. For each block it reports the minimum 3D surface gap to any suspension capsule, the time and the closest points in world metres. The 410 entries of `nearest.min_per_tick_m` give the minimum over each 20 ms interval. The first non-tire force over 1 N can occur before the smallest gap.

A straddle requires every tire to pass from behind the block to ahead. At every solve with overlapping forward projections, the tire has to remain on its own side with more than 0.001 mm of lateral separation. Use the actual cylindrical tire projection, accounting for tilt. For a unit direction whose dot product with the axle is c, the projected half-width is radius × √(1 − c²) + half-width × |c|. Subtract both that half-width and the block’s projected extent from the center separation along the chosen lateral axis.

The file reports two independent checks. `world` uses the obstacle axes, forward along positive x and left along positive y. `body` rotates with the current heading. Either can demonstrate a sampled straddle on its own. Negative values or a failed check do not imply physical contact. These are explanatory replays selected after observing performance. Neither the per-tire margins nor the closest points are inputs to the planner.

## Inspect prediction errors separately

`diagnostics` is an exploratory check added after the first evaluation drives began. It does not affect the [fixed decision](PROTOCOL.md). It reads the same four primary archives, reconstructs the candidate’s forecasts and records their errors without fitting anything.

For terrain, match the raw connected regions once with the [development rule](DEVELOPMENT.md). Count missed blocks and unmatched detections. Compare the raw, fitted and buffered estimates on those same pairs. The inward error records how far an estimated face falls inside the actual box. It is zero on an outward error. The 95th percentile is descriptive and cannot bound errors on an unseen surface.

For tracking, compare both predicted paths against the first actual crossing of each positive forward station, interpolated between recorded poses in the parked frame. Include all runs that produced forecasts, including impacts and stops. Report unvisited stations separately and give each drive with a measured crossing equal weight. The model can lower average error and still miss a particular contact.

## Compare two complete routes

The [gate follow-up](GATE_PROTOCOL.md) asks whether the earlier complete route is sometimes worth retaining. It uses a subset of the same paired drives. The original comparison and its decision remain unchanged. Block B was already visible during this development. Several logistic feature sets, penalties and decision thresholds were explored on historical trajectories. The compact six-feature model and controls were fixed before drawing C, D and the four stress blocks.

`gate.evaluate` accepts the request, measured pose, two preflight proposals and frozen model parameters. The learned rule and both restricted controls permit the same fallback for a clearance refusal. This fallback tolerates limited overlap of a tire rectangle while maintaining a separate clearance requirement for the complete suspension. It cannot override insufficient camera evidence. When both proposals depart, only the effort and learned rules can switch from the candidate. The permissive control simply prefers departure.

`gate_score` finishes all choices before reading the corresponding outcomes. It rechecks both original route decisions and recomputes their physical arrival labels from the paired archives. Looking up an outcome is valid only for one of those two exact options with the same controller, noise and initial state. There is no interpolation between physical drives. A new combination of actions would require another simulation.

After obtaining the paired score above, run these commands.

```sh
fit=("${models[@]}" "$D/residuals.json" "$R/reacquire-drives" "$D/gate-weights.json")
test_gate=("${panel[@]}" "$D/gate-weights.json" "$D/results.json" "$D/gate-outcomes.json")
python -m swept_clearance.gate_fit "${fit[@]}"
python -m swept_clearance.gate_fit "${fit[@]}" --verify
python -m swept_clearance.gate_score "${test_gate[@]}"
python -m swept_clearance.gate_score "${test_gate[@]}" --verify
python -m swept_clearance.gate_timing "${panel[@]}" "$D/gate-weights.json" \
  "$D/gate-outcomes.json" "$D/gate-timing.json"
```

For a short pipeline check, use `gate_fit --smoke` with a separate output file and pass that file and the smoke score to `gate_score`. The smoke fit cannot be used for the measured comparison.

The separate gate timing uses block C and alternates the candidate alone with the combined gate. The two proposals share a single stereo pass. The timing includes both contour calculations, both route searches, the extra geometry checks, the learned scores and all four gate choices. It rechecks those choices against the archived decisions. The time to rank the two proposals is also reported separately.
