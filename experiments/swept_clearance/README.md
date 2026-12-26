# Swept suspension clearance

[Fixed comparisons](PROTOCOL.md) · [Development](DEVELOPMENT.md) · [Route gate protocol](GATE_PROTOCOL.md) · [Earlier arrival study](../visual_motion/reacquire/ARRIVALS.md) · [First-contact geometry](../single_survey/IMPACT.md)

This experiment chooses a route in a disconnected simulator. A parked stereo pair, a measured startup pose and the requested route are its only inputs. The viewer shows physical outcomes after the choice. There is no actuator, radio or ROS interface.

## Findings

* [Single-survey routes](RESULTS.md) gained 21 contact-free arrivals across 1,024 requests but missed the registered criterion for changing the reference. Ten old strikes disappeared on newly declined requests.
* [Choosing between two routes](GATE_RESULTS.md) recovered 11 net arrivals in 512 comparisons. A simpler wheel-demand rule reached two more targets than the learned gate. Both introduced new failures in at least one environment.
* [Passive warnings](WARNING_RESULTS.md) fired before several strikes and also on successful drives. [Stopping on those warnings](STOP_RESULTS.md) introduced two new strikes in the independent candidate block. [B/129](B129.md) illustrates why actuator delays matter.
* [Reopening declined starts](RESCUE_RESULTS.md) on a further 512 requests added six arrivals over tight fallback and two strikes. Keep the less permissive rule for further simulation.
* [Paired outcomes](evidence/README.md) provide the CSV, JSON summary, units, counts and an independent reader. The route, gate, warning and stop comparisons reuse 1,408 distinct simulated requests.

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

## Reconstruct a passive suspension warning

The [monitor](WARNING_PROTOCOL.md) sees the original stereo estimate, the route fixed before departure, the current measured poses before and after any released correction, and the last completed 100 ms motion sample. At each 200 ms decision the proposed rule predicts 600 ms of motion assuming a constant body twist. It checks the same nominal suspension capsules at 20 ms intervals. The lateral control compares the current estimate with the reference at equal forward progress. Confirmation requires two consecutive proposed signals. The geometry is unavailable if the map contains zero or more than 32 inferred boxes.

The [stop follow-up](STOP_PROTOCOL.md) uses the first warning only. It keeps the original demands through the interval before the cut and requests zero thereafter. It preserves actuator filtering, queued demand and mechanical motion. It records post-cut displacement along the path, all fine contacts and any loss of completion. There is no attempt to steer or resume after a cut.

```sh
warnings=("${panel[@]}" "$D/results.json" "$D/warning-outcomes.json")
stops=("${warnings[@]}" "$D/stop-outcomes.json")
python -m swept_clearance.warning_score "${warnings[@]}"
python -m swept_clearance.warning_score "${warnings[@]}" --verify
python -m swept_clearance.stop_score "${stops[@]}"
python -m swept_clearance.stop_score "${stops[@]}" --verify

cases=(B/97 B/129 B/46 B/114 B/94)
fresh=("${panel[@]}" "$D/fresh.json")
view=("${fresh[@]}" "$D/fresh-warning.json")
branches=("${view[@]}" "$D/fresh-stop.json")
python -m swept_clearance.replay "${fresh[@]}" "${cases[@]}"
python -m swept_clearance.replay "${fresh[@]}" "${cases[@]}" --verify
python -m swept_clearance.crossing "${fresh[@]}" "$D/fresh-crossing.json"
python -m swept_clearance.crossing "${fresh[@]}" "$D/fresh-crossing.json" --verify
python -m swept_clearance.warning_replay "${view[@]}"
python -m swept_clearance.warning_replay "${view[@]}" --verify
python -m swept_clearance.stop_view "${branches[@]}"
python -m swept_clearance.stop_view "${branches[@]}" --verify
```

To reproduce the adverse cases, repeat the display commands from `cases=` onward with `cases=(D/172 D/255 D/32 D/66 D/204 C/24 changed/58)`. Use distinct filenames for the four output files, for example `adverse.json`, `adverse-warning.json`, `adverse-stop.json` and `adverse-crossing.json`. These cases were chosen after inspecting the registered results.

A short pipeline check can use the smoke score and separate file names. The smoke examples may not contain any alerts. The physical intervention regression in `test_stop.py` also checks a known case where introducing a zero demand produces a new strike.

### Reading the timing views

Join each additional file to the replay using its SHA-256 source, case ID, run ID and solver key. B was a fresh block for the route comparison and development for the warning and stop work.

* In `swept-warning-view-1`, `decisions` contains one row at the start of each controller interval in use. `pose` and `prior` are the two current estimates in metres and radians in the parked frame. `velocity` is forward speed, lateral speed and yaw rate in body coordinates. `forecast` has 31 local x, y, yaw triplets at the offsets in `forecast_offsets_ms`. Show a prediction only after its timestamp. `forecast_gaps_m` gives minimum capsule clearance across estimated obstacles at each sample, capped at 0.5 m. Negative means modeled overlap. `controls` holds first warning times. A missing alert is null.
* `truth` is for retrospective inspection only. It contains the actual simulated base at decision times and, in struck runs, at first force and 200 ms increments back through the preceding second. The last row of a struck run is the solver pose at first force. `same_x_dy_m` and `same_x_dyaw_rad` compare actual lateral position and heading with the intended route at equal forward position. Outside its span the comparison clamps to the nearest end. `timed_dx_m` and `timed_dy_m` compare at equal elapsed time. The reference uses the measured starting transform. Solver positions use the actual starting transform. Both local views can be drawn using `survey.start`.
* In `swept-stop-view-1`, `cuts_ms` associates each policy with an absolute time, or null for no signal. Equal cut times share a single trajectory under `branches`. Each branch stores the display run with world poses, filtered targets and full contact events. `alarm` gives the first single-sample twist signal and `cut` the zero request time. `comparison.travel_after_m` sums ground-plane travel at 20 ms resolution through 8.2 s. A zero demand can leave considerable motion. `comparison.prefix_strike` records whether any solve in the shared prefix already met the strike criterion.

## Small standalone delay example

[B129.json](B129.json) and [D172.json](D172.json) record opposite outcomes. An immediate stop prevented a strike on [B/129](B129.md) and caused a strike on [D/172](STOP_RESULTS.md#independent-block-d). Each sensor section contains the measured origin, estimated boxes, original timed path and the two pose streams and single completed body-velocity reading at each decision. The hidden scene and original simulated demands live in a separate section. The warning is recomputed before the physical playback. No training directory, archived video or full drive panel is needed.

Use the same Python, NumPy, OpenCV and MuJoCo versions as the [offline build](../../tools/offline/README.md), plus CMake, Ninja and pybind11. In a fresh directory outside the repository set `D` and run from the repository root.

```sh
cmake -S experiments/swept_clearance -B "$D/standalone" -G Ninja \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/standalone"
export PYTHONPATH="$D/standalone:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -m swept_clearance.stop_example
python -m swept_clearance.stop_example --verify
python -m swept_clearance.stop_example --road D/172 --verify
```

Exact verification checks the alarm times and original and alternate trajectories against stored joint-position and force fingerprints. Rebuilding with another processor, numerical library or solver can change these bytes. With the full environment restored, including the paths and model directories in the reproduction section, check the source extraction and optional articulated gap probes.

```sh
python -m swept_clearance.stop_extract "${panel[@]}" experiments/swept_clearance/B129.json --verify
python -m swept_clearance.stop_extract "${panel[@]}" experiments/swept_clearance/D172.json --road D/172 --verify
python -m swept_clearance.stop_example --verify --gaps
python -m swept_clearance.stop_example --road D/172 --verify --gaps
```

### Checking how much the example depends on the simulator

A close pass within a millimetre motivated a separate sensitivity analysis after viewing B/129. Reuse the [physical variants](../stop_replay/README.md#sensitivity) and the exact demands of the selected example. At 1, 2 and 4 ms integration steps compare the unchanged tape and four cuts fixed at 3,400, 3,500, 3,600 and 3,800 ms. Each of the 18 variants at each step has its own unchanged physical reference. Compare the shared prefix with that reference through the endpoint solve. A strike before the cut counts.

```sh
for step in 1 2 4
do
  python -m swept_clearance.stop_sensitivity "$step" "$D/sensitivity-$step.json"
  python -m swept_clearance.stop_sensitivity "$step" "$D/sensitivity-$step.json" --verify
done
```

These are open-loop perturbations of one case. The altered physical models do not regenerate sensor observations or steering. The controls illuminate numerical and mechanical dependence. They have no assigned real-world frequencies and do not constitute further trial roads.

### Compare both recordings at 20 ms increments

The [dense delay check](STOP_RESULTS.md#can-20-ms-change-the-result) holds each recorded observation sequence fixed. It compares every command tick in the 600 ms after the first warning, including the instant of warning. Use the standalone environment above.

```sh
python -m swept_clearance.stop_profile --verify
```

To write a new table outside the repository, pass an output path and omit `--verify`. The [column definitions](evidence/README.md#diagnostic-delay-grid) explain how to read the 66 rows. These paired examples were selected because their outcomes differ. Counts of mechanical variants are not frequencies of real conditions.

## Search only after a declined request

The [separate conditional comparison](RESCUE_PROTOCOL.md) uses two further combined blocks. It leaves every original departure and every departure granted by the frozen fallback unchanged. It attempts another bounded route search on eligible remaining clearance refusals. The projected tire rectangle can be conservative for a low step. The suspension check stays independent.

When the inferred block is no taller than the 140 mm nominal tire radius, add 100 mm to the tire's planar margin during search. Keep the raw margin as a separate penalty of 200 times squared negative overlap in metres, summed across blocks. Every shaft margin and every adjusted tire margin must be at least 20 mm plus the largest interpolation allowance across the nominal, predicted and timed reference. On release the generic route field `chosen_gap` reports the minimum raw shaft margin. The two raw channels and sampling allowance are kept for the independent check. The strict control rechecks the identical path without tire credit.

The full procedure first stores all 512 parked measurements. On a declined request it then records the stationary control, the earlier option if available and the additional route if released. Methods that make the same choice share that exact physical replay. Independent verification regenerates the screened and driven archives. No new method takes credit for a motion on an untriggered request.

```sh
rescue=("${panel[@]}" "$D/gate-weights.json")
outcomes=("${rescue[@]}" "$D/rescue-results.json")
python -m swept_clearance.rescue_study "${rescue[@]}"
python -m swept_clearance.rescue_study "${rescue[@]}" --verify
python -m swept_clearance.rescue_score "${outcomes[@]}"
python -m swept_clearance.rescue_score "${outcomes[@]}" --verify
python -m swept_clearance.rescue_timing "${outcomes[@]}" "$D/rescue-timing.json"
python -m swept_clearance.rescue_export "${outcomes[@]}" experiments/swept_clearance/evidence/conditional --verify
wheels=("${outcomes[@]}" "$D/rescue-wheels.json" --view "$D/rescue-view.json")
python -m swept_clearance.rescue_witness "${wheels[@]}"
python -m swept_clearance.rescue_witness "${wheels[@]}" --verify
python -m swept_clearance.fallback "${outcomes[@]}" "$D/fallback-timing.json"
```

For a development check on the first 12 D roads use `--pilot` on the study, score and timing commands with separate result paths and the full gate weights. The timing input begins with the parked pair, requested route and measured origin. It includes the two initial proposals, intervention checks and any extra search. The timed code has no access to the true ground or the identity of the road.

The separate wheel check uses the solved physical traces **after** scoring. It covers all new conditional departures. The `swept-rescue-view-1` display contains a `courses` list. Each item contains the parked survey, requested route, fixture, original swept hold in `runs[0]`, conditional drive in `runs[1]` and observed wheel contacts in `measured.tires`. Poses and non-tire impact events use the [same units and order](#inspect-a-decision) as the earlier viewer. First and last tire contact times bracket all forces over 1 N for that wheel and block. Intervening contact can be intermittent. `peak_n` and `point_m` describe the largest individual normal force and its world position.

For fallback alone, `fallback.choose` computes the earlier proposal only if a swept hold can change to a departure under the frozen gate. The separate timing check compares this shortcut with always computing the earlier proposal. It checks all decisions against the archived E and F records after each timed call. This shortcut does not apply to the effort or learned choices on a pair of departing routes.
