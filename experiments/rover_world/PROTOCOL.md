# Prediction protocol for the DRIVE logs

The engineering question is whether a learned transition model improves short open-loop motion forecasts after calibration. The conventional challenger gets access to the same platform, terrain, starting wheel velocities and 40 planned pairs of wheel commands. Aim to reduce **both** position and heading error while keeping the inference implementation small enough to profile on an embedded CPU.

The source is Baril et al., [DRIVE, Data-driven Robot Input Vector Exploration](https://arxiv.org/abs/2309.10718), [published data](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets). These experiments use the processed Norlab records from three platforms on two surfaces each. They do not establish performance on the CU rover. The paper has its own evaluation protocol. Comparisons here are internal.

## Prediction contract

* One two-second query starts at a local pose of zero with the initial left and right wheel rates. Use the entire planned command sequence at 20 Hz as the action input. A predicted pose at time k can depend only on commands up to k and the initial state. Equal command plans mean equal inputs, even if the later measured wheel speeds or localization labels differ.
* The learning target is relative translation and rotation at the end of the window, using the released `gt_icp_*` pose from scan registration. Raw intermediate orientation can resolve whole turns in a training label. Compare headings on the circle. The intermediate wheel trajectory and reference poses are **labels only**. Smoothing of the published data may affect alignment, and a recorded plan is easier than forecasting an unknown future teleoperator.
* Use chronological groups of three rows. Every maneuver has one transitory row and two steady rows. A calibration number can change inside the trio. Each row restarts in its own local frame. Do not concatenate references into fictitious long traverses.
* Group boundaries are fixed at floor(55%), floor(68%) and floor(80%) for each recording. Omit one whole group on either side of each boundary. The four sets in order are for fitting, model selection, error calibration and final testing. No test rows may fit any coefficient, scale, threshold, hyperparameter or normalization. Overlapping nonzero command pairs across the boundaries must be reported. Evaluate transfer separately by deliberately withholding a surface.
* Train a calibrated differential drive with delay and actuator response. Compare simple direct kinematics, a nonlinear conventional fit and the learned dynamics. Match each reference row by identity. Primary measures are mean Euclidean endpoint distance in metres and mean absolute wrapped yaw in radians, first pooled within a recording and then averaged equally across recordings. Show absolute errors and upper tails as well as the differences. Report transitory and steady-state windows separately. Bootstrap paired differences in blocks of consecutive maneuvers within each recording. These uncertainty ranges cannot measure uncertainty across new robots or sites.
* Any model that regresses significantly on an individual surface or on a shifted distribution warrants explicit qualification. Predictions cannot authorize motion. Forecasts on a different robot require new measurements and fresh calibration. High image quality or low trajectory error alone says nothing about hardware safety.

## Revisions

The recording shapes, label alignment and command distribution were inspected before fixing the split. No model scores were used to choose it. Keep development comparisons separate from the final evaluation.

## Calibration and uncertainty

The recurrent committee averages original and reflected forecasts and preserves all individual estimates. It works in continuous angles. Score a high-cost disagreement by a full turn before reducing endpoint error to the shortest angular separation. Compare a constant uncertainty scale against a log-linear scale fitted on development residuals from the fixed committee. Features include its member spread, integrated travel and turn, and magnitude of planned command changes. Each has access to the intended command plan. This is an endpoint estimate. No intermediate coverage claim follows.

For one recording, divide each calibration position and heading error by its corresponding positive scale. Take the largest of the six ratios from each three-window maneuver. With G complete groups, use the one-based rank ceil(0.9 × (G + 1)), rejecting an insufficient sample. Multiply the forecast scales by that value for the test radii. Report measured coverage of complete groups and the median radii. One failed coordinate in one row counts as an uncovered maneuver. The data are chronological, and exchangeability across maneuvers is unproven. The 90% target is a diagnostic objective. Do not treat these intervals as collision margins, stopping distances or calibrated probabilities on new terrain.

## Selection before scoring the final test

Development compared recurrent widths 16–96, mirror augmentation, auxiliary wheel and path targets, and distillation with and without teacher-only queries. Freeze the following pair. The committee is the higher-cost reference. The second model predicts once and costs less.

1. The committee uses three training runs with the settings below and their reflected queries. The normalized development objective selects the epoch within each run. The smaller student has 32 hidden units, with 19.57 cm and 0.182 rad on development. At 48 units it reached 19.28 cm and 0.183 rad. We picked 32 for its smaller size and lower heading error. A teacher prediction on a mixed plan never counts as measured evidence.
2. Score the nonlinear polynomial and endpoint-only kernel competitors on the same test rows. The kernel uses a Matérn length of 1.5 and diagonal penalty 0.05, chosen on development. The earlier direct model is an intentionally weak diagnostic. Compare both position and yaw, and report the paired moving-block differences. The pooled score puts more weight on longer recordings. Primary comparisons give each recording the same weight.
3. For the separate transfer comparison use each of the six omitted-recording runs with the original seed 137 and 48 hidden units. Withhold all rows of that destination when pretraining, then compare the fixed adaptation budgets. Nominally 144 seconds (24 groups) is the primary prefix. Include 8 and 48 groups as sensitivity checks.

### Reproduce the final comparison

From the environment described in the [README](README.md), choose a new run directory. Use the listed order for the teachers and the student. The two score passes write a per-window numerical archive and the summary, then recompute the same files. Exact byte replay is intended for an identical numerical environment. Report a new run on a different system.

```sh
d=run/field
python -m rover_world.train "$DRIVE_TABLES" "$d/first" --seed 137
python -m rover_world.train "$DRIVE_TABLES" "$d/second" --seed 211 --width 64 --path-weight 0.05 --wheel-weight 0.75 --epochs 125
python -m rover_world.train "$DRIVE_TABLES" "$d/third" --seed 1559 --width 96 --epochs 100 --wheel-weight 0.6 --path-weight 0.08
python -m rover_world.train "$DRIVE_TABLES" "$d/student" --width 32 --epochs 140 --imitate 0.7 --novel 0.6 --seed 277 --teachers "$d/first" "$d/second" "$d/third"
python -m rover_world.evaluate "$DRIVE_TABLES" "$d/score" --teachers "$d/first" "$d/second" "$d/third" --student "$d/student" --partition test
python -m rover_world.evaluate "$DRIVE_TABLES" "$d/score" --teachers "$d/first" "$d/second" "$d/third" --student "$d/student" --partition test --verify
```
