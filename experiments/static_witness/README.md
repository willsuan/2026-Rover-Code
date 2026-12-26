# Check a camera correction against stationary depth

What if the printed references, encoder and requested-angle log all agree on the same wrong answer? The rover already took two sets of nine depth images before picking up the tool. This offline experiment asks whether any raised surface near the source stayed visible after the transfer. It compares depth agreement under two hypotheses, the reported camera pose and the proposed correction. It may withdraw a prior reading. It cannot change the registration, placement, tool choice or arm trajectory.

[Study design](PROTOCOL.md) · [Geometric limits](FIELD.md) · [Held comparison](RESULTS.md) · [Prior servo review](../servo_witness/README.md)

## Run locally

Use a CPython 3.11 environment from the repository root. The study runs on CPU, without an arm, camera service, ROS process or network endpoint.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q experiments/static_witness
r="$(mktemp -d)"
python -m static_witness.trial "$r" matched appearance negative
python -m static_witness.score "$r" "$r/report.json"
python -m static_witness.demo "$r" "$r/demo"
python -m static_witness.bench "$r/demo" "$r/timing.json"
```

The full study runs through independent simulated releases and multiple scalar-ray views. Interrupted archives resume at checked block boundaries. Run each simulator in a dedicated process because motion logging temporarily wraps the existing virtual gripper. To repeat a measured benchmark, give it a new results path.

### Fit the ranker or run a software pilot

The issued [model](model.json) contains synthetic numeric weights, thresholds, feature order and fit and development identities. To regenerate and verify the numeric model, point the trainer at the issued file. A second command rechecks the fit directly on the saved measurements.

```sh
model="$PWD/experiments/static_witness/model.json"
python -m static_witness.train "$r" "$r/refit.json"
python -m static_witness.train "$r" "$model" --fit-only --verify
```

For a smaller software check, train and apply a pilot model in a separate folder. It cannot be passed to the full study.

```sh
p="$(mktemp -d)"
python -m static_witness.train "$p" "$p/model.json" --pilot
python -m static_witness.trial "$p" matched appearance negative --pilot --model "$p/model.json"
python -m static_witness.score "$p" "$p/report.json" --pilot --model "$p/model.json"
python -m static_witness.demo "$p" "$p/demo" --pilot --model "$p/model.json"
python -m static_witness.bench "$p/demo" "$p/timing.json" --pilot --model "$p/model.json" --quick
```

## How a vote works

1. The [held-request reviewer](../servo_witness/reader.py) makes its ordinary decision. The extra test receives a proposed planar transformation only after that decision accepted an observation. If the maximum displacement over the surveyed disk is at most 1 mm, skip static registration.
2. For each eye and exposure, project depth into the table frame. Estimate the common height bias and robust noise on the visible plane. Account for approximate disparity error growth with squared range. Keep elevated points within a fixed source rectangle where x spans −205 to 205 mm and y spans −75 to 190 mm. A long tool can still reach into this region after transfer. No sensor label tells the observer which object produced a point.
3. [Elevation estimates](evidence.py) need two or more depth values per pixel, three or more usable frames per eye, at least 4 mm and 2.8 estimated standard errors of relief and at most 85 mm height. Keep samples with at least three supported points in the local 3 × 3 window, including the sample. On the receiving frame, join nearby measured components across narrow dropout gaps and discard the ones that reach y ≤ −100 mm. A 3 × 3 dilation supplies only connectivity. Dilated pixels never count as measurements. Sparse, missing or unusually crowded views cannot vote.
4. Transform the receiving cloud by each candidate map. Measure the distance from each remaining point to its nearest earlier surface. Use both planar distance and a relief-aware distance whose squared height term has weight 0.5. This comparison is one-way because the first view also contains the tool that was picked up.
5. Average Gaussian overlap at radii of 2, 4 and 8 mm for same-eye and opposite-eye pairs. Opposite-eye comparisons reduce dependence on the same projected pixel grid. The geometric score weights the four 4 mm channels equally. The [trained ranker](rank.py) fits a nonnegative logistic model to paired overlap differences, with no intercept. Swapping the hypotheses reverses the score. Fit labels come only from controlled lens displacement. A placement outcome never enters the fitting loss.
6. Require at least 0.25 weighted overlap under one of the two hypotheses. Use one worst signed error per eligible development start and an upper 95% order statistic, floored at 0.02, as each reviewer's margin. This is a development threshold. It has no calibrated field guarantee. A mismatch veto withdraws the reading only when identity wins by more than the margin. The strict variant requires the proposed correction to win by more than the margin.

The camera, obstacle and tool are synthetic. No observation establishes that the object near the source stayed stationary. The moving-landmark controls relocate the sensing copy of the obstacle after the transfer and render both calibrated image channels afresh. The simulation does not execute an obstacle trajectory. The physical release and post-release force history stay fixed.

## What changed after the first pilot

The original software pilot at `3cb9159` used only the fixed source rectangle. In an empty development scene at index 3, this still admitted 870 and 726 elevated points in the two receiving eyes. A long carried tool can extend back toward the source. Removing measured components that reached into the receiver left zero points in both eyes. A thin-obstacle scene at index 4 changed from 906 and 698 candidate samples to 9 and 6. Those few remaining points agreed strongly with the earlier depth.

The paired `crop_geometry` and `crop_learned` controls omit only the receiver-connected component exclusion. They keep the same fitted weights, thresholds, frames and optical result. Removing a component can also discard a real obstruction beside the tool. A disconnected tool fragment can escape the filter.

The [initial pilot digests](CROP_PILOT_SHA256SUMS) bind the software pilot at its original commit. The held comparison uses separate seeds. The development examples cannot establish how often a long tool will obscure a real worksite.

## Check the issued uncertainty

An accepted camera transform can still put the tool in the wrong place. A supplementary diagnostic, added before the held test, checks the [issued optical radius](../optical_release/calibrate.py) directly. Once all decisions are locked, compare the estimated two-dimensional endpoint with the settled physical endpoint. Report every accepted, measurable endpoint inside its disk and every one outside, together with unscored acceptances. Reporting both counts makes the cost of withdrawing all readings explicit. This diagnostic never changes a vote or the original 5 mm task radius.

## Read a saved observation

Each entry in `demo/index.json` identifies one episode. The `observations` object names its paired captures. The pre-transfer folder uses the [stationary dual-camera record](../grasp_revisit/recording.py), preserving all nine measurements in both eyes. The receiving folder uses [the held-request record](../servo_witness/README.md) with a `static.json` binding to the earlier capture, the receiving capture and the feedback file. Both packets have a shared anonymous run ID, ordered exposure windows and matching camera poses. The reader rejects unmatched inputs. An explicitly missing source packet can still exercise the loss-of-history control.

The episode includes simulator truth for evaluation and visualization. The standalone [reader](reader.py) accepts only the two measurement folders and a separate goal. `clouds_mm` holds the original and receiving point lists per eye in millimetres, relative to the local table frame. The receiving list uses reported poses. Apply the proposed in-plane correction to its x and y coordinates to visualize the alternate registration. The corrected and raw coordinates represent two interpretations of one image.

The episode's `sensor_interventions` describe the actual lens, printed fiducial and obstacle rotations about the positive vertical axis through the arm base. The offsets in the measured yaw and held log are reported separately. Only the listed sensing copies move. The commanded destination, physical trajectory and reported lens transforms remain those of the original transfer.

The `crop` point lists retain the measured source rectangle before excluding components connected to the receiving region. The `after` lists show only the points used by the filtered decision.

The [single-policy reader](single.py) checks telemetry first, then the independently measured transform and static surfaces. It performs the final optical fit only if those checks pass. It omits the raw-crop ablation and uses a small precomputed bank of rotations. Every measured control in the trial also reruns the single learned policy and checks the selected registration, visible arm evidence, retained depth statistics, decision and any fitted endpoint against the diagnostic branch.

Use `--index N` on the demo command in a fresh output directory to export another observed start. Add `--part appearance` for shifted imagery. The `--conditions` option with an index can select individual interventions such as `missing_common` and `moving_moved`.

### Rebuild a single example

This bypasses the full archive. It reconstructs one fixed simulation, then reads the measured packets independently. Use the same environment as above. Use a fresh `r` folder if running this on its own.

```sh
python -m static_witness.demo "$r/one" --standalone --index 168 --conditions common moved
clip="$r/one/static-matched-168-selected"
x=-5.648961377207909
y=5.7519228350719755
python -m static_witness.reader "$clip-common" "$clip-common/comparison.json" --before "$clip-before" --marker-mm "$x" "$y" --verify
python -m static_witness.single "$clip-common" "$r/fast.json" --before "$clip-before" --marker-mm "$x" "$y"
python -m static_witness.single "$clip-moved" "$r/fast-moved.json" --before "$clip-before" --marker-mm "$x" "$y"
```

The first fast review withdraws the apparent confirmation before localizing a tool. The genuine lens change remains eligible. It produces one optical fit and an outside result. Select `--policy geometry`, `--policy strict_geometry` or `--policy strict_learned` on the single-policy reader to compare individual alternatives in fresh output files.

## Check the files

Append `--verify` to each corresponding trial, score, demo or reader command to regenerate its own outputs. Use the following to check the deterministic [results and example index](SHA256SUMS). Different floating-point libraries or simulation versions can change exact measurements. Timing depends on the host and has no fixed digest.

```sh
manifest="$PWD/experiments/static_witness/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```
