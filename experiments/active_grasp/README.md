# Revisiting a grip from two stationary cameras

A finger can appear to jump down a stationary handle when glare or missing depth changes the preferred contact pixel. Can the rover tell a different grasp point apart from a different scene? This experiment compares the *shape* observed by two cameras in the first five and last four frames. If they agree, it can search again on the measured handle. A second experiment checks for evidence of small obstacles at the pads before retaining the proposal.

[Motion and grip protocol](PROTOCOL.md) · [Pad veto](CONFIRMATION.md) · [Release correction](PRECISION.md) · [Sensor faults](FAULTS.md) · [Results](RESULTS.md)

Everything here runs offline. The virtual table, tool, bright and dark surfaces, optics, mechanics and obstacles are synthetic. The cameras stay fixed during a burst. The experiment makes a decision about additional frames already present in the record. The release experiment uses both views to estimate the handle end, withhold rearward grips and test a correction along the shaft. No experiment requests a camera move. There is no arm or network endpoint.

## Try the comparison

Use a separate CPython 3.11 environment from the repository root. No ROS installation, GPU, simulator assets or model download is needed after installing the dependencies. The full offline environment used for replay also works if the package versions match.

```sh
python3.11 -m venv .venv-grip
. .venv-grip/bin/activate
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
m="$PWD/experiments/active_grasp"
python -m pytest -q experiments/active_grasp
python -m active_grasp.demo "$r/examples" --development
python -m active_grasp.demo "$r/examples" --development --verify
```

The development examples include a verified recovery, an obstacle refusal and an earlier smoothing failure now held by the raw guard. Each index links the paired camera images, reports and geometry in the same directory. The small examples exercise the code. Only the independent comparisons below support performance estimates.

### Review a saved stationary burst

```sh
python -m grasp_revisit.recording fixture "$r/capture" --seed 1281001000 --style holes --case empty
python -m active_grasp.review "$r/capture" "$r/guard.json"
python -m active_grasp.confirm "$m/confirmation.json" "$r/capture" "$r/check.json"
python -m active_grasp.precise "$m/confirmation.json" "$m/offsets.json" "$r/capture" "$r/precision.json"
```

Use the [stationary capture contract](../grasp_revisit/recording.py) with `capture.json` and `frames.npz`. These commands validate the timestamps, geometry and payload. They give a diagnostic decision for each method, including the measured image point if one was proposed. A completed simulation and an observed grip are separate results. The saved review uses no object label, hidden obstacle coordinates, mass or simulator call. Every report has `approval` set to false.

## Reproduce the comparisons

Write each run to its own output directory. Add `--verify` to an existing command to recompute and compare previously created files. The timing command records actual host measurements and is the exception. For a quick smoke test, add `--pilot` consistently to the archive and summary commands, and to all three confirmation commands with a separate thresholds file. For the placement pilot use the full issued `confirmation.json`, then pass `--pilot` to `tail_fit` and both `precision_trial` commands. Archive replay exporters require full runs.

```sh
python -m active_grasp.archive "$r/evaluation" small0 small1 stress solid mixed negative --reference
python -m active_grasp.summary "$r/evaluation" "$r/results.json"
python -m active_grasp.demo "$r/demo" --archive "$r/evaluation"
python -m active_grasp.sensors "$r/sensors.json"
python -m active_grasp.confirmation_trial calibrate "$r/cut.json"
python -m active_grasp.confirmation_trial run "$r/cut.json" "$r/confirm" small stress solid mixed negative
python -m active_grasp.confirmation_trial score "$r/cut.json" "$r/confirm" "$r/confirm.json"
python -m active_grasp.demo "$r/demo-confirm" --archive "$r/confirm" --confirmation "$r/cut.json"
python -m active_grasp.texture_audit "$r/cut.json" "$r/confirm" "$r/texture"
python -m active_grasp.timing "$r/cut.json" "$r/timing.json"
python -m active_grasp.tail_fit "$r/cut.json" "$r/offsets.json"
python -m active_grasp.precision_trial "$r/cut.json" "$r/offsets.json" "$r/place" small stress solid mixed negative --reference
python -m active_grasp.precision_trial "$r/cut.json" "$r/offsets.json" "$r/place" --score "$r/place.json"
python -m active_grasp.demo "$r/demo-place" --archive "$r/place" --confirmation "$r/cut.json" --placement "$r/offsets.json"
```

The reference check re-runs [the previous color and range site search](../near_surface/sites.py) and the isolated guarded implementation for every case. The two baseline paths must agree exactly. For the placement trial, the isolated reader must make exactly the same choices as the full comparison. An interrupted block archive can be resumed. Commands verify content digests, versioned recipes, group ordering and matched outcome counts. Files with different content need a new output directory. CPU, library version, floating-point and platform differences can fail exact reproduction. Keep these studies in directories separate from previous experiment outputs.

### Model provenance and refitting

The [catalog](models/index.json) identifies the earlier [head and surface](../grip_depth/), [low obstacle](../low_obstacles/) and [near surface](../near_surface/) readers alongside the new fitted kernels and motion calibration. The ONNX graphs, numeric arrays and metadata come from synthetic training runs. No private photographs or recorded rover telemetry are included. Inference uses the same existing readers in every paired comparison.

For the extra self-supervised kernel fit, install the CPU-compatible training dependency and rerun these checks. The output records the data seeds, implementation digests, number of rays and development error at every epoch. Exact fitting uses the original environment. A different training environment can produce different weights. Use a fresh path without `--verify` to keep such an experiment separate from the frozen bundle.

```sh
python -m pip install torch==2.8.0
python -m active_grasp.train "$m/models/kernel.json" --verify
python -m active_grasp.calibrate "$m/models/kernel.json" "$m/models/motion.json" --verify
python -m active_grasp.confirmation_trial calibrate "$m/confirmation.json" --verify
python -m active_grasp.tail_fit "$m/confirmation.json" "$m/offsets.json" --verify
```

## Reading a replay

The [exporter](demo.py) selects the first qualifying example of each kind in the stated archive order. Mechanical geometry comes from a separately instrumented replay checked against the original transfer digest. Run the exporter in its own process. It temporarily wraps the gripper used by the simulator. Hidden geometry only enters this visual record and the evaluator.

- `methods` maps the two display slots to their exact policies. In the follow-up, a `prevented` episode compares the guarded motion with the additional color veto. A refusal has no path. A proposed motion can still fail, lose the load or trigger a contact.
- Each `view` is a 160 × 160 pinhole crop. A pixel is `[column, row]` with principal point `(79.5, 79.5)`. The camera transform maps table-local metres to camera coordinates by `R @ local + t`. Add `table_origin_m` to table-local coordinates to obtain world coordinates.
- `depth`, `baseline` and `fused` are height color maps for the last single frame, previous temporal estimate and learned estimate. The corresponding `_axial` images are 16-bit optical depth with 25 µm units and zero for missing depth. This encoding precision far exceeds the actual sensor precision. Guarded clearance uses the measured point cloud. Learned maps inform the disjoint-window check only.
- `early`, `late` and `yaw_fault` compare frames 1–5, 6–9 and a separate synthetic depth-only disturbance on frames 6–9. The change maps show absolute differences in soft occupancy. The reported gate uses a normalized squared difference across supported rays. The altered late frames are a sensor experiment and have no role in the recorded transfer. None of the images depict the later moving arm.
- `strip` contains paired measurements on the proposed pad corridors. Each row gives world x and y in metres and the two unitless evidence scores. Use `z_m` for the nominal projection height. Locations without paired support have no rows. These points are evidence about the grasp, independent of the known simulator boxes.
- Placement records add `handle`. All inferred points lie at handle-center height for comparison with the load. Set their z coordinate to `nominal_top_z_m` before projecting them into a camera. The `tail_m` pair gives the two estimates of the end. The fitted offset transforms their mean into `center_m`. The endpoints in `center_bounds_m` show the calibrated axial interval. A `balance_hold` compares the unmodified all-sites motion with the lever veto.
- Each controller observation has `ms` on the simulated clock, `phase`, four joint centers in `joints_m` and six oriented body boxes in `boxes`. Each box has a world center in metres, full dimensions and a row-major local-to-world rotation. Use recorded times since intervals vary. A separate `impact` records the obstacle contact between observations if the solver halted there.
- `load_m` is the handle center in world metres. `jaw_m` is inward slide travel for the left and right pads. Subtract their sum from 0.070 m for the approximate inside gap. `load_n` is the nonnegative net upward force from the pads onto the handle in newtons. `drift_m` is the change in load position in the tip frame since grasp. `bottom_m` is the lowest tool point relative to the support plane. The independent record checks the release only after physical simulation.

## Stress the full pipeline

The [coupled sensor experiment](FAULTS.md) independently changes color and late depth before the entire grasp decision. It includes a one-way depth veto, a neutral-color control and refusal when both camera channels are absent. Rerun with separate pilot output folders by appending `--pilot` to both commands. Use the full issued placement calibration for both sizes.

```sh
python -m active_grasp.faults "$m/confirmation.json" "$m/offsets.json" "$r/faults" small mixed negative
python -m active_grasp.faults "$m/confirmation.json" "$m/offsets.json" "$r/faults" --score "$r/faults.json"
```

The [clean-surface assay](FAULTS.md#clean-synthetic-surfaces) records a synthetic pre-noise depth map in a separate evaluation process, then checks that the ordinary camera output matches. It adds no input to a grip decision.

```sh
python -m active_grasp.surfaces "$r/surfaces.json"
```

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/active_grasp/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
