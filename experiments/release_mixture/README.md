# Did the released tool really stay inside the circle?

A gripper can open cleanly while the tool moves. A camera forecast made before pickup can also become obsolete. This [blinded comparison](PROTOCOL.md) mixes absent, weak and stronger pushes after otherwise verified simulated releases. It compares the original camera interval to an empirical cloud of plausible handle centers.

[Held results](RESULTS.md) · [Camera contract](../optical_release/README.md) · [Reference drift](../release_reference/PROTOCOL.md)

## Read a receiving record

Use CPython 3.11 from the repository root. The example fixture uses an earlier development scene.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m optical_release.fixture "$r/demo_input"
python -m release_mixture.reader "$r/demo_input/settled" "$r/review.json" --marker-mm 5 -3
python -m release_mixture.reader "$r/demo_input/settled" "$r/review.json" --marker-mm 5 -3 --verify
```

The input is the [same receiving capture](../optical_release/README.md). It contains two calibrated windows of five 160 × 160 axial depth exposures in metres and optional gripper slides. Give the marker in table-aligned millimetres relative to the destination center, within a disk of radius 12 mm. An unavailable estimate never receives an empirical score. Missing or unconfirmed slide evidence cannot confirm the release. Recorded inputs and `--uncalibrated` omit all synthetic fitted scores and radii. This reader is diagnostic only and always returns `approval=false`.

Each entry in [residuals.json](residuals.json) represents one measured error from the separate [optical calibration archive](../optical_release/limits.json). Rows from each eligible start share that start's mass. The table convention preserves the original direction of each signed error. The shaft convention rotates the error by the difference between estimated tool headings. Both use the same scale from observed optical fit quality. The resulting fraction of mass inside the requested circle concerns geometric position only. It cannot measure custody, table support or the probability of a correct hardware transfer.

The `empirical.decisions` names include the axes and the illustrative relative cost of a false confirmation. A `shaft_5` score must reach 5/6 with confirmed slide evidence. A withheld answer means that the selected rule did not confirm. It need not mean the tool was outside.

## Rebuild the held comparison

```sh
python -m pytest -q experiments/release_mixture
python -m release_mixture.trial "$r" matched appearance negative
python -m release_mixture.score "$r" "$r/report.json"
python -m release_mixture.demo "$r" "$r/demo"
python -m release_mixture.demo "$r" "$r/incident" --part matched --index 25
python -m release_mixture.demo "$r" "$r/shifted" --part appearance --index 67
python -m release_mixture.bench "$r" "$r/timing.json"
```

For a reduced run use `--pilot` on the trial, score, first demo and benchmark commands in a fresh directory. Skip both explicit index commands. This exercises 12 starts per group. Run the simulator in its own single-worker process. It temporarily sets the previous simulator's pulse magnitude inside the unchanged integration loop. All arms in the comparison use the exact same depth and slide data. Neither scoring labels nor pulse settings enter the reader. A changed profile, fit, trial, intervention, label consistency check or review receipt fails archive verification.

The synthetic calibration is already supplied. To refit it, use an existing full optical calibration archive or generate the separate 96 starts below. The held study never contributes residuals.

```sh
python -m optical_release.trial "$r/old" calibration
python -m release_mixture.fit "$r/old" experiments/release_mixture/residuals.json --verify
```

## Inspect an example

Read `demo/index.json` after scoring. Each selected example contains the physical trace, later frames, force timing, actual handle center, measured view, sealed decisions and two corresponding sets of weighted samples. Use `cloud_xy_mm` in the table-aligned axes relative to `destination_m`. Multiply by 0.001 before adding to the world coordinates. Cloud positions are uncertainty samples around a **single** observed endpoint. They are not additional physical trajectories. A reporting example is selected after outcomes are measured. All statistics retain every request.

Each example folder includes `review.json`, the exact detector input and the [same previews](../optical_release/README.md) as the first optical study. Use `--part appearance` with a new output directory for shifted examples, or add `--index` for a specific observed depth window. An unavailable pose has no cloud or mass. All timing measurements exclude decoding files and the physical observation period.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/release_mixture/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
