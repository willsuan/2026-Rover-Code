# Reconsider a withheld grip before moving

A good view of a handle can yield a poor grip. After the original reader declines a grip for poor leverage or conflicting color evidence, this diagnostic checks different contacts on the same handle. It keeps the original release whenever one was admitted. It cannot retry a failed physical transfer.

[Experiment design](PROTOCOL.md) · [Results](RESULTS.md) · [Camera-only release](../arm_direct/) · [Original approach checks](../active_grasp/)

Each replacement needs an independently measured contact, support in both eyes, a clear approach, agreement between two estimates of the handle end, and a feasible release across three plausible tool centers. The most selective version additionally tests six small errors in approach position or angle and asks for a margin at the goal.

## Read a capture

Use CPython 3.11 from the repository root. The numeric models are already fitted on synthetic data. This path requires no training, actuator stream or PyTorch.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m grip_recourse.demo "$r/one" --part matched --index 0
python -m grip_recourse.reader "$r/one/contact-matched-nominal-0-capture" "$r/review.json" --marker-mm -3 5
python -m grip_recourse.reader "$r/one/contact-matched-nominal-0-capture" "$r/review.json" --marker-mm -3 5 --verify
```

A capture follows the [two-camera recording contract](../arm_direct/README.md#try-the-reader). Each camera supplies nine RGB-D exposures at 160 × 160. The first five can suffice. A decision based on five exposures uses no later pixels for selection. The full burst must still satisfy its integrity and timing checks. Use a fresh output path for each request.

The marker is a world x,y displacement in millimetres from the nominal receiving point, within a 12 mm disk. The command above asks a separate question about the same camera record. To reproduce the exact choices in the demo, use its `marker_world_mm`.

## Read the output

- `grip` describes the original result. A populated `original` supplies the release estimate shared by every method. In this case there is no replacement.
- A populated `withheld` identifies the original vetoed location. `counts` reports the screening funnel. `candidates` lists only alternatives passing the unperturbed tests. Its `lower_m` is worst-case leverage, `paired` is the approach appearance score and `perturbations` holds six Boolean diagnostics. The zero-based `choices` select candidates. When `original` is absent, a null index means the grip remains withheld.
- Each `estimate` uses the [local release coordinates](../arm_direct/README.md#interpret-the-output). The `axes` matrix maps a world displacement to the local frame. `landing` gives the simulated world offset in metres. `turn` gives the wrist turn in radians. The predicted distance plus radius in `accuracy_mm` concerns the endpoint only.
- `first` favors a contact 24 mm toward the head. `ranked` first maximizes the number of successful perturbations and then minimizes `accuracy_mm`. `robust` requires all six perturbations to pass. `strict` also requires `accuracy_mm` at most 5 mm. All four selectors retain earlier accepted commands, including those that would exceed the additional accuracy threshold.

## Reproduce the paired study

```sh
python -m pytest -q experiments/grip_recourse
python -m grip_recourse.trial "$r" matched appearance negative small
python -m grip_recourse.score "$r" "$r/report.json"
python -m grip_recourse.demo "$r/demo" --archive "$r"
python -m grip_recourse.bench "$r" "$r/timing.json"
```

For a reduced software check use a fresh directory and append `--pilot` to each of the last four commands. Each distinct selected grip and release is simulated once per start. The small-block color control reuses the same mechanical outcome for an identical command. Neither held starts nor failed replacements disappear from the counts.

In `demo/index.json`, open each listed `file` for the original veto, alternatives, camera views and transfer traces. Map `indices` into `branches` to see the simulated command for each selector. A null physical index has no motion. The `capture_folder` next to the episode contains the exact input arrays and calibration. Examples illustrate selected outcomes after scoring.

The reader always returns `approval=false`. It assumes two calibrated stationary views and a known tool. The six perturbations do not check an entire swept path or all uncertainties. Independent grip, contact, custody and release checks remain necessary. Bench validation would first require measured geometry and separate ground truth for grip and placement.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/grip_recourse/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
