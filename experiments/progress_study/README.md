# Progress warning experiment

Can the rover recognize a failing approach from measured motion and the commands it has already requested? The study includes an explicit goal-distance heuristic, a small linear classifier, two networks and a simulation of the consequences of a warning.

[Protocol and fixed comparisons](PROTOCOL.md) · [Streaming receipt contract](../../ros2_ws/src/rover_replay/PROGRESS.md)

## Reproduce

Start with the [fixed-goal panel](../corridor_study/README.md) in `$R/fixed` and its four predictor directories. Use that environment plus PyTorch 2.8.0 for training. The reference stack uses Python 3.11.15 and NumPy 1.26.4, with one thread per numerical library. Run from the project root with `experiments` and `ros2_ws/src/rover_replay` on the Python path along with the native modules. All destinations are local. Use a new path for different seeds or code. Every command below also accepts `--verify`. Regeneration of the full simulated panel takes substantially longer than scoring.

```sh
P="$R/progress"
T="$R/progress-tapes"
M="$R/progress-models"
C="$R/progress-calibration.json"
python -m progress_study.recordings "$R/fixed" "$T"
python -m progress_study.train "$T" "$M" temporal point linear
python -m progress_study.calibrate "$T" "$M" "$C"
python -m progress_study.export "$T" "$M" "$C" ros2_ws/src/rover_replay/rover_replay/profiles/progress-1.json --verify
python -m progress_study.stream "$T" "$M" "$C" "$R/progress-stream.json"
```

Training restores the lowest tune loss, exports non-executable arrays, and compares the saved predictor with the original network on the tuning cases. Each output records its fit and tuning tape identities. Thresholds are specific to the reference array arithmetic. A different BLAS implementation may move a score at an exact tie. Keep a distinct identity for any alternate stack and check crossing decisions explicitly. The supplied evaluation rejects different calibration bytes.

```sh
parts="test lag higher combined changed"
python -m progress_study.flights "$R/mobility/adaptive" "$R/wheels" "$R/response-models" "$R/hazards-models" "$P" $parts
python -m progress_study.recordings "$P" "$T" --evaluation
python -m progress_study.evaluate "$T" "$M" "$C" "$R/progress-results.json"
python -m progress_study.stream "$T" "$M" "$C" "$R/progress-stream-eval.json" --evaluation
python -m progress_study.intervention "$P" "$T" "$M" "$C" "$R/progress-forks" $parts
```

Each course contains the four policies with identical initial exposures. Separate partitions may run in parallel. Each partition has exactly one writer. For a collection check only, run `flights` in a different folder with `--count 3 --chunk 2 --seed 744629`. The qualified extractor rejects pilot data.

### What each comparison does

* [Measurements](recordings.py) reconstruct the intended path and all original outcome labels from the archived simulation. The simulator receives the same noisy pose at each decision as the monitor. The latter only gets [the observed portion](evidence.py) of a scheduled approach. Intermediate failure includes all other departed, strike-free failures, including any holds.
* [Scoring](evaluate.py) applies fixed thresholds to normal and corrupted poses. A warning needs to occur strictly before any censoring time. Confidence intervals apply within a condition and tracking arm on matched drives of one outcome type. Intervals with no disagreements can collapse. No interval is reported with fewer than two cases.
* [Streaming](stream.py) calls the packaged reader for every opportunity before censoring, including after a latched warning. It checks both all threshold comparisons and the first alarm against batch inference. It measures a single `add` and excludes packet construction, initialization, transport, publication and sensor processing. A timing verification repeats the decisions and validates the saved summary. Wall time will vary.
* [Branching](intervention.py) replays all requests up to a change, preserves both motor queues, compares prefix poses and impacts and simulates zero demand thereafter. The scorer records each interrupted drive, including those that would have succeeded, residual travel, effort, endpoint error, tilt, strikes and failure to settle. An original unobserved strike remains a failure even if no warning preceded it. Identical requests through a given change on the same course can share the solver run.

[Held-out results, transfer failures and intervention replay](RESULTS.md)
