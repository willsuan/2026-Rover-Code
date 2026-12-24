# Forecasting recovery after low progress

[Results](RESULTS.md) · [Design and comparisons](PROTOCOL.md) · [Input controls](../slip_recovery/README.md) · [Frozen response](../visual_response/README.md)

A request for more forward motion can outlive the terrain assumption behind it. The model here keeps the earlier response prediction, then estimates what fraction of its positive longitudinal velocity may be lost. It cannot create new controls. Output is for offline error analysis.

## Model

Let `q` be a proposed loss fraction at the current step and `r` be the retained fraction of the previous loss estimate. Both are logistic outputs. The two-state model has entry probability `(1−r)q` and exit probability `(1−r)(1−q)`. Its expected occupancy evolves as `p[t] = r[t] p[t−1] + (1−r[t]) q[t]`. This is a bounded attenuation, learned through the integrated path. There is no direct supervision for the semantic meaning of the hidden state. A shortfall could come from contact, lag, visual error, tire slip or incorrect model assumptions.

The [NumPy reader](model.py) applies this recurrence once per 100 ms step. The [trainer](train.py) evaluates the same affine transitions by prefix composition. The training implementation and reader are compared at every development query. A 24-dimensional gated recurrent encoder summarizes the past. All future conditions depend only on that initial state, elapsed time and the current and preceding proposed requests and frozen response. The correction subtracts `max(vx, 0) p` from predicted forward speed before planar integration. Reversing, lateral and yaw predictions remain unchanged.

The direct ablation uses `p[t] = q[t]`. The ground variant adds data from the independent planar alignment. All three have 4,828 stored parameters. The direct variant does not need all of its output channels. A scale head estimates displacement error over the horizon using the loss `log(scale) + error / scale` with the error detached for that term. The [calibration](bands.py) uses complete drives including all specified appearances. Its constant-growth comparator uses elapsed time in seconds as its scale.

## Rebuild

Follow the [search and rendered inputs](../slip_recovery/README.md), including the earlier ground-motion corpus. Use the same CPU environment with numerical libraries limited to one thread. The response model is pinned in this repository. The first stage removes physical identities from model input and keeps a separate label path. Each step supports exact local `--verify`. For a small software check use `--pilot` throughout with pilot inputs and a different directory. A pilot with only two drives per calibration group deliberately has no numerical cutoff.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
a="$r/progress-input"
m="$r/progress-fits"
c="$r/progress-selected.json"
parts=$(python -c 'from progress_response.capture import PARTS; print(" ".join(PARTS))')
python -m progress_response.capture "$r/slip-search" "$r/slip-views" "$r/ground-motion" "$a" $parts
python -m progress_response.train "$a" "$m" direct persistence ground
python -m progress_response.evaluate "$a" "$m" "$c"
python -m progress_response.evaluate "$a" "$m" "$c" --score "$r/progress-response-results.json"
python -m pytest -q experiments/progress_response
```

These examples assume POSIX shell word splitting. For separate workers partition the capture by name or the training by architecture and seed. `--device cuda` requires a suitable PyTorch environment. Use a separate results folder when changing the training platform.

## Interpret the outputs

* The development record retains all three training seeds per method. Each query is scored in metres relative to its own starting pose. The body state at that origin enters only the label transform.
* The final point comparison averages errors over initializations. The band comparison uses only the single preselected fit, which avoids the cost of a three-model ensemble. Each result lists the per-seed scores as well.
* The bootstrap unit is a physical drive. Observe the number of complete trajectories covered alongside the average width. A 95% band that always exceeds the positional tolerance provides little help in choosing a horizon. Prefix duration stops at the first exceedance, including an over-wide initial sample.
* Visual, calibration and motor changes outside the study remain open. These tests describe errors on proposals known to have been applied. No observation certifies the outcome of a different control, and a forecast cannot supply a missing sensor.

## Portable profile

[The recording review](../../tools/rover_lab/low_progress.md) includes a 233,258-byte [numerical export](low-progress-1.json). To rebuild, complete the two independent selection steps in this study and in [the tracker study](../slip_recovery/README.md) first. The export recomputes both selections and the calibration records. It never reads final scores.

```sh
python -m progress_response.profile "$r/slip-search" "$r/slip-views" "$r/ground-motion" "$r/slip-models" "$r/slip-results" "$a" "$m" "$c" experiments/progress_response/low-progress-1.json --verify
```
