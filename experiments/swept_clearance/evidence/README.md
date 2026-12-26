# Paired synthetic road outcomes

The CSV has one row per requested road. The summary includes the CSV’s SHA-256. The two lines in `SHA256SUMS` cover both files. Only the outcomes and time of first events are here. The full stereo recordings and physics traces remain outside Git.

## What counts

* The route comparison uses 1,024 paired requests across A, B, C and D. Each block contributes 256. The extra controls use the same 256 A requests. The downstream gate comparison uses C and D only, 512 of the same requests.
* For the passive warning and stop comparisons, B was development. D is the independent block. A and C are supplemental. The descriptive A+C+D total has 768 requests. The four separate stresses are changed and test with 128 each, bands and soft with 64 each. The grand total is 1,408 distinct requests. Repeats and alternative policies never add roads to that count.
* All arrival and strike rates use every requested road in the named block. A declined request is a failed arrival. A nuisance rate uses the number of departures without a strike. A timely detection rate uses all struck departures. Do not pool the two planners as independent observations.
* A strike is any non-tire contact above 1 N at any 2 ms solve. A successful arrival also requires no hold, terminal error at most 80 mm and 0.08 rad, and final speed at most 0.025 m/s and 0.04 rad/s throughout the last ten 20 ms samples. A permanent stop forfeits completion.

## CSV dictionary

| Columns | Meaning | Missing values |
| --- | --- | --- |
| `block`, `seed`, `index` | Named panel, road generator seed and zero-based position in that panel | Never blank |
| `prior`, `selected`, `candidate` | Original optical controller, camera-return controller and new swept route with camera-return feedback | Never blank |
| `agreement`, `static`, `tips` | Earlier planner with agreement contour, swept without the motion residual, swept with tip spheres | Blank outside A |
| `fallback`, `effort`, `learned`, `any_departure` | Name of the selected input column. Look up that same row’s outcome in either `selected` or `candidate` | Blank on A and B |
| `*_end_m` | Final planar position error in metres for a departure | Blank on a declined start |
| `*_hit_ms` without `stop` | First non-tire strike in the unaltered drive, in milliseconds after departure | Blank for no strike |
| `*_twist_ms`, `*_uncorrected_ms`, `*_current_ms`, `*_plan_ms`, `*_lateral_ms`, `*_confirmed_ms` | First signal from each [passive rule](../WARNING_PROTOCOL.md), in milliseconds after departure | Blank for no signal, including a declined start |
| `*_stop_delay_N_hit_ms` | First strike in the entire alternate simulation with an additional N ms reaction delay from the first twist alert | Blank if no alert triggered a cut. −1 means the cut was tested and no strike occurred |
| `*_stop_confirmed_hit_ms` | First strike in the entire alternate simulation with zero additional delay from the confirmation signal | Same convention as the delayed columns |

The asterisk stands for `selected` or `candidate`. A time of 0 means the departure instant. A changed drive can have its first strike before the cut because the entire original prefix is retained. The reported time is always relative to departure.

Outcomes are `arrival`, `decline`, `miss`, `strike`, `moving` and `moving_strike`. Only `arrival` is successful. The two outcomes ending in `strike` count as strikes. The two starting with `moving` fail the terminal rest check. A `miss` is another unsuccessful departure, such as a position error over 80 mm. Detailed reasons, endpoint motion and contacts remain available from the full experiment.

The JSON counts successes, strikes, declines and unsettled endpoints independently. A paired difference is the named first policy minus the reference, expressed as a fraction of requests. Intervals use 4,000 paired bootstrap draws with seed 2731. `gains` and `losses` count arrival changes in either direction. `added` and `removed` count changes to strikes. Stop summaries retain the same request count as the original planner. The procedure and limits are in the [route](../PROTOCOL.md), [gate](../GATE_PROTOCOL.md) and [stop](../STOP_PROTOCOL.md) specifications.

## Verify from the table

With Python 3.11 and NumPy, run from the root of this repository.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m swept_clearance.ledger
```

This command checks every row, expected seed, request index and time interval. It recalculates the paired scores, warnings, nuisance counts and stopping contrasts and verifies both files. It does not rerun the simulator or regenerate the sensor measurements.

To check the extraction against the original archives, restore the [full environment](../README.md#reproduce) and the same panel paths first.

```sh
python -m swept_clearance.ledger_export "${panel[@]}" "$D/results.json" \
  "$D/gate-outcomes.json" "$D/warning-outcomes.json" "$D/stop-outcomes.json" \
  experiments/swept_clearance/evidence --verify
```

To reproduce in another empty directory, replace the final directory argument and omit `--verify`. The export joins the sealed archives and compares the generated table’s scores and incident counts against all four original reports. Missing or reordered roads are rejected.
