# Causal motion selection

A [comparison of two-second world models](../response_study/RESULTS.md) found that a better average forecast could double the position error on the original reference surface. Here a small network estimates which model to trust from the last two seconds of measured response. The [protocol](PROTOCOL.md) separates tuning, fresh confirmation, controller feedback and timing. See the [scores and tradeoffs](RESULTS.md).

## What the planner sees

1. [Estimate](features.py) symmetric summaries of delay, response time, inferred gain, wheel disagreement and gyro consistency from a history. Include excitation. A constant command says little about delay.
2. [Condition](experts.py) the existing frozen predictors once. Average each local model with a mirrored evaluation so swapping sides has the corresponding effect on its body rates. The recurrent pair already imposes that symmetry.
3. [Estimate coefficients](predict.py) once from the history. The shared selector produces four weights that sum to one. Keep the weights fixed across proposed commands and prediction steps. Combine longitudinal, lateral and angular rates before SE(2) integration. A constant, linear and two smaller design alternatives make useful controls.
4. Independently check [forecast errors](confirm.py) and [resulting simulated drives](feedback.py). A shared mixture expresses a conditional mean under the training distribution. The weights are not probabilities of safe motion or reliable readings.

The portable inference path requires NumPy and the same repository sources as the fitted model. Torch is used to fit and to check the training implementation. The motion predictor has no transport or actuation interface.

```python
from response_selection.predict import Model

# prior and response are pathlib paths to the existing motion weights.
model = Model.load(selectors / "shared", prior, response)
context = model.condition(history)
forecast = context.predict(plans)
```

Use one `rover_dynamics.observations.History` with 20 samples of two demands in m/s, six signed wheel readings in rad/s, and yaw rate in rad/s. Each candidate contains one to 30 pairs of side speeds in m/s. `forecast.path` contains local x, y in metres and continuous yaw in radians at the end of each 100 ms interval. Recompute the context when new evidence arrives. Do not carry it across an unknown gap or vehicle change.

## Reproduction

Follow the [response environment](../response_study/README.md) and [fixed-course setup](../corridor_study/README.md). In these commands `R` is a run directory. `PRIOR` points to the original `adaptive` model and `WHEELS` to the height corrections. `RESPONSE` contains the rolling models and `SURFACES` the terrain models. Place `experiments`, `ros2_ws/src/rover_replay` and `ros2_ws/src/perception` on `PYTHONPATH` alongside the compiled extension modules. Run with one math library worker. The source archives contain no measurements from CU equipment.

```sh
parts="reference lag slippery combined"
python -m response_study.catalog "$R/train" $parts --seed 482293
python -m response_study.catalog "$R/tune" $parts --seed 681523 --count 512
python -m response_study.catalog "$R/confirm" $parts --seed 424541
for split in train tune
do
    python -m response_selection.cache "$R/$split" "$RESPONSE" "$PRIOR" "$R/features" "$split" clean
done
python -m response_selection.fit "$R/features" "$R/models" fixed linear duo shared vector
for seed in 281537 635489
do
    python -m response_selection.fit "$R/features" "$R/$seed" shared --seed "$seed"
done
python -m response_selection.cache "$R/confirm" "$RESPONSE" "$PRIOR" "$R/features" confirm clean bias late
python -m response_selection.confirm "$R/features" "$R/models" "$R/281537" "$R/635489" "$R/comparison"
python -m response_selection.timing "$R/tune" "$PRIOR" "$RESPONSE" "$R/models" "$R/timing.json"
python -m response_selection.feedback "$PRIOR" "$WHEELS" "$RESPONSE" "$SURFACES" "$R/models" "$R/feedback" test lag combined
python -m response_selection.feedback "$PRIOR" "$WHEELS" "$RESPONSE" "$SURFACES" "$R/models" "$R/feedback" test lag combined --score
```

Every command supports `--verify`. A timing verification regenerates the forecasts and recomputes statistics on saved elapsed times. The comparison archive has per-index errors in the order listed in `results.json`. Rows align across conditions and faults. Each `w_` entry contains the convex weights in expert order, then forward, lateral and yaw channels. The fixed-route study supports chunked resumption with an identical recipe.
